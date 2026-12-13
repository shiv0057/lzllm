"""Gated DeltaNet decode step (Qwen3.5 linear attention, one token) as two Triton kernels.

The PyTorch reference (qwen35.Layer35.deltanet with T = 1) runs ~25 small ops per layer: causal conv1d over
the conv state, SiLU, split into q / k / v, l2norm, beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias),
the delta-rule state update and readout, then the gated RMSNorm. Here:

  step  grid (Hv, DV / BV): conv + SiLU for the head's q / k channels and its BV v channels, l2norm, gates,
        S = S * exp(g); delta = (v - S^T k) * beta; S += k delta^T; o = S^T q  (S [DK, BV] slice, fp32, in place)
        and the shifted conv state into a second buffer (other programs still read the old one)
  norm  grid (Hv,): o -> bf16 -> RMSNorm * w -> * SiLU(z), as qwen35.gated_rms_norm

Rounding points follow the reference (conv / SiLU / sigmoid outputs rounded to BF16, o rounded to BF16 before
the norm); sums run in a different order, so results match the reference to fp32 rounding, not bit for bit.
LZLLM_DELTANET_TRITON=0 uses the reference.
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from .launch import on as _on

ENABLED = os.environ.get("LZLLM_DELTANET_TRITON", "1") != "0"


@triton.jit
def _bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _conv_silu(QKV, CS, CW, CSN, ch, KC: tl.constexpr, WRITE):
    """SiLU(causal depthwise conv) of channels ch for the new token, rounded like bf16 conv1d + silu."""
    x = tl.load(QKV + ch).to(tl.float32)
    acc = x * tl.load(CW + ch * KC + (KC - 1)).to(tl.float32)
    for j in tl.static_range(KC - 1):
        sj = tl.load(CS + ch * (KC - 1) + j).to(tl.float32)
        acc += sj * tl.load(CW + ch * KC + j).to(tl.float32)
        if WRITE and j > 0:
            tl.store(CSN + ch * (KC - 1) + (j - 1), sj.to(tl.bfloat16))
    if WRITE:
        tl.store(CSN + ch * (KC - 1) + (KC - 2), x.to(tl.bfloat16))
    y = _bf16(acc)
    return _bf16(y / (1.0 + tl.exp(-y)))


@triton.jit
def _step_kernel(QKV, CS, CW, CSN, A, B, ALOG, DTB, S, OUT,
                 KD: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr, KC: tl.constexpr,
                 REP: tl.constexpr):
    h = tl.program_id(0)
    vb = tl.program_id(1)
    kh = h // REP
    first = (h % REP == 0) & (vb == 0)        # writes the shifted conv state of the shared q / k channels
    rk = tl.arange(0, DK)
    rv = vb * BV + tl.arange(0, BV)
    q = _conv_silu(QKV, CS, CW, CSN, kh * DK + rk, KC, first)
    k = _conv_silu(QKV, CS, CW, CSN, KD + kh * DK + rk, KC, first)
    v = _conv_silu(QKV, CS, CW, CSN, 2 * KD + h * DV + rv, KC, True)
    q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6))
    k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    q = q * (1.0 / tl.sqrt(DK * 1.0))
    b = tl.load(B + h).to(tl.float32)
    beta = _bf16(1.0 / (1.0 + tl.exp(-b)))
    x = tl.load(A + h).to(tl.float32) + tl.load(DTB + h).to(tl.float32)
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))))
    g = -tl.exp(tl.load(ALOG + h).to(tl.float32)) * sp
    sp_ = S + h * DK * DV + rk[:, None] * DV + rv[None, :]
    st = tl.load(sp_) * tl.exp(g)
    mem = tl.sum(st * k[:, None], 0)
    delta = (v - mem) * beta
    st = st + k[:, None] * delta[None, :]
    tl.store(sp_, st)
    tl.store(OUT + h * DV + rv, tl.sum(st * q[:, None], 0))


@triton.jit
def _norm_kernel(O, Z, W, Y, eps, DV: tl.constexpr, SIG: tl.constexpr):
    h = tl.program_id(0)
    r = tl.arange(0, DV)
    o = _bf16(tl.load(O + h * DV + r))
    xf = o * (1.0 / tl.sqrt(tl.sum(o * o, 0) / DV + eps))
    hw = _bf16(tl.load(W + r).to(tl.float32) * _bf16(xf))
    z = tl.load(Z + h * DV + r).to(tl.float32)
    if SIG:       # output_gate_type "sigmoid" (Qwen4-MoE)
        act = 1.0 / (1.0 + tl.exp(-z))
    else:         # SiLU (Qwen3.5-MoE)
        act = z / (1.0 + tl.exp(-z))
    tl.store(Y + h * DV + r, (hw * act).to(tl.bfloat16))


def supported(c, h: torch.Tensor, conv_w: torch.Tensor) -> bool:
    return (ENABLED and h.is_cuda and h.shape[0] == 1 and conv_w.dtype == torch.bfloat16
            and c.lk_dim & (c.lk_dim - 1) == 0 and c.lv_dim & (c.lv_dim - 1) == 0 and c.lv_heads % c.lk_heads == 0)


def step(c, w: dict, qkv: torch.Tensor, z: torch.Tensor, a: torch.Tensor, b: torch.Tensor, st: list) -> torch.Tensor:
    """One token through the DeltaNet core: qkv [1, conv_dim], z [1, Hv*DV], a / b [1, Hv] (projections done).
    Updates st = [conv_state, recurrent] and returns the gated-normed output [1, Hv*DV] (before out_proj)."""
    Hv, DK, DV = c.lv_heads, c.lk_dim, c.lv_dim
    dev = qkv.device
    if not st[1].is_contiguous() or st[1].dtype != torch.float32:      # the chunked prefill may leave a view
        st[1] = st[1].float().contiguous()
    cs = st[0]
    csn = torch.empty_like(cs)
    o = torch.empty(Hv, DV, dtype=torch.float32, device=dev)
    bv = min(DV, 32)
    with _on(dev):
        _step_kernel[(Hv, DV // bv)](qkv, cs, w["conv"], csn, a, b, w["A_log"], w["dt_bias"], st[1], o,
                                     KD=c.lk_heads * DK, DK=DK, DV=DV, BV=bv, KC=c.conv_k,
                                     REP=Hv // c.lk_heads, num_warps=4)
        y = torch.empty(1, Hv * DV, dtype=torch.bfloat16, device=dev)
        _norm_kernel[(Hv,)](o, z, w["norm"], y, c.eps, DV=DV, SIG=getattr(c, "gate_act", "silu") == "sigmoid",
                            num_warps=2)
    st[0] = csn
    return y


# cheap launches in the decode loop (launch.py, LZLLM_FAST_LAUNCH)
from .launch import fast as _fast  # noqa: E402
_step_kernel = _fast(_step_kernel)
_norm_kernel = _fast(_norm_kernel)

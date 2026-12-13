"""Qwen4 hyper-connection kernels (lzllm/qwen4.py gated_residual / inject), one launch each instead of the
~20 small PyTorch ops per block (decode is launch-bound). Intermediate bf16 roundings follow the PyTorch path;
the RMS reductions differ in order, so results agree to rounding (LZLLM_FUSED_OPS=0: the PyTorch path).

  hc_norm    x [T, hc*H] -> per-stream fp32 RMS norm * (1 + w), bf16
  hc_gates   y [T, low + hc] (down | inject outputs) -> silu(y[:low] / hc), 2 sigmoid(y[low:] / hc)
  hc_mix     u, xn [T, hc*H] -> mean_k(sigmoid(u_k) * xn_k)  [T, H]
  hc_inject  streams [T, hc*H] + h [T, H] * w [T, hc]
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .launch import on as _on


@triton.jit
def _norm_kernel(X, W, Y, H, eps, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1)
    o = tl.arange(0, BLOCK)
    ok = o < H
    base = t * tl.num_programs(1) * H + g * H
    x = tl.load(X + base + o, mask=ok, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 0) / H + eps)
    w = tl.load(W + g * H + o, mask=ok, other=0.0).to(tl.float32)
    tl.store(Y + base + o, (x * r * (1.0 + w)).to(tl.bfloat16), mask=ok)


@triton.jit
def _gates_kernel(Yin, M, INJ, LOW, N, hc, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    o = tl.arange(0, BLOCK)
    ok = o < N
    y = tl.load(Yin + t * N + o, mask=ok, other=0.0).to(tl.float32)
    q = (y / hc).to(tl.bfloat16).to(tl.float32)
    s = q / (1.0 + tl.exp(-q))
    tl.store(M + t * LOW + o, s.to(tl.bfloat16), mask=o < LOW)
    sg = (1.0 / (1.0 + tl.exp(-q))).to(tl.bfloat16).to(tl.float32)
    j = tl.where(o >= LOW, o - LOW, 0)
    tl.store(INJ + t * (N - LOW) + j, (2.0 * sg).to(tl.bfloat16), mask=ok & (o >= LOW))


@triton.jit
def _mix_kernel(U, XN, OUT, H, HC: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    o = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = o < H
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(HC):
        u = tl.load(U + t * HC * H + k * H + o, mask=ok, other=0.0).to(tl.float32)
        x = tl.load(XN + t * HC * H + k * H + o, mask=ok, other=0.0).to(tl.float32)
        s = (1.0 / (1.0 + tl.exp(-u))).to(tl.bfloat16).to(tl.float32)
        acc += (s * x).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + t * H + o, (acc / HC).to(tl.bfloat16), mask=ok)


@triton.jit
def _inject_kernel(S, Hh, W, OUT, H, HC: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    o = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    ok = o < H
    h = tl.load(Hh + t * H + o, mask=ok, other=0.0).to(tl.float32)
    w = tl.load(W + t * HC + k).to(tl.float32)
    s = tl.load(S + t * HC * H + k * H + o, mask=ok, other=0.0).to(tl.float32)
    p = (h * w).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + t * HC * H + k * H + o, (s + p).to(tl.bfloat16), mask=ok)


def hc_norm(x: torch.Tensor, w: torch.Tensor, eps: float, H: int) -> torch.Tensor:
    x = x.contiguous()
    T, n = x.shape
    y = torch.empty_like(x)
    with _on(x.device):
        _norm_kernel[(T, n // H)](x, w, y, H, eps, BLOCK=triton.next_power_of_2(H), num_warps=8)
    return y


def hc_gates(y: torch.Tensor, low: int, hc: int) -> tuple[torch.Tensor, torch.Tensor]:
    y = y.contiguous()
    T, n = y.shape
    m = torch.empty(T, low, dtype=torch.bfloat16, device=y.device)
    inj = torch.empty(T, n - low, dtype=torch.bfloat16, device=y.device)
    with _on(y.device):
        _gates_kernel[(T,)](y, m, inj, low, n, float(hc), BLOCK=triton.next_power_of_2(n), num_warps=4)
    return m, inj


def hc_mix(u: torch.Tensor, xn: torch.Tensor, H: int, hc: int) -> torch.Tensor:
    u, xn = u.contiguous(), xn.contiguous()
    T = u.shape[0]
    out = torch.empty(T, H, dtype=torch.bfloat16, device=u.device)
    with _on(u.device):
        _mix_kernel[(T, triton.cdiv(H, 1024))](u, xn, out, H, HC=hc, BLOCK=1024, num_warps=4)
    return out


def hc_inject(streams: torch.Tensor, h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    streams, h, w = streams.contiguous(), h.contiguous(), w.contiguous()
    T, H = h.shape
    hc = w.shape[1]
    out = torch.empty_like(streams)
    with _on(h.device):
        _inject_kernel[(T, hc, triton.cdiv(H, 1024))](streams, h, w, out, H, HC=hc, BLOCK=1024, num_warps=4)
    return out


# cheap launches in the decode loop (launch.py, LZLLM_FAST_LAUNCH)
from .launch import fast as _fast  # noqa: E402
_norm_kernel = _fast(_norm_kernel)
_gates_kernel = _fast(_gates_kernel)
_mix_kernel = _fast(_mix_kernel)
_inject_kernel = _fast(_inject_kernel)

"""Fused elementwise kernels for the decoder layer (fewer launches per token).

Each kernel reproduces the rounding steps of the eager PyTorch code in model.py (BF16 results of
every op are materialised the same way); only fp32 reduction order may differ.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(X, R, W, H, XO, D, eps, HAS_R: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, BD)
    ok = c < D
    x = tl.load(X + row * D + c, mask=ok, other=0.0)
    if HAS_R:
        x = (x.to(tl.float32) + tl.load(R + row * D + c, mask=ok, other=0.0).to(tl.float32)).to(tl.bfloat16)
        tl.store(XO + row * D + c, x, mask=ok)
    xf = x.to(tl.float32)
    rs = tl.rsqrt(tl.sum(xf * xf, 0) / D + eps)
    y = (xf * rs).to(tl.bfloat16).to(tl.float32)
    w = tl.load(W + c, mask=ok, other=0.0).to(tl.float32)
    tl.store(H + row * D + c, (w * y).to(tl.bfloat16), mask=ok)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float, residual: torch.Tensor | None = None):
    """rms_norm(x [+ residual]).  With residual returns (normed, x + residual)."""
    T, D = x.shape
    h = torch.empty_like(x)
    xo = torch.empty_like(x) if residual is not None else x
    with torch.cuda.device(x.device):
        _rmsnorm_kernel[(T,)](x, residual if residual is not None else x, w, h, xo, D, eps,
                              HAS_R=residual is not None, BD=triton.next_power_of_2(D), num_warps=4,
                              enable_fp_fusion=False)
    return (h, xo) if residual is not None else h


@triton.jit
def _qkv_rope_kernel(QKV, QW, KW, COS, SIN, QO, KC, VC, T, pos0, ctx, eps,
                     NH: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr, QK_NORM: tl.constexpr):
    t = tl.program_id(0)
    hh = tl.program_id(1)                  # 0..NH-1 q, NH..NH+NKV-1 k, then v
    half: tl.constexpr = HD // 2
    c = tl.arange(0, half)
    src = QKV + t * (NH + 2 * NKV) * HD + hh * HD
    x1 = tl.load(src + c)
    x2 = tl.load(src + half + c)
    pos = pos0 + t
    if hh < NH + NKV:
        if QK_NORM:
            wp = QW if hh < NH else KW
            f1, f2 = x1.to(tl.float32), x2.to(tl.float32)
            rs = tl.rsqrt((tl.sum(f1 * f1, 0) + tl.sum(f2 * f2, 0)) / HD + eps)
            x1 = (tl.load(wp + c).to(tl.float32) * (f1 * rs).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
            x2 = (tl.load(wp + half + c).to(tl.float32) * (f2 * rs).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        cs1 = tl.load(COS + pos * HD + c).to(tl.float32)
        cs2 = tl.load(COS + pos * HD + half + c).to(tl.float32)
        sn1 = tl.load(SIN + pos * HD + c).to(tl.float32)
        sn2 = tl.load(SIN + pos * HD + half + c).to(tl.float32)
        a1, a2 = x1.to(tl.float32), x2.to(tl.float32)
        # x*cos + rotate_half(x)*sin, rotate_half(x) = [-x2, x1]; every product rounded to bf16 like eager
        o1 = ((a1 * cs1).to(tl.bfloat16).to(tl.float32) + (-a2 * sn1).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        o2 = ((a2 * cs2).to(tl.bfloat16).to(tl.float32) + (a1 * sn2).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        if hh < NH:
            dst = QO + hh * T * HD + t * HD
        else:
            dst = KC + (hh - NH) * ctx * HD + pos * HD
        tl.store(dst + c, o1)
        tl.store(dst + half + c, o2)
    else:
        dst = VC + (hh - NH - NKV) * ctx * HD + pos * HD
        tl.store(dst + c, x1)
        tl.store(dst + half + c, x2)


def qkv_rope(qkv: torch.Tensor, cfg, qw, kw, cos: torch.Tensor, sin: torch.Tensor, pos0: int,
             kc: torch.Tensor, vc: torch.Tensor) -> torch.Tensor:
    """qkv [T, (H+2KV)*hd] -> q [H, T, hd]; k, v written into the caches at pos0.. (with QK-norm, RoPE)."""
    T = qkv.shape[0]
    q = torch.empty(cfg.heads, T, cfg.head_dim, dtype=qkv.dtype, device=qkv.device)
    with torch.cuda.device(qkv.device):
        _qkv_rope_kernel[(T, cfg.heads + 2 * cfg.kv_heads)](
            qkv, qw if qw is not None else qkv, kw if kw is not None else qkv, cos, sin, q, kc, vc, T, pos0, kc.shape[1],
            cfg.eps, NH=cfg.heads, NKV=cfg.kv_heads, HD=cfg.head_dim, QK_NORM=qw is not None, num_warps=1,
            enable_fp_fusion=False)
    return q


@triton.jit
def _silu_mul_kernel(GU, Y, I, BI: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1) * BI + tl.arange(0, BI)
    ok = c < I
    g = tl.load(GU + row * 2 * I + c, mask=ok, other=0.0).to(tl.float32)
    u = tl.load(GU + row * 2 * I + I + c, mask=ok, other=0.0).to(tl.float32)
    s = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + row * I + c, (s * u).to(tl.bfloat16), mask=ok)


def silu_mul(gu: torch.Tensor) -> torch.Tensor:
    """gu [T, 2I] (gate | up) -> silu(gate) * up  [T, I]."""
    T, I2 = gu.shape
    I = I2 // 2
    y = torch.empty(T, I, dtype=gu.dtype, device=gu.device)
    BI = 1024
    with torch.cuda.device(gu.device):
        _silu_mul_kernel[(T, triton.cdiv(I, BI))](gu, y, I, BI=BI, num_warps=4, enable_fp_fusion=False)
    return y


@triton.jit
def _wsum_kernel(Y, W, OUT, G, D, BD: tl.constexpr):
    c = tl.program_id(0) * BD + tl.arange(0, BD)
    ok = c < D
    acc = tl.zeros([BD], dtype=tl.float32).to(tl.bfloat16)
    for j in range(G):
        w = tl.load(W + j).to(tl.float32)
        y = (tl.load(Y + j * D + c, mask=ok, other=0.0).to(tl.float32) * w).to(tl.bfloat16)
        acc = (acc.to(tl.float32) + y.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + c, acc, mask=ok)


def weighted_seq_sum(y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """y [G, D] bf16, w [G] bf16 -> [1, D]: out = 0; for j: out += y[j] * w[j], every product and every
    partial sum rounded to bf16 in order j = 0, 1, .. (what a loop of `out.index_add_(0, 0, y[j:j+1] * w[j])`
    computes, the MoE combine of HF / qwen35 for one token)."""
    G, D = y.shape
    out = torch.empty(1, D, dtype=y.dtype, device=y.device)
    BD = 1024
    with torch.cuda.device(y.device):
        _wsum_kernel[(triton.cdiv(D, BD),)](y, w, out, G, D, BD=BD, num_warps=4, enable_fp_fusion=False)
    return out

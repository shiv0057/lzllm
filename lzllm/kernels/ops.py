"""Fused elementwise kernels for the decoder layer (fewer launches per token).

Each kernel reproduces the rounding steps of the eager PyTorch code in model.py (BF16 results of
every op are materialised the same way); only fp32 reduction order may differ.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .launch import on as _on


@triton.jit
def _rmsnorm_kernel(X, R, W, H, XO, D, eps, HAS_R: tl.constexpr, BD: tl.constexpr, F32W: tl.constexpr = False):
    row = tl.program_id(0)
    c = tl.arange(0, BD)
    ok = c < D
    x = tl.load(X + row * D + c, mask=ok, other=0.0)
    if HAS_R:
        x = (x.to(tl.float32) + tl.load(R + row * D + c, mask=ok, other=0.0).to(tl.float32)).to(tl.bfloat16)
        tl.store(XO + row * D + c, x, mask=ok)
    xf = x.to(tl.float32)
    rs = tl.rsqrt(tl.sum(xf * xf, 0) / D + eps)
    w = tl.load(W + c, mask=ok, other=0.0).to(tl.float32)
    if F32W:        # rms_norm_f32w: the (fp32) weight times the fp32 normalised values, one rounding
        tl.store(H + row * D + c, (w * (xf * rs)).to(tl.bfloat16), mask=ok)
    else:
        y = (xf * rs).to(tl.bfloat16).to(tl.float32)
        tl.store(H + row * D + c, (w * y).to(tl.bfloat16), mask=ok)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float, residual: torch.Tensor | None = None, f32w: bool = False):
    """rms_norm(x [+ residual]).  With residual returns (normed, x + residual). f32w: model.rms_norm_f32w (w fp32,
    e.g. Gemma 3's 1 + w)."""
    T, D = x.shape
    h = torch.empty_like(x)
    xo = torch.empty_like(x) if residual is not None else x
    with _on(x.device):
        _rmsnorm_kernel[(T,)](x, residual if residual is not None else x, w, h, xo, D, eps,
                              HAS_R=residual is not None, BD=triton.next_power_of_2(D), F32W=f32w, num_warps=4,
                              enable_fp_fusion=False)
    return (h, xo) if residual is not None else h


@triton.jit
def _sandwich_kernel(A, X, W1, W2, XO, H, D, eps, HAS_W2: tl.constexpr, BD: tl.constexpr):
    """Gemma 3: x' = x + norm_f32w(a, w1); h = norm_f32w(x', w2) (w1, w2 fp32); every rounding as in eager."""
    row = tl.program_id(0)
    c = tl.arange(0, BD)
    ok = c < D
    af = tl.load(A + row * D + c, mask=ok, other=0.0).to(tl.float32)
    rs = tl.rsqrt(tl.sum(af * af, 0) / D + eps)
    n = (tl.load(W1 + c, mask=ok, other=0.0) * (af * rs)).to(tl.bfloat16)
    x = (tl.load(X + row * D + c, mask=ok, other=0.0).to(tl.float32) + n.to(tl.float32)).to(tl.bfloat16)
    tl.store(XO + row * D + c, x, mask=ok)
    if HAS_W2:
        xf = x.to(tl.float32)
        rs2 = tl.rsqrt(tl.sum(xf * xf, 0) / D + eps)
        tl.store(H + row * D + c, (tl.load(W2 + c, mask=ok, other=0.0) * (xf * rs2)).to(tl.bfloat16), mask=ok)


def sandwich(a: torch.Tensor, x: torch.Tensor, w1: torch.Tensor, eps: float, w2: torch.Tensor | None = None):
    """Gemma 3's post-norm residual (and the next pre-norm): returns x + gemma_norm(a) [, gemma_norm of that].
    w1, w2: fp32 effective weights (1 + w)."""
    T, D = a.shape
    xo = torch.empty_like(x)
    h = torch.empty_like(x) if w2 is not None else xo
    with _on(a.device):
        _sandwich_kernel[(T,)](a, x, w1, w2 if w2 is not None else w1, xo, h, D, eps, HAS_W2=w2 is not None,
                               BD=triton.next_power_of_2(D), num_warps=4, enable_fp_fusion=False)
    return (xo, h) if w2 is not None else xo


@triton.jit
def _qkv_rope_kernel(QKV, QW, KW, COS, SIN, QO, KC, VC, T, pos0, ctx, eps,
                     NH: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr, QK_NORM: tl.constexpr,
                     ROT: tl.constexpr = 0, POS=None, SLOT=None, BATCH: tl.constexpr = False):
    """ROT: partial RoPE (GLM-4-MoE), only the first ROT of each head rotate (cos / sin tables ROT wide), the
    rest pass through (after the QK-norm). 0: the whole head. BATCH (spec/SPEC_48 §3.1): row t is at position
    POS[t] and writes its k / v into KV slot SLOT[t] of caches [slots, NKV, ctx, HD]."""
    t = tl.program_id(0)
    hh = tl.program_id(1)                  # 0..NH-1 q, NH..NH+NKV-1 k, then v
    RD: tl.constexpr = HD if ROT == 0 else ROT
    half: tl.constexpr = RD // 2
    PART: tl.constexpr = RD < HD
    c = tl.arange(0, half)
    src = QKV + t * (NH + 2 * NKV) * HD + hh * HD
    x1 = tl.load(src + c)
    x2 = tl.load(src + half + c)
    if PART:
        cp = tl.arange(0, HD - RD)
        xp = tl.load(src + RD + cp)
    if BATCH:
        pos = tl.load(POS + t)
        kvo = tl.load(SLOT + t).to(tl.int64) * (NKV * ctx * HD)
    else:
        pos = pos0 + t
        kvo = 0
    if hh < NH + NKV:
        if QK_NORM:
            wp = QW if hh < NH else KW
            f1, f2 = x1.to(tl.float32), x2.to(tl.float32)
            ss = tl.sum(f1 * f1, 0) + tl.sum(f2 * f2, 0)
            if PART:
                fp = xp.to(tl.float32)
                ss = ss + tl.sum(fp * fp, 0)
            rs = tl.rsqrt(ss / HD + eps)
            if QK_NORM == 2:    # Gemma 3: fp32 weight (1 + w) times the fp32 normalised values, one rounding
                x1 = (tl.load(wp + c).to(tl.float32) * (f1 * rs)).to(tl.bfloat16)
                x2 = (tl.load(wp + half + c).to(tl.float32) * (f2 * rs)).to(tl.bfloat16)
            else:
                x1 = (tl.load(wp + c).to(tl.float32) * (f1 * rs).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
                x2 = (tl.load(wp + half + c).to(tl.float32) * (f2 * rs).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
                if PART:
                    xp = (tl.load(wp + RD + cp).to(tl.float32) * (fp * rs).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        cs1 = tl.load(COS + pos * RD + c).to(tl.float32)
        cs2 = tl.load(COS + pos * RD + half + c).to(tl.float32)
        sn1 = tl.load(SIN + pos * RD + c).to(tl.float32)
        sn2 = tl.load(SIN + pos * RD + half + c).to(tl.float32)
        a1, a2 = x1.to(tl.float32), x2.to(tl.float32)
        # x*cos + rotate_half(x)*sin, rotate_half(x) = [-x2, x1]; every product rounded to bf16 like eager
        o1 = ((a1 * cs1).to(tl.bfloat16).to(tl.float32) + (-a2 * sn1).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        o2 = ((a2 * cs2).to(tl.bfloat16).to(tl.float32) + (a1 * sn2).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        if hh < NH:
            dst = QO + hh * T * HD + t * HD
        else:
            dst = KC + kvo + (hh - NH) * ctx * HD + pos * HD
        tl.store(dst + c, o1)
        tl.store(dst + half + c, o2)
        if PART:
            tl.store(dst + RD + cp, xp)
    else:
        dst = VC + kvo + (hh - NH - NKV) * ctx * HD + pos * HD
        tl.store(dst + c, x1)
        tl.store(dst + half + c, x2)
        if PART:
            tl.store(dst + RD + cp, xp)


class Batch:
    """A batched decode (spec/SPEC_48 §3.1): row b is one sequence's newest token, at position pos[b], whose
    K / V live in slot slots[b] of caches [slots, KV, ctx, hd]. Passed as `pos0` through Layer.forward."""

    def __init__(self, pos: list[int], slots: list[int]):
        self.pos, self.slots = [int(p) for p in pos], [int(s) for s in slots]
        self.B = len(self.pos)
        self.max_pos = max(self.pos)
        self._on: dict = {}

    def on(self, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """(positions, slots) as int32 tensors on dev (made once per device)."""
        t = self._on.get(dev)
        if t is None:
            a = torch.tensor([self.pos, self.slots], dtype=torch.int32).to(dev, non_blocking=True)
            t = self._on[dev] = (a[0], a[1])
        return t


def qkv_rope(qkv: torch.Tensor, cfg, qw, kw, cos: torch.Tensor, sin: torch.Tensor, pos0,
             kc: torch.Tensor, vc: torch.Tensor, f32w: bool = False) -> torch.Tensor:
    """qkv [T, (H+2KV)*hd] -> q [H, T, hd]; k, v written into the caches at pos0.. (with QK-norm, RoPE).
    f32w: Gemma 3 QK-norm (qw, kw fp32 1 + w, see model.gemma_norm). A cos / sin table narrower than the head is
    partial RoPE (model.Rope.apply: the first cos.shape[1] rotate; see rope_fusable).
    pos0 a Batch: row t at its own position and slot, caches [slots, KV, ctx, hd] (spec/SPEC_48)."""
    T = qkv.shape[0]
    q = torch.empty(cfg.heads, T, cfg.head_dim, dtype=qkv.dtype, device=qkv.device)
    rot = cos.shape[-1]
    kw_ = {} if rot == cfg.head_dim else {"ROT": rot}       # full RoPE: the launch as before
    if isinstance(pos0, Batch):
        pt, st = pos0.on(qkv.device)
        kw_.update(POS=pt, SLOT=st, BATCH=True)
        pos0, ctx = 0, kc.shape[2]
    else:
        ctx = kc.shape[1]
    with _on(qkv.device):
        _qkv_rope_kernel[(T, cfg.heads + 2 * cfg.kv_heads)](
            qkv, qw if qw is not None else qkv, kw if kw is not None else qkv, cos, sin, q, kc, vc, T, pos0, ctx,
            cfg.eps, NH=cfg.heads, NKV=cfg.kv_heads, HD=cfg.head_dim, QK_NORM=0 if qw is None else 2 if f32w else 1,
            **kw_, num_warps=1, enable_fp_fusion=False)
    return q


def _pow2(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


def rope_fusable(head_dim: int, rot: int) -> bool:
    """qkv_rope handles this head (tl.arange needs power-of-two pieces: rot / 2 and head_dim - rot)."""
    return rot % 2 == 0 and _pow2(rot // 2) and (rot == head_dim or (rot < head_dim and _pow2(head_dim - rot)))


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
    with _on(gu.device):
        _silu_mul_kernel[(T, triton.cdiv(I, BI))](gu, y, I, BI=BI, num_warps=4, enable_fp_fusion=False)
    return y


@triton.jit
def _gelu_mul_kernel(GU, Y, I, BI: tl.constexpr):
    """F.gelu(gate, approximate="tanh") * up on bf16 tensors: the GELU in fp32 as PyTorch's kernel writes it
    (0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))), rounded to bf16, then the product rounded."""
    row = tl.program_id(0)
    c = tl.program_id(1) * BI + tl.arange(0, BI)
    ok = c < I
    g = tl.load(GU + row * 2 * I + c, mask=ok, other=0.0).to(tl.float32)
    u = tl.load(GU + row * 2 * I + I + c, mask=ok, other=0.0).to(tl.float32)
    inner = 0.7978845608028654 * (g + 0.044715 * g * g * g)
    t = 2.0 / (1.0 + tl.exp(-2.0 * inner)) - 1.0
    s = (0.5 * g * (1.0 + t)).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + row * I + c, (s * u).to(tl.bfloat16), mask=ok)


def gelu_mul(gu: torch.Tensor) -> torch.Tensor:
    """gu [T, 2I] (gate | up) -> gelu_tanh(gate) * up  [T, I] (Gemma 3 MLP)."""
    T, I2 = gu.shape
    I = I2 // 2
    y = torch.empty(T, I, dtype=gu.dtype, device=gu.device)
    BI = 1024
    with _on(gu.device):
        _gelu_mul_kernel[(T, triton.cdiv(I, BI))](gu, y, I, BI=BI, num_warps=4, enable_fp_fusion=False)
    return y


@triton.jit
def _wsum_kernel(Y, W, OUT, G, D, B, IDS, BD: tl.constexpr, HAS_B: tl.constexpr = False):
    c = tl.program_id(0) * BD + tl.arange(0, BD)
    ok = c < D
    t = tl.program_id(1)                # token: rows t*G .. t*G + G - 1 of Y / W / IDS
    Y += t * G * D
    W += t * G
    IDS += t * G
    OUT += t * D
    acc = tl.zeros([BD], dtype=tl.float32).to(tl.bfloat16)
    for j in range(G):
        w = tl.load(W + j).to(tl.float32)
        y = tl.load(Y + j * D + c, mask=ok, other=0.0)
        if HAS_B:           # y + b[ids[j]] rounded first (gpt-oss: the expert's down bias)
            e = tl.load(IDS + j)
            y = (y.to(tl.float32) + tl.load(B + e * D + c, mask=ok, other=0.0).to(tl.float32)).to(tl.bfloat16)
        y = (y.to(tl.float32) * w).to(tl.bfloat16)
        acc = (acc.to(tl.float32) + y.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + c, acc, mask=ok)


def weighted_seq_sum(y: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None = None,
                     ids: torch.Tensor | None = None, rows: int = 1) -> torch.Tensor:
    """y [G, D] bf16, w [G] bf16 -> [1, D]: out = 0; for j: out += y[j] * w[j], every product and every
    partial sum rounded to bf16 in order j = 0, 1, .. (what a loop of `out.index_add_(0, 0, y[j:j+1] * w[j])`
    computes, the MoE combine of HF / qwen35 for one token). bias [E, D], ids [G]: y[j] + bias[ids[j]] first.
    rows = T: y holds T tokens' G / T rows each, one after the other -> [T, D], each token as above."""
    G, D = y.shape
    out = torch.empty(rows, D, dtype=y.dtype, device=y.device)
    BD = 1024
    kw = {} if bias is None else {"HAS_B": True}
    with _on(y.device):
        _wsum_kernel[(triton.cdiv(D, BD), rows)](y, w, out, G // rows, D, bias if bias is not None else y,
                                            ids if ids is not None else w, BD=BD, **kw, num_warps=4,
                                            enable_fp_fusion=False)
    return out


@triton.jit
def _gptoss_glu_kernel(Y, B, IDS, Z, I, alpha, limit, BI: tl.constexpr):
    """gpt-oss expert activation with the gate_up bias, as moe.LayerMoE.mlp_gptoss computes it in eager:
    y = y + b[e]; gate = min(y_gate, limit); up = clamp(y_up, -limit, limit);
    z = (up + 1) * (gate * sigmoid(gate * alpha)), every op rounded to bf16 in that order."""
    row = tl.program_id(0)
    c = tl.program_id(1) * BI + tl.arange(0, BI)
    ok = c < I
    e = tl.load(IDS + row)
    g = tl.load(Y + row * 2 * I + c, mask=ok, other=0.0).to(tl.float32)
    u = tl.load(Y + row * 2 * I + I + c, mask=ok, other=0.0).to(tl.float32)
    g = (g + tl.load(B + e * 2 * I + c, mask=ok, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    u = (u + tl.load(B + e * 2 * I + I + c, mask=ok, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    g = tl.minimum(g, limit)
    u = tl.minimum(tl.maximum(u, -limit), limit)
    ga = (g * alpha).to(tl.bfloat16).to(tl.float32)
    sg = (1.0 / (1.0 + tl.exp(-ga))).to(tl.bfloat16).to(tl.float32)
    gs = (g * sg).to(tl.bfloat16).to(tl.float32)
    u1 = (u + 1.0).to(tl.bfloat16).to(tl.float32)
    tl.store(Z + row * I + c, (u1 * gs).to(tl.bfloat16), mask=ok)


def gptoss_glu(y: torch.Tensor, bias: torch.Tensor, ids: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    """y [G, 2I] (gate | up of the experts ids [G]), bias [E, 2I] -> z [G, I] (see _gptoss_glu_kernel)."""
    G, I2 = y.shape
    I = I2 // 2
    z = torch.empty(G, I, dtype=y.dtype, device=y.device)
    BI = 1024
    with _on(y.device):
        _gptoss_glu_kernel[(G, triton.cdiv(I, BI))](y, bias, ids, z, I, alpha, limit, BI=BI, num_warps=4,
                                                    enable_fp_fusion=False)
    return z


@triton.jit
def _sink_attn_kernel(Q, KC, VC, SINK, O, j0, L, ctx, scale, REP: tl.constexpr, HD: tl.constexpr,
                      BL: tl.constexpr):
    """One decode query (T = 1) of gpt-oss's attention with sinks, one program per query head. The rounding
    steps of model.Layer.forward_gptoss: s = bf16(q.k), s = bf16(s * scale); with the sink logit appended,
    a = bf16(s - max); p = bf16(exp(a) / sum exp(a)) (fp32 sum, sink included); o = bf16(sum_j p_j v_j)
    (fp32). Keys j0..L-1 are all visible (a sliding layer's j0 = L - W). Only the order of the fp32 sums differs
    from BLAS / torch.softmax."""
    h = tl.program_id(0)
    kv = h // REP
    d = tl.arange(0, HD)
    q = tl.load(Q + h * HD + d).to(tl.float32)
    kb = KC + kv * ctx * HD
    vb = VC + kv * ctx * HD
    sink = tl.load(SINK + h).to(tl.float32)
    m = sink
    for j in range(j0, L, BL):                      # pass 1: the max
        jj = j + tl.arange(0, BL)
        ok = jj < L
        k = tl.load(kb + jj[:, None] * HD + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
        s = tl.sum(k * q[None, :], 1).to(tl.bfloat16).to(tl.float32)
        s = (s * scale).to(tl.bfloat16).to(tl.float32)
        m = tl.maximum(m, tl.max(tl.where(ok, s, float("-inf")), 0))
    a_s = (sink - m).to(tl.bfloat16).to(tl.float32)
    tot = tl.exp(a_s)
    for j in range(j0, L, BL):                      # pass 2: the sum
        jj = j + tl.arange(0, BL)
        ok = jj < L
        k = tl.load(kb + jj[:, None] * HD + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
        s = tl.sum(k * q[None, :], 1).to(tl.bfloat16).to(tl.float32)
        s = (s * scale).to(tl.bfloat16).to(tl.float32)
        a = (s - m).to(tl.bfloat16).to(tl.float32)
        tot += tl.sum(tl.where(ok, tl.exp(a), 0.0), 0)
    acc = tl.zeros([HD], dtype=tl.float32)
    for j in range(j0, L, BL):                      # pass 3: p V
        jj = j + tl.arange(0, BL)
        ok = jj < L
        k = tl.load(kb + jj[:, None] * HD + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
        s = tl.sum(k * q[None, :], 1).to(tl.bfloat16).to(tl.float32)
        s = (s * scale).to(tl.bfloat16).to(tl.float32)
        a = (s - m).to(tl.bfloat16).to(tl.float32)
        p = tl.where(ok, (tl.exp(a) / tot).to(tl.bfloat16).to(tl.float32), 0.0)
        v = tl.load(vb + jj[:, None] * HD + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(p[:, None] * v, 0)
    tl.store(O + h * HD + d, acc.to(tl.bfloat16))


def sink_attention(q: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, sinks: torch.Tensor, j0: int, L: int,
                   scale: float) -> torch.Tensor:
    """q [H, 1, hd] (qkv_rope), caches [KV, ctx, hd] -> o [1, H * hd] (gpt-oss decode, keys j0..L-1)."""
    H, _, hd = q.shape
    o = torch.empty(1, H * hd, dtype=q.dtype, device=q.device)
    with _on(q.device):
        _sink_attn_kernel[(H,)](q, kc, vc, sinks, o, j0, L, kc.shape[1], scale, REP=H // kc.shape[0], HD=hd,
                                BL=64, num_warps=4, enable_fp_fusion=False)
    return o


DECODE_ATTN = __import__("os").environ.get("LZLLM_DECODE_ATTN", "1") != "0"    # spec/SPEC_44_decode_attention.md


@triton.jit(do_not_specialize=["pos0", "W", "j_start", "CH", "S"])     # these change every step: no recompiles
def _dattn_kernel(Q, KC, VC, WS, CNT, SINK, O, T, pos0, W, j_start, CH, S, ctx, H, scale,
                  REP: tl.constexpr, HD: tl.constexpr, MP: tl.constexpr, BL: tl.constexpr, HAS_SINK: tl.constexpr,
                  POS=None, SLOT=None, BATCH: tl.constexpr = False):
    """Program (g, s, sq): kv head g, keys [j_start + s*CH, ..+CH) for the T*REP query rows sharing g (row r =
    t*REP + rep), online softmax in fp32. With S > 1 splits each writes its partial max / sum / sum p v to
    the workspace WS (max, sum: [B, KV, S, MP] each, then sum p v [B, KV, S, MP, HD]), and the last of head g to
    finish (atomic count CNT[sq, g], reset after) combines them; then the sink logit joins the denominator and the
    rows go to O[t, h*HD:] in BF16.
    BATCH (spec/SPEC_48 §3.1): sq is a sequence with one query (T = 1) at position POS[sq], keys in slot SLOT[sq] of
    caches [slots, KV, ctx, HD], q [H, B, HD] -> O[sq, h*HD:]; its j_start from its own window; splits past its
    keys add nothing. Without BATCH, B = 1."""
    g = tl.program_id(0)
    s = tl.program_id(1)
    sq = tl.program_id(2)
    NB = tl.num_programs(2)
    r = tl.arange(0, MP)
    d = tl.arange(0, HD)
    t = r // REP
    h = g * REP + r % REP
    rok = r < T * REP
    if BATCH:
        pos0 = tl.load(POS + sq)
        j_start = tl.where(W > 0, tl.maximum(pos0 - W + 1, 0), 0)
        kvo = tl.load(SLOT + sq).to(tl.int64) * (tl.num_programs(0) * ctx * HD)
        q = tl.load(Q + (h * NB + sq)[:, None] * HD + d[None, :], mask=rok[:, None], other=0.0)
        orow = sq * H + h
    else:
        kvo = 0
        q = tl.load(Q + (h * T + t)[:, None] * HD + d[None, :], mask=rok[:, None], other=0.0)
        orow = t * H + h
    pos = pos0 + t
    lo = tl.where(W > 0, tl.maximum(pos - W + 1, 0), 0)
    cs = j_start + s * CH
    ce = tl.minimum(cs + CH, pos0 + T)
    kb = KC + kvo + g * ctx * HD
    vb = VC + kvo + g * ctx * HD
    m = tl.full([MP], -1e30, tl.float32)
    l = tl.zeros([MP], dtype=tl.float32)
    acc = tl.zeros([MP, HD], dtype=tl.float32)
    for j in range(cs, ce, BL):
        jj = j + tl.arange(0, BL)
        jok = jj < ce
        k = tl.load(kb + jj[:, None] * HD + d[None, :], mask=jok[:, None], other=0.0)
        sc = tl.dot(q, tl.trans(k)) * scale
        vis = (jj[None, :] <= pos[:, None]) & (jj[None, :] >= lo[:, None]) & jok[None, :]
        sc = tl.where(vis, sc, -1e30)
        mn = tl.maximum(m, tl.max(sc, 1))
        p = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        a = tl.exp(m - mn)
        l = l * a + tl.sum(p, 1)
        v = tl.load(vb + jj[:, None] * HD + d[None, :], mask=jok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m = mn
    last = True
    if S > 1:
        gb = sq * tl.num_programs(0) + g
        N = NB * tl.num_programs(0) * S * MP
        PM = WS
        PL = WS + N
        PA = WS + 2 * N
        o = (gb * S + s) * MP + r
        tl.store(PM + o, m)
        tl.store(PL + o, l)
        tl.store(PA + o[:, None] * HD + d[None, :], acc)
        last = tl.atomic_add(CNT + gb, 1, sem="acq_rel", scope="gpu") == S - 1
        if last:
            m = tl.full([MP], -1e30, tl.float32)
            l = tl.zeros([MP], dtype=tl.float32)
            acc = tl.zeros([MP, HD], dtype=tl.float32)
            for i in range(0, S):
                o = (gb * S + i) * MP + r
                mi = tl.load(PM + o, volatile=True)
                mn = tl.maximum(m, mi)
                a = tl.exp(m - mn)
                b = tl.exp(mi - mn)
                l = l * a + tl.load(PL + o, volatile=True) * b
                acc = acc * a[:, None] + tl.load(PA + o[:, None] * HD + d[None, :], volatile=True) * b[:, None]
                m = mn
            tl.store(CNT + gb, 0)
    if last:
        if HAS_SINK:
            sk = tl.load(SINK + h, mask=rok, other=0.0).to(tl.float32)
            mx = tl.maximum(m, sk)
            e = tl.exp(m - mx)
            den = l * e + tl.exp(sk - mx)
            acc = acc * e[:, None]
        else:
            den = l
        tl.store(O + orow[:, None] * HD + d[None, :], (acc / den[:, None]).to(tl.bfloat16), mask=rok[:, None])


_dattn_ws: dict = {}
SPLIT_MIN = int(__import__("os").environ.get("LZLLM_DECODE_ATTN_SPLIT_MIN", "256"))
PROGRAMS = 512          # split so that ~this many programs run (fewer, longer splits: a shorter combine tail)
NUM_WARPS = 0           # 0: by head_dim
BLOCK = 0               # keys per block; 0: by head_dim
CH_MIN = 256


def decode_attention(q: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, pos0, scale: float | None = None,
                     window: int | None = None, sinks: torch.Tensor | None = None) -> torch.Tensor:
    """Split-K attention for a few query tokens (T * REP <= 64), one launch: q [H, T, hd] (RoPE applied), caches
    [KV, ctx, hd] with this step's keys written; query t at position pos0 + t sees keys max(0, i - W + 1) .. i.
    -> o [T, H * hd]. Up to SPLIT_MIN keys one program per kv head, beyond ~512 programs in all.
    pos0 a Batch (spec/SPEC_48 §3.1): q [H, B, hd], one query per sequence, caches [slots, KV, ctx, hd]; the
    splits are sized by the longest sequence."""
    H, T, hd = q.shape
    batch = isinstance(pos0, Batch)
    if batch:
        KV, ctx = kc.shape[1], kc.shape[2]
        NB, Tq = T, 1
        span = pos0.max_pos + 1 if not window else min(pos0.max_pos + 1, window)
        j_start, p0 = 0, 0
    else:
        KV, ctx = kc.shape[0], kc.shape[1]
        NB, Tq = 1, T
        W = window or 0
        j_start = max(0, pos0 - W + 1) if W else 0
        span = pos0 + T - j_start
        p0 = pos0
    REP = H // KV
    MP = max(16, triton.next_power_of_2(Tq * REP))
    W = window or 0
    BL = BLOCK or (32 if hd <= 64 else 16)          # measured on gfx1100 / gfx1201 (spec/SPEC_44 §6)
    nw = NUM_WARPS or (4 if hd >= 256 else 2)
    if span <= SPLIT_MIN:
        CH, S = span, 1
    else:
        per = -(-span // max(1, PROGRAMS // (KV * NB)))
        CH = max(CH_MIN, -(-per // BL) * BL)
        S = -(-span // CH)
    dev = q.device
    ws = _dattn_ws.get(dev)
    n = NB * KV * S * MP
    if ws is None or ws[0].numel() < n * (hd + 2) or ws[1].numel() < NB * KV:
        ws = _dattn_ws[dev] = (torch.empty(max(n * (hd + 2), 1), dtype=torch.float32, device=dev),
                               torch.zeros(max(NB * KV, 64), dtype=torch.int32, device=dev))
    buf, cnt = ws
    o = torch.empty(T, H * hd, dtype=q.dtype, device=dev)
    kw = {}
    if batch:
        pt, st = pos0.on(dev)
        kw = dict(POS=pt, SLOT=st, BATCH=True)
    with _on(dev):
        _dattn_kernel[(KV, S, NB)](q, kc, vc, buf, cnt, sinks if sinks is not None else buf, o,
                                   Tq, p0, W, j_start, CH, S, ctx, H, scale if scale is not None else hd ** -0.5,
                                   REP=REP, HD=hd, MP=MP, BL=BL, HAS_SINK=sinks is not None, **kw, num_warps=nw,
                                   enable_fp_fusion=False)
    return o


def decode_attention_ok(heads: int, kv_heads: int, T: int, pos0=None) -> bool:
    """decode_attention applies (few query rows; LZLLM_DECODE_ATTN). A batched decode (pos0 a Batch) always takes
    it: batching is only enabled with LZLLM_DECODE_ATTN on (spec/SPEC_48 §3.1)."""
    return isinstance(pos0, Batch) or DECODE_ATTN and T * (heads // kv_heads) <= 64


# cheap launches in the decode loop (launch.py, LZLLM_FAST_LAUNCH)
from .launch import fast as _fast  # noqa: E402
_sandwich_kernel = _fast(_sandwich_kernel)
_gelu_mul_kernel = _fast(_gelu_mul_kernel)
_rmsnorm_kernel = _fast(_rmsnorm_kernel)
_qkv_rope_kernel = _fast(_qkv_rope_kernel)
_silu_mul_kernel = _fast(_silu_mul_kernel)
_wsum_kernel = _fast(_wsum_kernel)
_gptoss_glu_kernel = _fast(_gptoss_glu_kernel)
_sink_attn_kernel = _fast(_sink_attn_kernel)
_dattn_kernel = _fast(_dattn_kernel)

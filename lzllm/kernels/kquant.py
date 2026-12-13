"""llama.cpp k-quant weights (GGUF Q4_K / Q5_K / Q6_K, and Q8_0) on the GPU, as QLinear formats.

Zero-copy: the parts are the tensor's GGUF blocks as they are in the file ({"blk": u8 [n, row bytes]}), so a
model loads by copying file bytes to the GPU; the kernels unpack the blocks (spec/SPEC_19_gguf_kquant.md).

  q4_k  144 B / 256: d f16, dmin f16, scales[12] (8 scales + 8 mins, 6-bit packed), qs[128]
  q5_k  176 B / 256: d, dmin, scales[12], qh[32], qs[128]
  q6_k  210 B / 256: ql[128], qh[64], scales i8[16], d f16
  q8_0   34 B /  32: d f16, qs i8[32]          (8 blocks form one 256-element step here)
  q2_k    84 B / 256: scales[16] (scale 4 bits | min 4 bits), qs[64] (2 bits), d f16, dmin f16
  q3_k   110 B / 256: hmask[32], qs[64] (2 low bits), scales[12] (16 x 6-bit, offset 32), d f16
  iq4_xs 136 B / 256: d f16, scales_h u16, scales_l[4] (8 x 6-bit, offset 32), qs[128] (4-bit indices into
                      the IQ4_NL table)
  mxfp4   17 B /  32: e8m0 scale, qs[16] (FP4 E2M1; element 2i in the low nibble, 2i+1 in the high one: the
                      order of HF gpt-oss checkpoints, spec/SPEC_38_gpt_oss.md)

Element e (0..255) of a 256-step, as ggml's dequantize_row_*:
  q4_k / q5_k  j = e/32, c = e/64, l = e%32: q = nibble (j%2) of qs[32c + l] (+ 16 * bit j of qh[l]);
               w = d * sc[j] * q - dmin * mn[j]; sc / mn unpacked from scales (get_scale_min_k4)
  q6_k         h = e/128, quad = e%128/32: q = (ql[64h + 32(quad%2) + l] >> 4(quad/2)) & 15
               | ((qh[32h + l] >> 2 quad) & 3) << 4, minus 32;  w = d * sc[8h + 2 quad + l/16] * q
  q8_0         w = d[e/32] * qs[e]
  q2_k / q3_k  h = e/128, j = e%128/32, s = e%32/16, l = e%16: q = (qs[32h + 16s + l] >> 2j) & 3, scale
               index 8h + 2j + s; q2_k w = d * (sc & 15) * q - dmin * (sc >> 4); q3_k w = d * (sc - 32) *
               (q - 4 * !(hmask[16s + l] >> 4h + j & 1))
  iq4_xs       b = e/32, l = e%32: idx = nibble (l/16) of qs[16b + l%16]; w = d * (ls_b - 32) * kvalues[idx]
  mxfp4        b = e/32, l = e%32: idx = nibble (l%2) of qs_b[l/2]; w = E2M1[idx] * 2^(s_b - 127)
Products are formed in fp32 like ggml (llama.cpp's GPU path also quantizes the activations to 8 bits;
here they stay BF16 / fp32, so results agree to rounding, not bit for bit).

Q / K projections: llama.cpp's converter stored their rows permuted (RoPE on adjacent pairs). With
parts["_perm"] = head_dim, HF row R = h*D + i*D/2 + t is read from file row h*D + 2t + i (the converter's
w.reshape(heads, 2, D/2, k).swapaxes(1, 2)), so outputs come in HF order and the engine's HF-style RoPE applies.

matmul        y[M, n] = x @ W^T for M <= 2 (decode): GEMV, fp32 weights and accumulation, BN rows per program
matmul_large  y = x @ W^T with W dequantized to BF16 in registers and fed to tl.dot ([BM, BN] tiles); every M
              tile dequantizes W again, so it wins for small / medium M only
decode        W -> BF16 [n, k] (then a BF16 GEMM: large M, and LZLLM_FUSED_MAX_M=0 for bit-exact checks)
rows          selected rows -> BF16 (embedding lookup)

route() picks one per call from ROUTES (measured on the 70B Llama shapes, tests/bench_kquant.py):
"gemv", a matmul_large config (BM, BN, warps), or None (decode + GEMM). LZLLM_KQ_MM=0: GEMV up to
LZLLM_FUSED_MAX_M, decode + GEMM above.
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from .launch import on as _on

FMT_ID = {"q4_k": 0, "q5_k": 1, "q6_k": 2, "q8_0": 3, "q2_k": 4, "q3_k": 5, "iq4_xs": 6, "mxfp4": 7, "iq4_nl": 8,
          "q5_1": 9}
ROW_BYTES = {"q4_k": (256, 144), "q5_k": (256, 176), "q6_k": (256, 210), "q8_0": (32, 34), "q2_k": (256, 84),
             "q3_k": (256, 110), "iq4_xs": (256, 136), "mxfp4": (256, 136),
             "iq4_nl": (32, 18), "q5_1": (32, 24)}   # elements, bytes per block
MM_ENABLED = os.environ.get("LZLLM_KQ_MM", "1") != "0"

# arch -> fmt -> [(max M, route)], first match wins; past the last row: decode + GEMM
_G = (2, "gemv")
ROUTES = {
    "gfx1201": {"q4_k": [_G, (8, (16, 16, 4)), (32, (32, 32, 4)), (1 << 30, (64, 64, 8))],
                "q5_k": [_G, (8, (16, 16, 4)), (32, (32, 32, 4)), (128, (64, 64, 8))],
                "q6_k": [_G, (64, (16, 16, 4))],
                "q8_0": [_G, (16, (16, 16, 4))]},
    "gfx1100": {"q4_k": [_G, (8, (16, 16, 4)), (256, (32, 32, 4))],
                "q5_k": [_G, (8, (16, 16, 4)), (64, (32, 32, 4))],
                "q6_k": [_G, (8, (16, 16, 4))],
                "q8_0": [_G, (16, (16, 16, 4))]},
}
_DEFAULT = [_G, (16, (16, 16, 4))]
GEMV = {"gfx1201": (4, 2), "gfx1100": (8, 4)}          # (rows per program, warps); default (8, 4)
_arch: dict[int, str] = {}


def arch(device: torch.device) -> str:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _arch:
        p = torch.cuda.get_device_properties(idx)
        _arch[idx] = p.gcnArchName.split(":")[0] if torch.version.hip else f"sm_{p.major}{p.minor}"
    return _arch[idx]


def route(device: torch.device, fmt: str, m: int, fused_max_m: int):
    """'gemv', (BM, BN, warps) for matmul_large, or None (decode + GEMM)."""
    if fused_max_m <= 0:
        return None
    if not MM_ENABLED:
        return "gemv" if m <= fused_max_m else None
    for mx, r in ROUTES.get(arch(device), {}).get(fmt, _DEFAULT):
        if m <= mx:
            return r
    return None


@triton.jit
def _f16(B, off):
    """fp32 of the little-endian f16 at byte offset off."""
    lo = tl.load(B + off).to(tl.uint16)
    hi = tl.load(B + off + 1).to(tl.uint16)
    return (lo | (hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _deq(B, r, kb, RB, e, FMT: tl.constexpr, PERM: tl.constexpr):
    """fp32 weights [BN, 256] of 256-step kb of HF rows r ([BN, 1] int64); RB = bytes per row;
    e = arange(256)[None, :]."""
    if PERM > 0:            # Q / K: HF row h*D + i*D/2 + t lives in file row h*D + 2t + i
        w_ = r % PERM
        r = r - w_ + 2 * (w_ % (PERM // 2)) + w_ // (PERM // 2)
    j = e // 32
    l = e % 32
    if FMT == 0 or FMT == 1:
        bb = 144 if FMT == 0 else 176
        base = B + r * RB + kb * bb
        d = _f16(base, 0)
        dm = _f16(base, 2)
        a = tl.load(base + 4 + j % 4)              # get_scale_min_k4
        b = tl.load(base + 8 + j % 4)
        c = tl.load(base + 12 + j % 4)
        lo4 = j < 4
        sc = tl.where(lo4, a & 63, (c & 15) | ((a >> 6) << 4)).to(tl.float32)
        mn = tl.where(lo4, b & 63, (c >> 4) | ((b >> 6) << 4)).to(tl.float32)
        qoff = 16 if FMT == 0 else 48
        qb = tl.load(base + qoff + (e // 64) * 32 + l)
        q = tl.where(j % 2 == 1, qb >> 4, qb & 15).to(tl.float32)
        if FMT == 1:
            h = tl.load(base + 16 + l)
            q += ((h >> j.to(tl.uint8)) & 1).to(tl.float32) * 16.0
        w = (d * sc) * q - dm * mn
    elif FMT == 2:
        base = B + r * RB + kb * 210
        h = e // 128
        quad = (e % 128) // 32
        qlb = tl.load(base + h * 64 + (quad % 2) * 32 + l)
        qhb = tl.load(base + 128 + h * 32 + l)
        lo = (qlb >> ((quad // 2) * 4).to(tl.uint8)) & 15
        hb = (qhb >> (quad * 2).to(tl.uint8)) & 3
        q = (lo | (hb << 4)).to(tl.int32) - 32
        sc = tl.load(base + 192 + h * 8 + quad * 2 + l // 16).to(tl.int8, bitcast=True).to(tl.float32)
        d = _f16(base, 208)
        w = (d * sc) * q.to(tl.float32)
    elif FMT == 3:
        base = B + r * RB + (kb * 8 + j) * 34
        d = _f16(base, 0)
        q = tl.load(base + 2 + l).to(tl.int8, bitcast=True).to(tl.float32)
        w = d * q
    elif FMT == 4 or FMT == 5:
        h = e // 128
        jj = (e % 128) // 32
        s = (e % 32) // 16
        ll = e % 16
        si = h * 8 + jj * 2 + s
        if FMT == 4:
            base = B + r * RB + kb * 84
            sc = tl.load(base + si)
            qb = tl.load(base + 16 + h * 32 + s * 16 + ll)
            q = ((qb >> (2 * jj).to(tl.uint8)) & 3).to(tl.float32)
            w = (_f16(base, 80) * (sc & 15).to(tl.float32)) * q - _f16(base, 82) * (sc >> 4).to(tl.float32)
        else:
            base = B + r * RB + kb * 110
            lo = (tl.load(base + 96 + si % 8) >> (4 * (si // 8)).to(tl.uint8)) & 15
            hi = (tl.load(base + 104 + si % 4) >> (2 * (si // 4)).to(tl.uint8)) & 3
            sc = (lo | (hi << 4)).to(tl.int32) - 32
            qb = tl.load(base + 32 + h * 32 + s * 16 + ll)
            hm = tl.load(base + s * 16 + ll)
            q = ((qb >> (2 * jj).to(tl.uint8)) & 3).to(tl.int32) - tl.where(((hm >> (h * 4 + jj).to(tl.uint8)) & 1) == 1, 0, 4)
            w = (_f16(base, 108) * sc.to(tl.float32)) * q.to(tl.float32)
    elif FMT == 6:
        base = B + r * RB + kb * 136
        sh = tl.load(base + 2).to(tl.int32) | (tl.load(base + 3).to(tl.int32) << 8)
        ls = ((tl.load(base + 4 + j // 2) >> (4 * (j % 2)).to(tl.uint8)) & 15).to(tl.int32) | (((sh >> (2 * j)) & 3) << 4)
        qb = tl.load(base + 8 + j * 16 + l % 16)
        idx = tl.where(l < 16, qb & 15, qb >> 4).to(tl.int32)
        w = (_f16(base, 0) * (ls - 32).to(tl.float32)) * _iq4nl(idx)
    elif FMT == 8:          # iq4_nl: [d f16, qs 16]; element l < 16 low nibble of qs[l], else high of qs[l - 16]
        base = B + r * RB + (kb * 8 + j) * 18
        qb = tl.load(base + 2 + l % 16)
        idx = tl.where(l < 16, qb & 15, qb >> 4).to(tl.int32)
        w = _f16(base, 0) * _iq4nl(idx)
    elif FMT == 9:          # q5_1: [d f16, m f16, qh u32, qs 16]; 5th bit of element l is bit l of qh
        base = B + r * RB + (kb * 8 + j) * 24
        qb = tl.load(base + 8 + l % 16)
        hb = tl.load(base + 4 + l // 8)
        q = tl.where(l < 16, qb & 15, qb >> 4).to(tl.int32) | (((hb >> (l % 8).to(tl.uint8)) & 1).to(tl.int32) << 4)
        w = _f16(base, 0) * q.to(tl.float32) + _f16(base, 2)
    else:
        base = B + r * RB + kb * 136 + j * 17
        sb = tl.load(base).to(tl.int32)
        qb = tl.load(base + 1 + l // 2)
        idx = tl.where(l % 2 == 1, qb >> 4, qb & 15).to(tl.int32)
        # 2^(s - 127) from the exponent bits; s = 0 is the subnormal 2^-127
        sc = tl.where(sb == 0, (1 << 22), sb << 23).to(tl.float32, bitcast=True)
        w = _e2m1(idx) * sc
    return w


@triton.jit
def _e2m1(i):
    """FP4 E2M1 value of the 4-bit code i (fp32): [0, .5, 1, 1.5, 2, 3, 4, 6], bit 3 = sign."""
    m = i & 7
    a = tl.where(m < 4, m.to(tl.float32) * 0.5, tl.where(m == 4, 2.0, tl.where(m == 5, 3.0, tl.where(m == 6, 4.0, 6.0))))
    return tl.where(i >= 8, -a, a)


@triton.jit
def _iq4nl(i):
    """ggml kvalues_iq4nl[i] (fp32), a 4-level select tree."""
    b0 = (i & 1) == 1
    b1 = (i & 2) == 2
    b2 = (i & 4) == 4
    a0 = tl.where(b1, tl.where(b0, -65.0, -83.0), tl.where(b0, -104.0, -127.0))
    a1 = tl.where(b1, tl.where(b0, -10.0, -22.0), tl.where(b0, -35.0, -49.0))
    a2 = tl.where(b1, tl.where(b0, 38.0, 25.0), tl.where(b0, 13.0, 1.0))
    a3 = tl.where(b1, tl.where(b0, 113.0, 89.0), tl.where(b0, 69.0, 53.0))
    return tl.where(i >= 8, tl.where(b2, a3, a2), tl.where(b2, a1, a0))


@triton.jit
def _gemv_kernel(X, B, Y, N, NB, K, RB, sxm, GI, BN: tl.constexpr, FMT: tl.constexpr, PERM: tl.constexpr,
                 GROUPED: tl.constexpr = False):
    """GROUPED: B holds G matrices of N rows stacked along the rows; program column m computes
    y[m] = x[m] @ W_{GI[m]}^T (sxm = 0: the same x for every m)."""
    pid = tl.program_id(0)
    m = tl.program_id(1)
    rows = pid * BN + tl.arange(0, BN)
    ok = rows < N
    r = tl.where(ok, rows, 0).to(tl.int64)[:, None]
    if GROUPED:
        r += tl.load(GI + m).to(tl.int64) * N
    e = tl.arange(0, 256)[None, :]
    acc = tl.zeros([BN], dtype=tl.float32)
    for kb in range(NB):
        w = _deq(B, r, kb, RB, e, FMT, PERM)
        x = tl.load(X + m * sxm + kb * 256 + e, mask=kb * 256 + e < K, other=0.0).to(tl.float32)
        acc += tl.sum(w * x, 1)
    tl.store(Y + m * N + rows, acc.to(tl.bfloat16), mask=ok)


@triton.jit
def _mm_kernel(X, B, Y, M, N, NB, K, RB, sxm, BM: tl.constexpr, BN: tl.constexpr, FMT: tl.constexpr,
               PERM: tl.constexpr):
    """Prefill: y[BM, BN] tile = x @ W^T with W dequantized in registers (BF16, as decode) and fed to tl.dot."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    okm = rm < M
    okn = rn < N
    r = tl.where(okn, rn, 0).to(tl.int64)[:, None]
    e = tl.arange(0, 256)[None, :]
    xr = tl.where(okm, rm, 0).to(tl.int64)[:, None]
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for kb in range(NB):
        w = _deq(B, r, kb, RB, e, FMT, PERM).to(tl.bfloat16)
        x = tl.load(X + xr * sxm + kb * 256 + e, mask=kb * 256 + e < K, other=0.0)
        acc += tl.dot(x, tl.trans(w))
    tl.store(Y + rm.to(tl.int64)[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=okm[:, None] & okn[None, :])


@triton.jit
def _decode_kernel(B, IDS, OUT, N, NB, K, RB, BN: tl.constexpr, FMT: tl.constexpr, PERM: tl.constexpr,
                   GATHER: tl.constexpr):
    pid = tl.program_id(0)
    kb = tl.program_id(1)
    o = pid * BN + tl.arange(0, BN)
    ok = o < N
    if GATHER:
        src = tl.load(IDS + tl.where(ok, o, 0))
    else:
        src = tl.where(ok, o, 0)
    r = src.to(tl.int64)[:, None]
    e = tl.arange(0, 256)[None, :]
    w = _deq(B, r, kb, RB, e, FMT, PERM)
    tl.store(OUT + o.to(tl.int64)[:, None] * K + kb * 256 + e, w.to(tl.bfloat16), mask=ok[:, None] & (kb * 256 + e < K))


class KQuant:
    """FORMATS entry for one GGUF type (matmul / matmul_large / decode / rows, as kernels.zn4).
    parts: {"blk": u8 [n, row bytes] (the file's blocks), "_perm": head_dim of a permuted Q / K or 0}."""

    def __init__(self, fmt: str):
        self.fmt, self.id = fmt, FMT_ID[fmt]

    def _rb(self, k: int) -> int:
        """Bytes per row. K need not be a multiple of 256 (MXFP4 of gpt-oss: 2880): rows are then padded with
        zero blocks to whole 256-element steps (mxfp4_pack) and the kernels mask the columns >= K."""
        el, by = ROW_BYTES[self.fmt]
        return -(-k // 256) * (256 // el) * by

    def matmul(self, x: torch.Tensor, p: dict, n: int, k: int, out: torch.Tensor | None = None) -> torch.Tensor:
        m = x.shape[0]
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        y = out if out is not None else torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
        bn, warps = GEMV.get(arch(x.device), (8, 4))
        with _on(x.device):
            _gemv_kernel[(triton.cdiv(n, bn), m)](x, p["blk"], y, n, -(-k // 256), k, self._rb(k), x.stride(0), y,
                                                  BN=bn, FMT=self.id, PERM=p.get("_perm", 0), num_warps=warps)
        return y

    def matmul_large(self, x: torch.Tensor, p: dict, n: int, k: int, cfg=None) -> torch.Tensor:
        m = x.shape[0]
        bm, bn, warps = cfg or (64, 64, 8)
        y = torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
        with _on(x.device):
            _mm_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn))](x, p["blk"], y, m, n, -(-k // 256), k, self._rb(k), x.stride(0),
                                                                BM=bm, BN=bn, FMT=self.id, PERM=p.get("_perm", 0),
                                                                num_warps=warps)
        return y

    def decode(self, p: dict, n: int, k: int, out: torch.Tensor) -> torch.Tensor:
        o = out[:n * k].view(n, k)
        bn = 8
        with _on(p["blk"].device):
            _decode_kernel[(triton.cdiv(n, bn), -(-k // 256))](p["blk"], o, o, n, -(-k // 256), k, self._rb(k), BN=bn,
                                                           FMT=self.id, PERM=p.get("_perm", 0), GATHER=False,
                                                           num_warps=4)
        return o

    def rows(self, p: dict, ids: torch.Tensor, n: int, k: int, out: torch.Tensor | None = None) -> torch.Tensor:
        ids = ids.reshape(-1).to(torch.int32).contiguous()
        t = ids.numel()
        o = out if out is not None else torch.empty(t, k, dtype=torch.bfloat16, device=ids.device)
        with _on(ids.device):
            _decode_kernel[(triton.cdiv(t, 4), -(-k // 256))](p["blk"], ids, o, t, -(-k // 256), k, self._rb(k), BN=4,
                                                          FMT=self.id, PERM=p.get("_perm", 0), GATHER=True,
                                                          num_warps=4)
        return o


FORMATS = {f: KQuant(f) for f in FMT_ID}


def mxfp4_pack(blocks: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """HF MXFP4 blocks [N, K/32, 16] u8 + e8m0 scales [N, K/32] u8 -> the `mxfp4` rows [N, K/32 * 17]
    ([scale, qs[16]] per 32 elements; the bits as they are)."""
    n, g = scales.shape
    rows = torch.cat([scales.reshape(n, g, 1), blocks.reshape(n, g, 16)], -1)
    pad = -g % 8                     # whole 256-element steps: zero blocks (scale 0, codes 0) decode to 0
    if pad:
        rows = torch.cat([rows, torch.zeros(n, pad, 17, dtype=torch.uint8)], 1)
    return rows.reshape(n, -1).contiguous()

# ------------------------------------------------------------------ MoE: experts stacked (qwen35._stack_experts)
GROUPED_ENABLED = os.environ.get("LZLLM_KQ_GROUPED", "1") != "0"


def concat(parts: list[dict]) -> dict:
    """Stack the blocks of G matrices of the same type / shape along the rows (exact, rows are independent)."""
    if any(p.get("_perm") for p in parts):
        raise ValueError("permuted Q / K rows cannot be stacked")
    return {"blk": torch.cat([p["blk"] for p in parts]), "_fmt": parts[0]["_fmt"]}


def grouped_gemv(x: torch.Tensor, p: dict, gi: torch.Tensor, n: int, k: int,
                 out: torch.Tensor | None = None) -> torch.Tensor:
    """y[j] = x[j or 0] @ W_{gi[j]}^T for the matrices stacked by concat(); one launch, no host sync.
    Bit-identical to FORMATS[fmt].matmul(x[j], W_{gi[j]}) (same kernel, same accumulation order)."""
    f = FORMATS[p["_fmt"]]
    if x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    x = x.contiguous()
    g = gi.numel()
    y = out if out is not None else torch.empty(g, n, dtype=torch.bfloat16, device=x.device)
    bn, warps = GEMV.get(arch(x.device), (8, 4))
    with _on(x.device):
        _gemv_kernel[(triton.cdiv(n, bn), g)](x, p["blk"], y, n, -(-k // 256), k, f._rb(k), 0 if x.shape[0] == 1 else k,
                                              gi, BN=bn, FMT=f.id, PERM=0, GROUPED=True, num_warps=warps)
    return y


# cheap launches in the decode loop (launch.py, LZLLM_FAST_LAUNCH)
from .launch import fast as _fast  # noqa: E402
_gemv_kernel = _fast(_gemv_kernel)
_mm_kernel = _fast(_mm_kernel)
_decode_kernel = _fast(_decode_kernel)

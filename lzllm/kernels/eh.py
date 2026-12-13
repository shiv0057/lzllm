"""EH v2: capacity-oriented lossless BF16 weight format with entropy-coded exponents (design doc §7.6.3).

Parts of one weight W[N, K] (K % 128 == 0):
  sm       uint8 [N, K]      sign(1) | mantissa(7), natural order
  bits     int32 [W + 3]     exponent bitstreams, MSB-first. Row r is split into 32 lane streams
                             (column c -> lane c % 32, position c // 32), concatenated per row without
                             padding; each row starts on a word boundary
  rowstart int32 [N]         first word of each row
  slen     uint8 [N, 32]     bit length of each lane stream minus sbase[row] (prefix-summed in the kernel)
  sbase    int16 [N]         shortest lane of the row, in bits (compact layout, spec/SPEC_20_moe_compression.md).
                             Without sbase (older models, or a row spread > 255): slen is int16 [N, 32], the
                             lane lengths themselves. Both layouts load as stored.
  lim      int32 [16]        canonical Huffman limits (left-justified to LMAX bits)
  off      int32 [16]        rank offset per code length
  sym      int16 [256]       symbol by canonical rank
  rbase    uint8 [N]         symbol = (exp - rbase[row]) & 255; all zero = tensor-wide symbols
Canonical Huffman, length-limited to LMAX = 12 (JPEG Annex K.3).
"""
from __future__ import annotations

import heapq

import torch
import triton
import triton.language as tl

from .launch import on as _on

from . import tuning

LMAX = 12
L = 32
CHUNK_ROWS = 1024
PARTS = ("sm", "bits", "rowstart", "slen", "lim", "off", "sym", "rbase")     # + "sbase" (compact layout)
import os as _os
COMPACT = _os.environ.get("LZLLM_EH_COMPACT", "1") != "0"     # encode: 0 = old int16 lane lengths (A/B)


def supported(shape: tuple[int, ...]) -> bool:
    return len(shape) == 2 and shape[1] % (L * 4) == 0 and shape[0] % 8 == 0 and shape[1] // L * LMAX < 65536


def _code_lengths(freq: list[int]) -> list[int]:
    syms = [s for s, f in enumerate(freq) if f > 0]
    lens = [0] * len(freq)
    if len(syms) == 1:
        lens[syms[0]] = 1
        return lens
    heap = [(freq[s], i, [s]) for i, s in enumerate(syms)]
    heapq.heapify(heap)
    cnt = len(heap)
    while len(heap) > 1:
        f1, _, a = heapq.heappop(heap); f2, _, b = heapq.heappop(heap)
        for s in a + b: lens[s] += 1
        heapq.heappush(heap, (f1 + f2, cnt, a + b)); cnt += 1
    nbits = [0] * 64
    for s in syms: nbits[lens[s]] += 1
    for i in range(63, LMAX, -1):
        while nbits[i] > 0:
            j = i - 2
            while nbits[j] == 0: j -= 1
            nbits[i] -= 2; nbits[i - 1] += 1; nbits[j + 1] += 2; nbits[j] -= 1
    order = sorted(syms, key=lambda s: (-freq[s], s))
    out = [0] * len(freq); k = 0
    for ln in range(1, LMAX + 1):
        for _ in range(nbits[ln]):
            out[order[k]] = ln; k += 1
    return out


def _canonical(lens: list[int]) -> list[int]:
    codes = [0] * len(lens); code = 0
    for ln in range(1, LMAX + 1):
        for s in range(len(lens)):
            if lens[s] == ln:
                codes[s] = code; code += 1
        code <<= 1
    return codes


def _row_hist(w: torch.Tensor, r: int) -> torch.Tensor:
    e = (w[r: r + CHUNK_ROWS].view(torch.int16).to(torch.int32) >> 7) & 0xFF
    h = torch.zeros(e.shape[0], 256, dtype=torch.int32, device=w.device)
    h.scatter_add_(1, e.long(), torch.ones_like(e))
    return h


def _rel_hist(h: torch.Tensor, rb: torch.Tensor) -> torch.Tensor:
    """Histogram of (exp - rb[row]) & 255 from per-row histograms h [n, 256]."""
    idx = (torch.arange(256, device=h.device)[None, :] + rb[:, None].long()) & 0xFF    # rel s -> exp
    return torch.gather(h, 1, idx).sum(0)


def plan(w: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Choose tensor-wide or per-row symbols by estimated size; returns (rbase int32 [N], est. nbytes)."""
    n, k = w.shape
    hs = [_row_hist(w, r) for r in range(0, n, CHUNK_ROWS)]
    h = torch.cat(hs)
    rb_row = h.unfold(1, 15, 1).sum(-1).argmax(1).to(torch.int32)
    best = None
    for rb in (torch.zeros_like(rb_row), rb_row):
        hist = _rel_hist(h, rb).tolist()
        lens = _code_lengths(hist)
        bits = sum(f * l for f, l in zip(hist, lens))
        size = n * k + bits // 8 + n * (4 + (L + 2 if COMPACT else 2 * L)) + (n if bool(rb.any()) else 0) + 640
        if best is None or size < best[1]:
            best = (rb, size)
    return best


def encode(w: torch.Tensor, rb: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    assert w.dtype == torch.bfloat16 and supported(tuple(w.shape))
    n, k = w.shape
    dev = w.device
    if rb is None:
        rb, _ = plan(w)
    hist = torch.zeros(256, dtype=torch.int64, device=dev)
    for r in range(0, n, CHUNK_ROWS):
        hist += _rel_hist(_row_hist(w, r), rb[r: r + CHUNK_ROWS]).to(torch.int64)
    lens = _code_lengths(hist.tolist())
    codes = _canonical(lens)
    order = sorted((s for s in range(256) if lens[s]), key=lambda s: (lens[s], s))
    first, cnt, brank = [0] * (LMAX + 2), [0] * (LMAX + 2), [0] * (LMAX + 2)
    for r, s in enumerate(order):
        ln = lens[s]
        if cnt[ln] == 0: first[ln], brank[ln] = codes[s], r
        cnt[ln] += 1
    lim, off = [0] * 16, [0] * 16
    code = 0
    for ln in range(1, LMAX + 1):
        if cnt[ln] == 0: first[ln] = code
        code = (first[ln] + cnt[ln]) << 1
        lim[ln] = (first[ln] + cnt[ln]) << (LMAX - ln)
        off[ln] = brank[ln] - first[ln]
    symtab = order + [0] * (256 - len(order))
    len_t = torch.tensor(lens, dtype=torch.int64, device=dev)
    code_t = torch.tensor(codes, dtype=torch.int64, device=dev)

    sms, slens, words, rowwords = [], [], [], []
    for r in range(0, n, CHUNK_ROWS):
        u = w[r: r + CHUNK_ROWS].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        nr = u.shape[0]
        sms.append((((u >> 8) & 0x80) | (u & 0x7F)).to(torch.uint8))
        s = (((u >> 7) & 0xFF) - rb[r: r + nr, None]) & 0xFF
        s = s.view(nr, k // L, L).transpose(1, 2).reshape(nr, k).long()
        ln = len_t[s]; cd = code_t[s]
        sl = ln.view(nr, L, k // L).sum(-1)
        rw = (sl.sum(-1) + 31) // 32
        rowoff = torch.cumsum(rw, 0) - rw
        gpos = rowoff[:, None] * 32 + torch.cumsum(ln, 1) - ln
        wi = gpos >> 5; sh = gpos & 31
        tot = int(rw.sum())
        buf = torch.zeros(tot + 1, dtype=torch.int64, device=dev)
        t = 32 - sh - ln
        hi = torch.where(t >= 0, cd << t.clamp(min=0), cd >> (-t).clamp(min=0))
        lo = torch.where(t < 0, (cd << (32 + t).clamp(min=0)) & 0xFFFFFFFF, torch.zeros_like(cd))
        buf.scatter_add_(0, wi.flatten(), hi.flatten())
        buf.scatter_add_(0, (wi + 1).flatten(), lo.flatten())
        words.append(buf[:tot]); rowwords.append(rw); slens.append(sl.to(torch.int32))
        del s, ln, cd, gpos, wi, sh, t, hi, lo, buf
    rw = torch.cat(rowwords)
    rowstart = torch.cumsum(rw, 0) - rw
    assert int(rowstart[-1] + rw[-1]) < 2**31
    allw = torch.cat(words + [torch.zeros(3, dtype=torch.int64, device=dev)])
    allw = torch.where(allw >= 2**31, allw - 2**32, allw).to(torch.int32)
    out = {"sm": torch.cat(sms).contiguous(), "bits": allw.contiguous(), "rowstart": rowstart.to(torch.int32).contiguous(),
           "lim": torch.tensor(lim, dtype=torch.int32, device=dev), "off": torch.tensor(off, dtype=torch.int32, device=dev),
           "sym": torch.tensor(symtab, dtype=torch.int16, device=dev), "rbase": rb.to(torch.uint8).contiguous()}
    sl = torch.cat(slens)
    base = sl.min(1).values
    if COMPACT and int((sl.max(1).values - base).max()) <= 255:
        out["slen"] = (sl - base[:, None]).to(torch.uint8).contiguous()
        out["sbase"] = base.to(torch.int16).contiguous()
    else:
        out["slen"] = sl.to(torch.int16).contiguous()
    return out



@triton.jit
def _slot(P, o):
    """P shifted by o bytes (o: int64, a multiple of P's element size): expert slots (grouped_gemv slot=)."""
    es: tl.constexpr = P.dtype.element_ty.primitive_bitwidth // 8
    return P + o // es

@triton.jit
def _eh_kernel(SM, BITS, RS, SL, LIM, OFF, SYM, RB, SB, X, Y, OUT, N, K, M, GI, XS, SS,
               MP: tl.constexpr, BN: tl.constexpr, MODE: tl.constexpr, ROWBASE: tl.constexpr,
               G: tl.constexpr = 4, LM: tl.constexpr = 12, GROUPED: tl.constexpr = False,
               COMPACT: tl.constexpr = False, SLOTTED: tl.constexpr = False):
    """MODE 0: decode to OUT.  MODE 1: vector GEMV/GEMM.  MODE 2: tl.dot.

    GROUPED (MODE 1, M = 1): G matrices of N rows stacked by `concat` (tables LIM [G, 16], OFF [G, 16],
    SYM [G, 256]); program (i, j) computes rows i*BN.. of matrix GI[j] with input X + j*XS into Y[j, :N],
    exactly as the plain launch computes them. SLOTTED: the matrices are expert slots SS bytes apart
    (hostexperts.py: every part of matrix e at its base + e * SS, each one encoded on its own), so
    every pointer moves by GI[j] * SS and the row index stays local."""
    LN: tl.constexpr = 32
    if GROUPED:
        j = tl.program_id(1)
        e = tl.load(GI + j).to(tl.int32)
        rl = tl.program_id(0) * BN + tl.arange(0, BN)
        if SLOTTED:
            o = e.to(tl.int64) * SS
            SM, BITS, RS, SL = _slot(SM, o), _slot(BITS, o), _slot(RS, o), _slot(SL, o)
            LIM, OFF, SYM, RB, SB = _slot(LIM, o), _slot(OFF, o), _slot(SYM, o), _slot(RB, o), _slot(SB, o)
            rn = rl
        else:
            rn = e * N + rl
            LIM = LIM + e * 16
            OFF = OFF + e * 16
            SYM = SYM + e * 256
        X = X + j * XS
        Y = Y + j * N
    else:
        rn = tl.program_id(0) * BN + tl.arange(0, BN)
        rl = rn
    ll = tl.arange(0, LN)
    rm = tl.arange(0, MP)
    wbase = tl.load(RS + rn).to(tl.int64)[:, None]
    if COMPACT:     # uint8 lane length above the row's shortest lane (SB, int16)
        sl = (tl.load(SL + rn[:, None] * LN + ll[None, :]).to(tl.int32) & 0xFF) + \
            (tl.load(SB + rn).to(tl.int32) & 0xFFFF)[:, None]
    else:
        sl = tl.load(SL + rn[:, None] * LN + ll[None, :]).to(tl.int32) & 0xFFFF
    b = tl.cumsum(sl, axis=1) - sl
    if ROWBASE:
        rb = tl.load(RB + rn).to(tl.int32)[:, None]
    acc = tl.zeros([BN, MP], dtype=tl.float32)
    for p0 in range(0, K // LN, G):
        wi = wbase + (b >> 5)
        sh = (b & 31).to(tl.uint64)
        w0 = tl.load(BITS + wi).to(tl.uint32, bitcast=True).to(tl.uint64)
        w1 = tl.load(BITS + wi + 1).to(tl.uint32, bitcast=True).to(tl.uint64)
        w2 = tl.load(BITS + wi + 2).to(tl.uint32, bitcast=True).to(tl.uint64)
        win = (((w0 << 32) | w1) << sh) | (w2 >> (32 - sh))
        for g in tl.static_range(G):
            v = (win >> (64 - LM)).to(tl.int32)
            ln = tl.full(v.shape, 1, tl.int32)
            for l in tl.static_range(1, LM):
                ln += (v >= tl.load(LIM + l)).to(tl.int32)
            win = win << ln.to(tl.uint64)
            b = b + ln
            rank = tl.load(OFF + ln) + (v >> (LM - ln))
            s = tl.load(SYM + rank).to(tl.int32) & 0xFF
            if ROWBASE:
                s = (s + rb) & 0xFF
            rk = (p0 + g) * LN + ll
            sm = tl.load(SM + rn[:, None] * K + rk[None, :]).to(tl.int32)
            bits = ((sm & 0x80) << 8) | (s << 7) | (sm & 0x7F)
            w = bits.to(tl.int16).to(tl.bfloat16, bitcast=True)
            if MODE == 0:
                tl.store(OUT + rn[:, None] * K + rk[None, :], w)
            elif MODE == 1:
                wf = w.to(tl.float32)
                for m in tl.static_range(MP):
                    if m < M:
                        x = tl.load(X + m * K + rk).to(tl.float32)
                        part = tl.sum(wf * x[None, :], axis=1)
                        acc = acc + tl.where(rm[None, :] == m, part[:, None], 0.0)
            else:
                xt = tl.load(X + rm[None, :] * K + rk[:, None], mask=rm[None, :] < M, other=0.0)
                acc = tl.dot(w, xt, acc)
    if MODE != 0:
        tl.store(Y + rm[None, :] * N + rl[:, None], acc.to(tl.bfloat16), mask=rm[None, :] < M)


def _args(p):
    return p["sm"], p["bits"], p["rowstart"], p["slen"], p["lim"], p["off"], p["sym"], p["rbase"], p.get("sbase", p["rowstart"])


def _compact(p) -> bool:
    return "sbase" in p


def _rowbase(p) -> bool:
    v = p.get("_rowbase")
    if v is None:       # QLinear sets this once at load time; fallback costs a device sync
        v = p["_rowbase"] = bool(p["rbase"].any())
    return v


def _bn(n: int, pref: int) -> int:
    for bn in (pref, 32, 16, 8):
        if bn <= pref and n % bn == 0:
            return bn
    raise ValueError(f"N={n} not divisible by 8")


def matmul(x: torch.Tensor, p: dict, n: int, k: int, out: torch.Tensor | None = None) -> torch.Tensor:
    m = x.shape[0]
    y = out if out is not None else torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
    if m == 1:     # vector path
        cb, _, warps = tuning.get("eh.m1", x.device)
        bn, mode, mp = _bn(n, cb), 1, 1
    else:          # tl.dot path
        cb, _, warps = tuning.get("eh.dot", x.device)
        bn, mode, mp = _bn(n, max(cb, 16)), 2, 16
    with _on(x.device):   # Triton launches on the *current* device
        _eh_kernel[(n // bn,)](*_args(p), x, y, y, n, k, m, x, 0, 0, MP=mp, BN=bn, MODE=mode, ROWBASE=_rowbase(p),
                                 COMPACT=_compact(p), num_warps=warps)
    return y


def decode(p: dict, n: int, k: int, out: torch.Tensor) -> torch.Tensor:
    out = out.view(-1)[: n * k].view(n, k)
    cb, _, warps = tuning.get("eh.dec", out.device)
    bn = _bn(n, cb)
    with _on(out.device):   # Triton launches on the *current* device
        _eh_kernel[(n // bn,)](*_args(p), out, out, out, n, k, 1, out, 0, 0, MP=1, BN=bn, MODE=0,
                               ROWBASE=_rowbase(p), COMPACT=_compact(p), num_warps=warps)
    return out


def concat(ps: list[dict]) -> dict:
    """Stack several EH weights with the same shape along N, keeping each one's Huffman tables:
    lim / off [G, 16], sym [G, 256]; rowstart is shifted into the concatenated bits (exact)."""
    words, rs, off = [], [], 0
    for p in ps:
        rs.append(p["rowstart"].to(torch.int64) + off)
        words.append(p["bits"])
        off += p["bits"].numel()
    assert off < 2**31
    assert len({_compact(p) for p in ps}) == 1, "eh.concat: mixed lane-length layouts"
    cat = lambda key: torch.cat([p[key] for p in ps]).contiguous()
    return {"sm": cat("sm"), "bits": torch.cat(words).contiguous(), "rowstart": torch.cat(rs).to(torch.int32).contiguous(),
            "slen": cat("slen"), "lim": torch.stack([p["lim"] for p in ps]).contiguous(),
            "off": torch.stack([p["off"] for p in ps]).contiguous(),
            "sym": torch.stack([p["sym"] for p in ps]).contiguous(), "rbase": cat("rbase"),
            "_rowbase": any(_rowbase(p) for p in ps), **({"sbase": cat("sbase")} if _compact(ps[0]) else {})}


def grouped_gemv(x: torch.Tensor, p: dict, gi: torch.Tensor, n: int, k: int, out: torch.Tensor | None = None,
                 slot: int = 0) -> torch.Tensor:
    """y[j] = x[j or 0] @ W_{gi[j]}^T for the matrices stacked by `concat` ([n, k] each); gi stays on the GPU.
    Bit-identical to matmul(x[j], W_{gi[j]}) (a tensor-wide-symbol matrix decodes the same with ROWBASE,
    its rbase being all zero). slot > 0: p holds the parts of matrix 0 of expert slots `slot` bytes apart
    (hostexperts.py; may be host memory the kernel reads over PCIe)."""
    g = gi.numel()
    y = out if out is not None else torch.empty(g, n, dtype=torch.bfloat16, device=x.device)
    cb, _, warps = tuning.get("eh.m1", x.device)
    bn = _bn(n, cb)
    xs = 0 if x.shape[0] == 1 else k
    with _on(x.device):
        _eh_kernel[(n // bn, g)](*_args(p), x, y, y, n, k, 1, gi, xs, slot, MP=1, BN=bn, MODE=1,
                                 ROWBASE=bool(p["_rowbase"]), GROUPED=True, COMPACT=_compact(p),
                                 SLOTTED=slot > 0, num_warps=warps)
    return y


# cheap launches in the decode loop (launch.py, LZLLM_FAST_LAUNCH)
from .launch import fast as _fast  # noqa: E402
_eh_kernel = _fast(_eh_kernel)

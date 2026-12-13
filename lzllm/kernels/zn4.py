"""ZN4-RS: speed-oriented lossless BF16 weight format (see design doc §7.6.2).

Parts of one weight W[N, K] (K % 256 == 0):
  sm     uint8 [N, K]     sign(1) | mantissa(7), natural order
  nib    uint8 [N, K/2]   4-bit exponent code; inside each 256-column group byte b holds column b
                          (low nibble) and b+128 (high nibble). code = exp - rbase[row] (0..14), 15 = escape
  rbase  uint8 [N]        per-row window start, clamped to 1..240 (exp 0 / 255 are always escapes)
  rowptr int32 [N+1]      CSR of escapes: ecol int16 [E] column, eexp uint8 [E] raw exponent
The fused kernels decode every row with one runtime base B0 and rescale the output row by
2^(rbase - B0) (exact: power-of-two scaling of normal numbers).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .launch import on as _on

from . import tuning

B0 = 120
import os as _os
PREFETCH = _os.environ.get("LZLLM_ZN4_PREFETCH", "1") != "0"
FORCE_ROWMAJOR = _os.environ.get("LZLLM_ZN4_ROWMAJOR", "0") == "1"   # A/B: ignore tiling flag (load as row-major)
CHUNK_ROWS = 2048
PARTS = ("sm", "nib", "rbase", "rowptr", "ecol", "eexp")


def supported(shape: tuple[int, ...]) -> bool:
    return len(shape) == 2 and shape[1] % 256 == 0 and shape[1] < 65536 and shape[0] % 16 == 0


def encode(w: torch.Tensor) -> dict[str, torch.Tensor]:
    assert w.dtype == torch.bfloat16 and supported(tuple(w.shape))
    n, k = w.shape
    sms, nibs, prs, cols, exps, rbs = [], [], [], [], [], []
    for r in range(0, n, CHUNK_ROWS):
        u = w[r: r + CHUNK_ROWS].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        e = (u >> 7) & 0xFF
        h = torch.zeros(e.shape[0], 256, dtype=torch.int32, device=w.device)
        h.scatter_add_(1, e.long(), torch.ones_like(e))
        base = h.unfold(1, 15, 1).sum(-1).argmax(1).to(torch.int32).clamp(1, 240)[:, None]
        rbs.append(base[:, 0].to(torch.uint8))
        sms.append((((u >> 8) & 0x80) | (u & 0x7F)).to(torch.uint8))
        code = e - base
        esc = (code < 0) | (code >= 15)
        code = torch.where(esc, torch.full_like(code, 15), code).view(-1, k // 256, 2, 128)
        nibs.append((code[:, :, 0] | (code[:, :, 1] << 4)).to(torch.uint8).reshape(-1, k // 2))
        rr, cc = esc.nonzero(as_tuple=True)
        prs.append(esc.sum(1, dtype=torch.int64)); cols.append(cc.to(torch.int16)); exps.append(e[rr, cc].to(torch.uint8))
    per_row = torch.cat(prs)
    rowptr = torch.zeros(n + 1, dtype=torch.int64, device=w.device)
    rowptr[1:] = torch.cumsum(per_row, 0)
    ecol, eexp = torch.cat(cols), torch.cat(exps)
    if ecol.numel() == 0:   # keep parts non-empty (safetensors / pointer args)
        ecol, eexp = torch.zeros(1, dtype=torch.int16, device=w.device), torch.zeros(1, dtype=torch.uint8, device=w.device)
    return {"sm": torch.cat(sms).contiguous(), "nib": torch.cat(nibs).contiguous(), "rbase": torch.cat(rbs).contiguous(),
            "rowptr": rowptr.to(torch.int32).contiguous(), "ecol": ecol.contiguous(), "eexp": eexp.contiguous()}


def estimate_nbytes(hist_rows: torch.Tensor, k: int) -> int:
    """Size from per-row exponent histograms [N, 256] (for planning without encoding)."""
    n = hist_rows.shape[0]
    win = hist_rows.unfold(1, 15, 1).sum(-1)
    win = win[:, 1:241] if win.shape[1] > 241 else win
    esc = int((k - win.max(1).values).sum())
    return n * k + n * k // 2 + n + 4 * (n + 1) + 3 * esc



@triton.jit
def _slot(P, o):
    """P shifted by o bytes (o: int64, a multiple of P's element size): expert slots (grouped_gemv slot=)."""
    es: tl.constexpr = P.dtype.element_ty.primitive_bitwidth // 8
    return P + o // es

@triton.jit
def _zn4_kernel(SM, NB, RP, EC, EE, RB, X, Y, OUT, N, K, M, B0r, GI, XS, SS,
                MP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, EB: tl.constexpr, MODE: tl.constexpr,
                TILED: tl.constexpr, PREFETCH: tl.constexpr = True, GROUPED: tl.constexpr = False,
                SLOTTED: tl.constexpr = False):
    """MODE 0: decode to OUT (bf16 [N, K]).  MODE 1: vector GEMV/GEMM.  MODE 2: tl.dot.

    TILED: sm / nib stored as [N/16][K/256][16][256 | 128] tiles (each 16x256 block contiguous),
    else row-major. Offsets: sm(r, c) = srow[r] + (c // 256) * GS + c % 256 (nib likewise, half width).

    GROUPED (MODE 1, M = 1): the parts are G matrices of N rows each stacked along N (`concat`); program
    (i, j) computes rows i*BN.. of matrix GI[j] with input X + j*XS into Y[j, :N]. Every row is computed
    exactly as in the plain launch (same loop, same reduction order), only the row index is shifted.
    SLOTTED: expert slots SS bytes apart (hostexperts.py), every pointer moves by GI[j] * SS, rows stay local."""
    if GROUPED:
        j = tl.program_id(1)
        rl = tl.program_id(0) * BN + tl.arange(0, BN)
        if SLOTTED:
            o = tl.load(GI + j).to(tl.int64) * SS
            SM, NB, RP, EC, EE, RB = _slot(SM, o), _slot(NB, o), _slot(RP, o), _slot(EC, o), _slot(EE, o), _slot(RB, o)
            rn = rl
        else:
            rn = tl.load(GI + j).to(tl.int32) * N + rl
        X = X + j * XS
        Y = Y + j * N
    else:
        rn = tl.program_id(0) * BN + tl.arange(0, BN)
        rl = rn
    rm = tl.arange(0, MP)
    acc = tl.zeros([BN, MP], dtype=tl.float32)
    if TILED:
        G = K // 256
        srow = (rn // 16) * G * 4096 + (rn % 16) * 256
        nrow = (rn // 16) * G * 2048 + (rn % 16) * 128
        GS: tl.constexpr = 4096
        GN: tl.constexpr = 2048
    else:
        srow = rn * K
        nrow = rn * (K // 2)
        GS: tl.constexpr = 256
        GN: tl.constexpr = 128
    # escape metadata and the first EB escapes of every row are fetched before the main loop so that
    # their dependent-load latency overlaps the streaming (they are applied after it)
    r0 = tl.load(RP + rn)
    r1 = tl.load(RP + rn + 1)
    nmax = tl.max(r1 - r0)
    if PREFETCH:
        idx0 = r0[:, None] + tl.arange(0, EB)[None, :]
        ok0 = idx0 < r1[:, None]
        col0 = tl.load(EC + idx0, mask=ok0, other=0).to(tl.int32) & 0xFFFF
        ex0 = tl.load(EE + idx0, mask=ok0, other=0).to(tl.int32)
        sme0 = tl.load(SM + srow[:, None] + (col0 // 256) * GS + col0 % 256, mask=ok0, other=0).to(tl.int32)
    else:
        ok0 = tl.zeros([BN, EB], dtype=tl.int1)
        col0 = tl.zeros([BN, EB], dtype=tl.int32)
        ex0 = col0
        sme0 = col0
    rb = tl.load(RB + rn).to(tl.int32)
    if MODE == 0:
        base = rb[:, None]
    else:
        base = B0r
    H: tl.constexpr = 128
    for k0 in range(0, K, BK):
        for g in tl.static_range(BK // 256):
            kg = k0 + g * 256
            gi = kg // 256
            nb = tl.load(NB + nrow[:, None] + gi * GN + tl.arange(0, H)[None, :]).to(tl.int32)
            for h in tl.static_range(2):
                c = (nb >> (4 * h)) & 15
                rk = kg + h * H + tl.arange(0, H)
                sm = tl.load(SM + srow[:, None] + gi * GS + (h * H + tl.arange(0, H))[None, :]).to(tl.int32)
                bits = ((sm & 0x80) << 8) | ((base + c) << 7) | (sm & 0x7F)
                bits = tl.where(c == 15, 0, bits)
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
        d = rb - B0r + 127
        acc = acc * (d << 23).to(tl.float32, bitcast=True)[:, None]
    if MODE == 0:
        tl.debug_barrier()   # main-loop stores must land before escape stores to the same addresses
    for j in range(0, nmax, EB):
        if PREFETCH and j == 0:
            ok, col, ex, sm = ok0, col0, ex0, sme0
        else:
            idx = r0[:, None] + j + tl.arange(0, EB)[None, :]
            ok = idx < r1[:, None]
            col = tl.load(EC + idx, mask=ok, other=0).to(tl.int32) & 0xFFFF
            ex = tl.load(EE + idx, mask=ok, other=0).to(tl.int32)
            sm = tl.load(SM + srow[:, None] + (col // 256) * GS + col % 256, mask=ok, other=0).to(tl.int32)
        bits = ((sm & 0x80) << 8) | (ex << 7) | (sm & 0x7F)
        wv = tl.where(ok, bits, 0).to(tl.int16).to(tl.bfloat16, bitcast=True)
        if MODE == 0:
            tl.store(OUT + rn[:, None] * K + col, wv, mask=ok)
        else:
            wf = wv.to(tl.float32)
            for m in tl.static_range(MP):
                if m < M:
                    xv = tl.load(X + m * K + col, mask=ok, other=0.0).to(tl.float32)
                    part = tl.sum(wf * xv, axis=1)
                    acc = acc + tl.where(rm[None, :] == m, part[:, None], 0.0)
    if MODE != 0:
        tl.store(Y + rm[None, :] * N + rl[:, None], acc.to(tl.bfloat16), mask=rm[None, :] < M)


@triton.jit
def _zn4_mm_kernel(SM, NB, RP, EC, EE, RB, X, Y, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr, TILED: tl.constexpr):
    """Y[M, N] = X[M, K] @ W^T for large M (prefill): each [BN, BK] tile of W is decoded in registers (exact
    bf16, the row's own exponent base) and fed to tl.dot, so the weight is read compressed and never written
    out. Escaped weights (nibble 15, ~0.01-0.02% of them, a few per row) are zero in the tiles and added after
    the main loop as acc[m, r] += x[m, col] * w[r, col]. Accumulation in fp32 (summation order differs from
    decode + BF16 GEMM, like the other fused paths)."""
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    npn = N // BN
    grp = pid // (GM * npn)
    fm = grp * GM
    gs = min(npm - fm, GM)
    pm = fm + (pid % gs)
    pn = (pid % (GM * npn)) // gs
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mok = rm < M
    if TILED:
        G = K // 256
        srow = (rn // 16) * G * 4096 + (rn % 16) * 256
        nrow = (rn // 16) * G * 2048 + (rn % 16) * 128
        GS: tl.constexpr = 4096
        GN: tl.constexpr = 2048
    else:
        srow = rn * K
        nrow = rn * (K // 2)
        GS: tl.constexpr = 256
        GN: tl.constexpr = 128
    rb = tl.load(RB + rn).to(tl.int32)
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        c = k0 + tl.arange(0, BK)
        gi = c // 256
        cc = c % 256
        sm = tl.load(SM + srow[:, None] + (gi * GS + cc)[None, :]).to(tl.int32)
        nb = tl.load(NB + nrow[:, None] + (gi * GN + cc % 128)[None, :]).to(tl.int32)
        nib = (nb >> (4 * (cc // 128))[None, :]) & 15
        bits = ((sm & 0x80) << 8) | ((rb[:, None] + nib) << 7) | (sm & 0x7F)
        bits = tl.where(nib == 15, 0, bits)
        w = bits.to(tl.int16).to(tl.bfloat16, bitcast=True)
        x = tl.load(X + rm[:, None] * K + c[None, :], mask=mok[:, None], other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    r0 = tl.load(RP + rn)
    r1 = tl.load(RP + rn + 1)
    nmax = tl.max(r1 - r0)
    for e in range(0, nmax):
        idx = r0 + e
        ok = idx < r1
        col = tl.load(EC + idx, mask=ok, other=0).to(tl.int32) & 0xFFFF
        ex = tl.load(EE + idx, mask=ok, other=0).to(tl.int32)
        sme = tl.load(SM + srow + (col // 256) * GS + col % 256, mask=ok, other=0).to(tl.int32)
        v = tl.where(ok, ((sme & 0x80) << 8) | (ex << 7) | (sme & 0x7F), 0)
        vf = v.to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        xg = tl.load(X + rm[:, None] * K + col[None, :], mask=mok[:, None] & ok[None, :], other=0.0).to(tl.float32)
        acc += xg * vf[None, :]
    tl.store(Y + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=mok[:, None])


def matmul_large(x: torch.Tensor, p: dict[str, torch.Tensor], n: int, k: int, out: torch.Tensor | None = None,
                 cfg: tuple | None = None) -> torch.Tensor:
    """y[M, N] = x[M, K] @ W^T for any M (meant for prefill, M > FUSED_MAX_M): decode fused into tl.dot."""
    m = x.shape[0]
    y = out if out is not None else torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
    bm, bn, bk, warps, stages = cfg or tuning.get("zn4.mm", x.device)
    while n % bn:
        bn //= 2
    with _on(x.device):
        _zn4_mm_kernel[(triton.cdiv(m, bm) * (n // bn),)](*_args(p), x, y, m, n, k, BM=bm, BN=bn, BK=bk, GM=8,
                                                          TILED=bool(p.get("_tiled")), num_warps=warps,
                                                          num_stages=stages)
    return y


@triton.jit
def _zn4_rows_kernel(SM, NB, RP, EC, EE, RB, IDS, OUT, K, TILED: tl.constexpr, EB: tl.constexpr):
    """OUT[t, :] = W[IDS[t], :] decoded (embedding lookup): program t reads only row IDS[t]. Exact."""
    t = tl.program_id(0)
    r = tl.load(IDS + t).to(tl.int64)
    if TILED:
        G = K // 256
        srow = (r // 16) * G * 4096 + (r % 16) * 256
        nrow = (r // 16) * G * 2048 + (r % 16) * 128
        GS: tl.constexpr = 4096
        GN: tl.constexpr = 2048
    else:
        srow = r * K
        nrow = r * (K // 2)
        GS: tl.constexpr = 256
        GN: tl.constexpr = 128
    rb = tl.load(RB + r).to(tl.int32)
    o = OUT + t.to(tl.int64) * K
    h = tl.arange(0, 128)
    for gi in range(0, K // 256):
        nb = tl.load(NB + nrow + gi * GN + h).to(tl.int32)
        for hh in tl.static_range(2):
            c = (nb >> (4 * hh)) & 15
            sm = tl.load(SM + srow + gi * GS + hh * 128 + h).to(tl.int32)
            bits = ((sm & 0x80) << 8) | ((rb + c) << 7) | (sm & 0x7F)
            bits = tl.where(c == 15, 0, bits)
            tl.store(o + gi * 256 + hh * 128 + h, bits.to(tl.int16).to(tl.bfloat16, bitcast=True))
    tl.debug_barrier()      # escape stores overwrite main-loop stores
    r0 = tl.load(RP + r)
    r1 = tl.load(RP + r + 1)
    for j in range(r0, r1, EB):
        idx = j + tl.arange(0, EB)
        ok = idx < r1
        col = tl.load(EC + idx, mask=ok, other=0).to(tl.int32) & 0xFFFF
        ex = tl.load(EE + idx, mask=ok, other=0).to(tl.int32)
        sm = tl.load(SM + srow + (col // 256) * GS + col % 256, mask=ok, other=0).to(tl.int32)
        bits = ((sm & 0x80) << 8) | (ex << 7) | (sm & 0x7F)
        tl.store(o + col, bits.to(tl.int16).to(tl.bfloat16, bitcast=True), mask=ok)


def rows(p: dict[str, torch.Tensor], ids: torch.Tensor, n: int, k: int, out: torch.Tensor | None = None) -> torch.Tensor:
    """W[ids] ([T, k] bf16) decoding only the referenced rows (embedding lookup)."""
    ids = ids.reshape(-1)
    y = out if out is not None else torch.empty(ids.numel(), k, dtype=torch.bfloat16, device=ids.device)
    if ids.numel():
        with _on(ids.device):
            _zn4_rows_kernel[(ids.numel(),)](*_args(p), ids, y, k, TILED=bool(p.get("_tiled")), EB=16, num_warps=4)
    return y


def _bk(k: int, pref: int) -> int:
    for bk in (pref, 1024, 512, 256):
        if bk <= pref and k % bk == 0:
            return bk
    return 256


def _bn(n: int, pref: int) -> int:
    for bn in (pref, 32, 16, 8):
        if bn <= pref and n % bn == 0:
            return bn
    raise ValueError(f"N={n} not divisible by 8")


def _args(p: dict[str, torch.Tensor]):
    return p["sm"], p["nib"], p["rowptr"], p["ecol"], p["eexp"], p["rbase"]


def matmul(x: torch.Tensor, p: dict[str, torch.Tensor], n: int, k: int, out: torch.Tensor | None = None) -> torch.Tensor:
    """y[M, N] = x[M, K] @ W^T for M <= 16 (fused decode; tl.dot pads the rows to 16)."""
    m = x.shape[0]
    y = out if out is not None else torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
    if m == 1:     # vector path
        cb, ck, warps = tuning.get("zn4.m1", x.device)
        bn, bk, mode, mp = _bn(n, cb), _bk(k, ck), 1, 1
    else:          # tl.dot path
        cb, ck, warps = tuning.get("zn4.dot", x.device)
        bn, bk, mode, mp = _bn(n, max(cb, 16)), _bk(k, ck), 2, 16
    with _on(x.device):   # Triton launches on the *current* device
        _zn4_kernel[(n // bn,)](*_args(p), x, y, y, n, k, m, B0, x, 0, 0, MP=mp, BN=bn, BK=bk, EB=16, MODE=mode,
                                 TILED=bool(p.get("_tiled")), PREFETCH=PREFETCH, num_warps=warps)
    return y


def grouped_gemv(x: torch.Tensor, p: dict[str, torch.Tensor], gi: torch.Tensor, n: int, k: int,
                 out: torch.Tensor | None = None, slot: int = 0) -> torch.Tensor:
    """y[j] = x[j or 0] @ W_{gi[j]}^T for the matrices W_0, W_1, .. ([n, k] each) stacked in p (`concat`).

    x: [1, k] (same input for every j) or [G, k]; gi: int tensor [G] on the GPU (read by the kernel, so the
    caller never synchronises). Bit-identical to matmul(x[j], W_{gi[j]}) for each j. slot > 0: p holds the parts
    of matrix 0 of expert slots `slot` bytes apart (hostexperts.py; may be host memory read over PCIe)."""
    g = gi.numel()
    y = out if out is not None else torch.empty(g, n, dtype=torch.bfloat16, device=x.device)
    cb, ck, warps = tuning.get("zn4.m1", x.device)
    bn, bk = _bn(n, cb), _bk(k, ck)
    xs = 0 if x.shape[0] == 1 else k
    with _on(x.device):
        _zn4_kernel[(n // bn, g)](*_args(p), x, y, y, n, k, 1, B0, gi, xs, slot, MP=1, BN=bn, BK=bk, EB=16, MODE=1,
                                  TILED=bool(p.get("_tiled")), PREFETCH=PREFETCH, GROUPED=True,
                                  SLOTTED=slot > 0, num_warps=warps)
    return y


def decode(p: dict[str, torch.Tensor], n: int, k: int, out: torch.Tensor) -> torch.Tensor:
    out = out.view(-1)[: n * k].view(n, k)
    cb, ck, warps = tuning.get("zn4.dec", out.device)
    bn = _bn(n, cb)
    with _on(out.device):   # Triton launches on the *current* device
        _zn4_kernel[(n // bn,)](*_args(p), out, out, out, n, k, 1, B0, out, 0, 0, MP=1, BN=bn, BK=_bk(k, ck), EB=16, MODE=0,
                                TILED=bool(p.get("_tiled")), PREFETCH=PREFETCH, num_warps=warps)
    return out


def concat(ps: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Stack several ZN4 weights with the same K along N (rows are independent, so this is exact)."""
    rowptr, off = [ps[0]["rowptr"][:1]], 0
    for p in ps:
        rowptr.append(p["rowptr"][1:] + off)
        off += p["ecol"].numel()          # array length (skips the 1-element placeholder of escape-free parts)
    rowptr = torch.cat(rowptr)
    rowptr -= rowptr[0].clone()
    tiled = {bool(p.get("_tiled")) for p in ps}
    assert len(tiled) == 1, "concat of mixed layouts"
    cat = lambda key: torch.cat([p[key] for p in ps]).contiguous()   # tiles are row-tile major -> plain concat
    out = {"sm": cat("sm"), "nib": cat("nib"), "rbase": cat("rbase"), "rowptr": rowptr.contiguous(),
           "ecol": cat("ecol"), "eexp": cat("eexp")}
    if tiled.pop():
        out["_tiled"] = True
    return out


TILE_ROWS = 16
LAYOUT_TILED = "t16"


def tile(p: dict[str, torch.Tensor], n: int, k: int) -> dict[str, torch.Tensor]:
    """Row-major parts -> 16x256-tiled sm / nib (each tile contiguous; much better DRAM streaming,
    especially on RDNA3). Other parts unchanged. Lossless permutation; works on CPU or GPU."""
    if p.get("_tiled") or FORCE_ROWMAJOR:
        return p
    q = dict(p)
    q["sm"] = p["sm"].view(n // 16, 16, k // 256, 256).permute(0, 2, 1, 3).contiguous().view(n, k)
    q["nib"] = p["nib"].view(n // 16, 16, k // 256, 128).permute(0, 2, 1, 3).contiguous().view(n, k // 2)
    q["_tiled"] = True
    return q


# cheap launches in the decode loop (launch.py, LZLLM_FAST_LAUNCH)
from .launch import fast as _fast  # noqa: E402
_zn4_kernel = _fast(_zn4_kernel)
_zn4_mm_kernel = _fast(_zn4_mm_kernel)
_zn4_rows_kernel = _fast(_zn4_rows_kernel)

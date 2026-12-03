"""zn4 / eh grouped_gemv vs matmul per matrix: must be bit-identical.

Covers: ZN4 tiled and row-major, EH with per-row bases and with tensor-wide symbols (rbase all zero)
stacked together, shared and per-slot input, matrices with many / no ZN4 escapes, repeated indices.

usage: test_grouped_gemv.py [gpu]"""
import sys

import torch

from lzllm.kernels import eh, zn4

dev = f"cuda:{sys.argv[1] if len(sys.argv) > 1 else 0}"
torch.manual_seed(0)
fails = 0


def weights(n, k, E):
    ws = []
    for e in range(E):
        w = (torch.randn(n, k) * (0.02 if e % 3 else 3.0)).to(torch.bfloat16)   # e % 3 == 0: wide range
        if e == 1:
            w = (torch.rand(n, k) * 0.5 + 0.5).to(torch.bfloat16)               # narrow: no ZN4 escapes
        ws.append(w.to(dev))
    return ws


def check(tag, mod, ps, st, ws, n, k, E):
    global fails
    gi = torch.tensor([7, 0, 3, 11, 1, 3, 9, 4][: min(8, E)], device=dev) % E
    for shared in (True, False):
        x = torch.randn(1 if shared else gi.numel(), k, device=dev).to(torch.bfloat16)
        xr = lambda j: x[0:1] if shared else x[j: j + 1]
        y = mod.grouped_gemv(x, st, gi, n, k)
        ref = torch.cat([mod.matmul(xr(j), ps[e], n, k) for j, e in enumerate(gi.tolist())])
        dense = torch.cat([xr(j).float() @ ws[e].float().T for j, e in enumerate(gi.tolist())])
        ok = torch.equal(y, ref)
        rel = ((y.float() - dense).abs().max() / dense.abs().max()).item()
        fails += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {tag} n={n} k={k} E={E} shared_x={shared}: bit-identical to per-matrix "
              f"matmul: {ok}  (vs fp32 dense: max rel {rel:.1e})")


for (n, k, E) in ((1024, 2048, 12), (2048, 512, 12), (64, 256, 5)):
    ws = weights(n, k, E)
    for tiled in (False, True):
        ps = [zn4.encode(w) for w in ws]
        if tiled:
            ps = [zn4.tile(p, n, k) for p in ps]
        check(f"zn4 tiled={tiled}", zn4, ps, zn4.concat(ps), ws, n, k, E)
    # odd: tensor-wide symbols (rbase all zero); even: per-row bases (any base decodes exactly, it only
    # relabels the symbols, so pick the row's most common exponent)
    rowbase = lambda w: ((w.view(torch.int16).to(torch.int32) >> 7) & 0xFF).mode(1).values.to(torch.int32)
    ps = [eh.encode(w, torch.zeros(n, dtype=torch.int32, device=dev) if e % 2 else rowbase(w))
          for e, w in enumerate(ws)]
    for p in ps:
        p["_rowbase"] = bool(p["rbase"].any())
    print(f"     eh: {sum(p['_rowbase'] for p in ps)}/{E} matrices with per-row bases")
    check("eh ", eh, ps, eh.concat(ps), ws, n, k, E)
print("-> all passed" if not fails else f"-> {fails} FAILED")
raise SystemExit(1 if fails else 0)

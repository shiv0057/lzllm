"""ZN4 16x256-tiled layout: decode / fused matmul identical to row-major, also after concat.

Self-contained: encodes random BF16 matrices (weight-like values plus outliers, so the escape path is used)
instead of reading a compressed model. Runs on every GPU."""
import sys

import torch

from lzllm.kernels import zn4

torch.manual_seed(0)
fails = []


def weight(n: int, k: int, d: str) -> torch.Tensor:
    w = torch.randn(n, k, device=d) * 0.02
    idx = torch.randint(0, n * k, (n * k // 500,), device=d)
    w.view(-1)[idx] = torch.randn(idx.numel(), device=d) * 4          # outliers -> escapes
    return w.to(torch.bfloat16)


def dec(p, n, k, d):
    return zn4.decode(p, n, k, torch.empty(n * k, dtype=torch.bfloat16, device=d)).clone().view(n, k)


for gi in range(torch.cuda.device_count()):
    d = f"cuda:{gi}"
    for n, k in ((1024, 2048), (2048, 768), (512, 4096)):
        w = weight(n, k, d)
        p = zn4.encode(w)
        t = zn4.tile(p, n, k)
        a, b = dec(p, n, k, d), dec(t, n, k, d)
        res = []
        for m in (1, 2, 8, 16):
            x = torch.randn(m, k, dtype=torch.bfloat16, device=d)
            res.append(torch.equal(zn4.matmul(x, p, n, k), zn4.matmul(x, t, n, k)))
        ok = torch.equal(a, w) and torch.equal(b, w) and all(res)
        print(f"{'ok  ' if ok else 'FAIL'} {d} [{n}, {k}] decode lossless (row-major, tiled), matmul M=1/2/8/16 identical {res}")
        if not ok:
            fails.append(f"{d} {n}x{k}")
    # merged (q, k, v shaped) + tiled
    shapes = [(1024, 2048), (256, 2048), (256, 2048)]
    ws = [weight(n, k, d) for n, k in shapes]
    rs = [zn4.encode(w) for w in ws]
    ps = [zn4.tile(p, *s) for p, s in zip(rs, shapes)]
    N = sum(s[0] for s in shapes)
    a, b = dec(zn4.concat(ps), N, 2048, d), dec(zn4.concat(rs), N, 2048, d)
    ok = torch.equal(a, b) and torch.equal(a, torch.cat(ws))
    print(f"{'ok  ' if ok else 'FAIL'} {d} concat(tiled) decode == concat(row-major) == source")
    if not ok:
        fails.append(f"{d} concat")

print("-> all passed" if not fails else f"-> {len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)

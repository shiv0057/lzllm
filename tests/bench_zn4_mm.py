"""Fused ZN4 prefill GEMM (zn4.matmul_large) vs decode-to-BF16 + GEMM, per M, over launch configs.

usage: bench_zn4_mm.py <device> <M,M,..> [model name, default Qwen3-8B-speed]

Uses layer 10's q / k / o / gate / down of a compressed model. Prints, per M, the time of decode + GEMM and
the best fused configs; the rows of kernels/tuning.MM_DEFAULTS were picked from this (2026-12-03). Also checks
that every config is as accurate as the BF16 GEMM (vs an fp32 reference).
"""
import sys
import time

import torch

from lzllm import gpu
from lzllm.kernels import zn4
from lzllm.qlinear import QLinear
from lzllm.store import list_compressed

gpu.init()
dev, Ms = sys.argv[1], [int(m) for m in sys.argv[2].split(",")]
name = sys.argv[3] if len(sys.argv) > 3 else "Qwen3-8B-speed"
cm = next(m for m in list_compressed() if m.name == name)
ws = []
for s in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj"):
    k = f"model.layers.10.{s}.weight"
    meta = cm.manifest["tensors"][k]
    ws.append(QLinear("zn4", tuple(meta["shape"]), cm.load_parts(k, dev)))
buf = torch.empty(max(q.n * q.k for q in ws), device=dev, dtype=torch.bfloat16)
dense = [zn4.decode(q.parts, q.n, q.k, buf).clone().view(q.n, q.k) for q in ws]


def t(fn, r=10):
    fn(); torch.cuda.synchronize(dev); best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(r): fn()
        torch.cuda.synchronize(dev); best = min(best, (time.perf_counter() - t0) / r * 1e3)
    return best


CFGS = [(16, 64, 64, 4, 2), (32, 64, 64, 4, 2), (64, 64, 64, 4, 2), (64, 64, 32, 4, 2), (64, 128, 64, 4, 2),
        (128, 64, 64, 4, 2), (128, 64, 32, 4, 2), (128, 128, 64, 8, 2), (128, 128, 32, 4, 2), (256, 64, 64, 8, 2)]
for M in Ms:
    xs = [torch.randn(M, q.k, device=dev, dtype=torch.bfloat16) for q in ws]
    td = t(lambda: [torch.nn.functional.linear(x, zn4.decode(q.parts, q.n, q.k, buf)) for x, q in zip(xs, ws)])
    tr = t(lambda: [torch.nn.functional.linear(x, w) for x, w in zip(xs, dense)])
    res = []
    for cfg in CFGS:
        if cfg[0] > 2 * M and cfg[0] > 16:
            continue
        for x, q, w in zip(xs, ws, dense):
            ref = x.float() @ w.float().T
            e = ((zn4.matmul_large(x, q.parts, q.n, q.k, cfg=cfg).float() - ref).abs().max() / ref.abs().max()).item()
            b = ((torch.nn.functional.linear(x, w).float() - ref).abs().max() / ref.abs().max()).item()
            assert e < 2 * b + 1e-3, (M, cfg, e, b)
        res.append((t(lambda: [zn4.matmul_large(x, q.parts, q.n, q.k, cfg=cfg) for x, q in zip(xs, ws)]), cfg))
    res.sort()
    print(f"{dev} M={M:5d}: uncompressed GEMM {tr:.2f} ms, decode+GEMM {td:.2f} ms | fused best {res[0][0]:.2f} ms "
          f"{res[0][1]} ({td / res[0][0]:.2f}x of decode+GEMM, {tr / res[0][0]:.2f}x of uncompressed)", flush=True)
    print("   ", [(round(a, 2), c) for a, c in res[:4]])

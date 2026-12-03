"""GEMV / decode + GEMM / fused GEMM times of the GGUF k-quant kernels on 70B Llama shapes, by M (ms):
the numbers behind kernels/kquant.ROUTES.   python tests/bench_kquant.py <gpu>
"""
import sys, torch, numpy as np, time
import torch.nn.functional as F
from lzllm.gguf import TYPES, parts_from_raw
from lzllm.kernels.kquant import FORMATS
dev = torch.device("cuda", int(sys.argv[1])); rng = np.random.default_rng(0)
def T(f, R=10):
    f(); torch.cuda.synchronize(dev); t=time.perf_counter()
    for _ in range(R): f()
    torch.cuda.synchronize(dev); return (time.perf_counter()-t)/R*1e3
for tn, n, k in [("q4_k", 28672, 8192), ("q5_k", 8192, 28672), ("q6_k", 8192, 28672), ("q4_k", 1024, 8192)]:
    _, bs, bb = next(v for v in TYPES.values() if v[0] == tn)
    raw = rng.integers(0, 256, size=(n, k // bs, bb), dtype=np.uint8)
    p = {a: (v.to(dev) if isinstance(v, torch.Tensor) else v) for a, v in parts_from_raw(tn, raw.reshape(-1), (n, k)).items()}
    f = FORMATS[tn]; buf = torch.empty(n*k, dtype=torch.bfloat16, device=dev)
    line = []
    for m in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
        g = T(lambda: f.matmul(x, p, n, k)) if m <= 8 else 99
        d = T(lambda: F.linear(x, f.decode(p, n, k, buf)), 3)
        fu = {c: T(lambda: f.matmul_large(x, p, n, k, c), 3) for c in [(16,16,4),(32,32,4),(64,64,8)] if c[0] <= max(16, 2*m)}
        c, t = min(fu.items(), key=lambda z: z[1])
        line.append(f"M{m}: gemv {g:.2f} dec {d:.2f} fused {t:.2f}{c[:2]}")
    print(tn, n, k, "\n   " + "\n   ".join(line))

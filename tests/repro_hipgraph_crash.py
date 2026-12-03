"""Minimal repro: replaying a HIP graph of N plain F.linear calls R times segfaults / corrupts the host heap
("double free or corruption") on ROCm 7.2 + torch 2.14.1 (R9700, gfx1201). No Triton involved.
  N=50  R=500 : OK          N=200 R=300 : crash          N=1200 R=20 : OK          N=1200 R=100 : crash
Re-capturing the graph every 50 replays (N=200) avoids it -> per-graph-exec accumulation.
usage: N=200 R=300 python tests/repro_hipgraph_crash.py
"""
import os
import torch
import torch.nn.functional as F

N, R = int(os.environ.get("N", "200")), int(os.environ.get("R", "300"))
d = torch.device("cuda:0")
w = torch.randn(4096, 4096, dtype=torch.bfloat16, device=d)
x = torch.randn(1, 4096, dtype=torch.bfloat16, device=d)


def body():
    y = x
    for _ in range(N):
        y = F.linear(y, w)
    return y


s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    body()
torch.cuda.current_stream().wait_stream(s)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    out = body()
for _ in range(R):
    g.replay()
torch.cuda.synchronize()
print(f"N={N} R={R} OK")

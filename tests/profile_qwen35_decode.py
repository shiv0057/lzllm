"""Qwen3.5-MoE: decode speed (lzllm.engine.bench) and where the time of one token goes.

usage: profile_qwen35_decode.py <compressed model name> [--gpus 0,1] [--ctx 4096] [--no-offload] [--steps 64]
                                [--out result.json]

1. bench(): the numbers `lzllm bench` prints (prefill of 512 tokens, 256 decode steps, no synchronisation).
2. breakdown: --steps more decode steps with every component wrapped in torch.cuda.synchronize (all GPUs) +
   a wall clock, exclusive times (a parent's time excludes its children). The synchronisation removes the
   overlap of CPU launch and GPU work, so the sum is larger than the unsynchronised step time; the shares
   are what to look at.
     gemv          compressed / raw linears (M=1 fused ZN4 / EH kernels): dense parts, shared + routed experts
                   (the routed ones as grouped GEMVs: one launch for gate_up, one for down, per layer)
     lm_head       the output layer (248k x 2048)
     deltanet      Gated DeltaNet without its linears (conv, l2norm, recurrent step, gated norm)
     attention     full attention without its linears (norms, RoPE, KV write, SDPA, gate)
     moe_route     router GEMV, softmax / top-k, sort, silu*mul, weighted sum, shared-expert gate
                   (host-offloaded layers: the .tolist() sync and the per-expert index_add loop)
     host_copy     copying the picked experts of host-offloaded layers to the GPU
     other         embedding, RMSNorms, residuals, GPU-to-GPU hops, final norm, python
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--gpus", default="0,1"); ap.add_argument("--ctx", type=int, default=4096)
ap.add_argument("--no-offload", action="store_true"); ap.add_argument("--steps", type=int, default=64)
ap.add_argument("--out")
a = ap.parse_args()

from lzllm import qlinear, qwen35
from lzllm.engine import Engine, bench
from lzllm.gpu import list_gpus
from lzllm.placement import make_plan
from lzllm.store import list_compressed

cm = next(m for m in list_compressed() if m.name == a.model)
order = [int(x) for x in a.gpus.split(",")]
gs = sorted([g for g in list_gpus() if g.index in order], key=lambda g: order.index(g.index))
plan = make_plan(cm, gs, a.ctx, not a.no_offload)
print("plan:", plan.message)
for row in plan.summary():
    print("  ", *row)
if not plan.fits:
    raise SystemExit(1)
eng = Engine(cm, plan)
ids = eng.tok.encode("The quick brown fox jumps over the lazy dog. " * 40)[:512]
r = bench(eng, ids, 256)
print(f"bench: prefill {r['prompt_tokens']} tok {r['prefill_tps']:.0f} tok/s | decode {r['decode_tps']:.2f} tok/s "
      f"({r['decode_ms']:.1f} ms/token)")

# ---------------------------------------------------------------- breakdown
NDEV = torch.cuda.device_count()
acc = defaultdict(float)
stack = []          # [name, start, child time]


def sync():
    for d in range(NDEV):
        torch.cuda.synchronize(d)


def timed(name, fn):
    def w(*args, **kw):
        sync()
        stack.append([name, time.perf_counter(), 0.0])
        try:
            return fn(*args, **kw)
        finally:
            sync()
            n, t0, child = stack.pop()
            dt = time.perf_counter() - t0
            acc[n] += dt - child
            if stack:
                stack[-1][2] += dt
    return w


_orig_call = qlinear.QLinear.__call__
qlinear.QLinear.__call__ = timed("gemv", _orig_call)
from lzllm.kernels import eh, zn4
zn4.grouped_gemv = timed("gemv", zn4.grouped_gemv)      # routed experts, one launch for the k picked ones
eh.grouped_gemv = timed("gemv", eh.grouped_gemv)
L = qwen35.Layer35
L.deltanet = timed("deltanet", L.deltanet)
L.attention = timed("attention", L.attention)
L.moe = timed("moe_route", L.moe)
_exp = L._expert
_exp_t = timed("host_copy", _exp)
L._expert = lambda self, e: _exp_t(self, e) if self.host_experts else _exp(self, e)
lm = eng.lm_head
eng.lm_head = timed("lm_head", lambda x: _orig_call(lm, x))     # counted once, not again as gemv

eng.prefill(ids, 0)
pos = len(ids)
sync()
acc.clear()         # the prefill above ran through the timers too
t0 = time.perf_counter()
for i in range(a.steps):
    stack.append(["other", time.perf_counter(), 0.0])
    eng.step(ids[i % len(ids)], pos + i)
    sync()
    n, ts, child = stack.pop()
    acc["other"] += time.perf_counter() - ts - child
total = time.perf_counter() - t0
eng.reset()
keys = ["gemv", "lm_head", "deltanet", "attention", "moe_route", "host_copy", "other"]
print(f"\nbreakdown over {a.steps} synchronised decode steps: {total / a.steps * 1e3:.1f} ms/token "
      f"(unsynchronised: {r['decode_ms']:.1f})")
print(f"  (sum of the parts {sum(acc.values()) / a.steps * 1e3:.1f} ms/token; keys {sorted(acc)})")
for k in keys:
    if acc[k]:
        print(f"  {k:10} {acc[k] / a.steps * 1e3:7.2f} ms  {acc[k] / total * 100:5.1f}%")
res = {"model": a.model, "gpus": order, "ctx": a.ctx, "plan": plan.message, "bench": r,
       "breakdown_ms": {k: acc[k] / a.steps * 1e3 for k in keys}, "synced_ms": total / a.steps * 1e3}
if a.out:
    Path(a.out).write_text(json.dumps(res, indent=1))

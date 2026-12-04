"""Offloaded layers on two GPUs (spec/SPEC_22_dual_pcie_offload.md).

  1. placement: a small dense model with the usable VRAM cut down so that some layers go to host memory.
     Offloaded layer i runs on (last GPU, the one before)[i % 2], one staging slot each, every GPU within its
     cap; with LZLLM_OFFLOAD_DUAL off the last GPU runs them all (two slots).
  2. engine: the staged run gives the same prefill logits and greedy tokens, bit for bit, as a run with every
     layer in VRAM on the GPU that computed it in the staged run (needs two GPUs).

usage: test_offload_dual.py [model]   (default: the first Llama-3.2-1B / Qwen2.5-0.5B compressed model)"""
import copy
import gc
import sys

import torch

from lzllm import placement
from lzllm.engine import Engine, GenParams
from lzllm.gpu import GPUInfo, list_gpus
from lzllm.placement import _sizes, make_plan
from lzllm.model import Config
from lzllm.store import list_compressed

fails = 0


def ok(tag, cond):
    global fails
    fails += not cond
    print(f"{'ok  ' if cond else 'FAIL'} {tag}")


models = list_compressed()
want = sys.argv[1:] or ["Llama-3.2-1B-Instruct", "Qwen2.5-0.5B-Instruct"]
cm = next(m for w in want for m in models if m.name.startswith(w))
cfg = Config.from_hf(cm.config)
print(f"model {cm.name}, {cfg.layers} layers")
real = list_gpus()
if len(real) < 2:
    print("needs two GPUs"); sys.exit(1)
ctx = 1024
layer, embed, head, scratch = _sizes(cm, cfg)
# shrink the usable VRAM until about a third of the layers go to host memory
cap = placement.WORKSPACE + scratch + head + embed + sum(layer) + cfg.layers * cfg.layer_kv_bytes(ctx)
while True:
    gpus = [GPUInfo(g.index, g.name, g.arch, g.total, cap, pci=g.pci) for g in real[:2]]
    plan = make_plan(cm, gpus, ctx)
    if plan.layers.count("host") >= cfg.layers // 3 or not plan.fits:
        break
    cap -= layer[0] // 4
host = [i for i, d in enumerate(plan.layers) if d == "host"]
print(plan.message, "| host layers", host)
ok("some layers offloaded, plan fits", plan.fits and len(host) > 0)
ok("two compute GPUs", plan.compute_host == "cuda:1" and plan.compute_host2 == "cuda:0")
ok("layer i runs on (last, other)[i % 2]", all(plan.host_dev(i) == ("cuda:1", "cuda:0")[i % 2] for i in host))
ok("every GPU within its cap", all(plan.used[d] <= plan.capacity[d] for d in plan.capacity))
placement.OFFLOAD_DUAL = False
single = make_plan(cm, gpus, ctx)
placement.OFFLOAD_DUAL = True
ok("LZLLM_OFFLOAD_DUAL=0: last GPU only", single.fits and single.compute_host == "cuda:1" and single.compute_host2 is None
   and all(single.host_dev(i) == "cuda:1" for i, d in enumerate(single.layers) if d == "host"))

# engine: staged vs all in VRAM with the same GPU per layer (the real GPUs have room for all of it),
# for the two-GPU plan and the LZLLM_OFFLOAD_DUAL=0 plan
def vram_twin(p):
    r = copy.deepcopy(p)
    r.layers = [p.host_dev(i) if d == "host" else d for i, d in enumerate(p.layers)]
    r.compute_host = r.compute_host2 = None
    return r


def run(p):
    eng = Engine(cm, p)
    slots = [len(s.slots) for s in eng.stagers]
    ids = eng.tok("Write a short poem about the sea and explain its meaning in detail.")["input_ids"]
    lg = eng.forward(ids, 0)
    eng.tokens = list(ids)
    out = list(eng.generate_ids(ids, GenParams(max_new_tokens=48, temperature=0)))
    del eng; gc.collect(); torch.cuda.empty_cache()
    return lg, out, slots


for tag, p, want_slots in (("two GPUs", plan, [1, 1]), ("OFFLOAD_DUAL=0", single, [2])):
    a, ta, _ = run(vram_twin(p))
    b, tb, slots = run(p)
    ok(f"{tag}: stagers' slots {slots}", slots == want_slots)
    ok(f"{tag}: prefill logits identical to VRAM (max|d| {(a - b).abs().max().item():.1e})", torch.equal(a, b))
    ok(f"{tag}: 48 greedy tokens identical ({sum(x == y for x, y in zip(ta, tb))}/{len(ta)})", ta == tb)
print("-> all passed" if not fails else f"-> {fails} FAILED")
sys.exit(1 if fails else 0)

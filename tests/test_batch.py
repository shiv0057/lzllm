"""KV slots and batched decode (spec/SPEC_48_batched_decode.md) on a real model.

usage: python tests/test_batch.py [model] [gpu]   (default: Qwen2.5-0.5B-Instruct-speed on GPU 0)

  * a slot other than 0 gives the same greedy tokens as slot 0 (same view layout)
  * forward_batch: each row's logits match the sequence's own single forward within rounding (argmax equal,
    small max difference), sequences at different positions in different slots
  * claim: the longest cached prefix wins; a longer prefix in another slot is copied in, and continuing from the
    copy gives the same tokens as the original slot
  * Seq: three greedy generations advanced together in batched steps give the single-run tokens up to a position
    where the single run's top two logits are nearly tied
"""
import sys

import torch

from lzllm.engine import Engine, GenParams, GenStats, Seq
from lzllm.gpu import list_gpus
from lzllm.placement import make_plan
from lzllm.store import list_compressed

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen2.5-0.5B-Instruct-speed"
GPU = int(sys.argv[2]) if len(sys.argv) > 2 else 0
fails = []


def check(ok, name, info=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({info})" if info else ""), flush=True)
    if not ok:
        fails.append(name)


m = next(x for x in list_compressed() if x.name == MODEL)
plan = make_plan(m, [g for g in list_gpus() if g.index == GPU], 4096, True, seqs=4)
eng = Engine(m, plan)
BATCHED = eng.batch_ok()
check(eng.nslots == 4, "4 slots", f"plan kv {plan.kv_bytes / 2**20:.0f} MiB, batched decode "
      f"{'available' if BATCHED else 'not available (no fused layer path): slots only'}")
tok = eng.tok
prompts = [eng.chat_ids([{"role": "user", "content": c}]) for c in
           ("富士山の高さは？", "Write a haiku about the sea.", "List three prime numbers and explain why.")]
G = GenParams(max_new_tokens=48, temperature=0)


def run(slot, ids, n=48):
    eng.use_slot(slot)
    eng.tokens = []
    return list(eng.generate_ids(ids, GenParams(max_new_tokens=n, temperature=0), speculative=False))


ref = [run(0, p) for p in prompts]
check(run(3, prompts[0]) == ref[0], "slot 3 gives the same tokens as slot 0")

# forward_batch vs single forwards: prefill each prompt into its own slot, then one batched step
slots = [2, 0, 3]
if not BATCHED:
    slots = []
for s, p in zip(slots, prompts):
    eng.use_slot(s)
    eng.tokens = []
    eng.prefill(p[:-1], 0)
    eng.tokens = p[:-1]
if BATCHED:
    L = eng.forward_batch([p[-1] for p in prompts], slots, [len(p) - 1 for p in prompts])
    diffs, same = [], True
    for b, (s, p) in enumerate(zip(slots, prompts)):
        eng.use_slot(s)
        one = eng.forward([p[-1]], len(p) - 1)
        diffs.append((L[b] - one).abs().max().item() / one.abs().max().item())
        same &= int(L[b].argmax()) == int(one.argmax())
    # M = 3 vs M = 1 GEMV rounding through every layer (MoE: a near-tied router choice adds more)
    check(L.shape[0] == 3 and same and max(diffs) < 5e-2, "forward_batch rows match single forwards",
          "max rel diff " + ", ".join(f"{d:.1e}" for d in diffs))

# claim: prefix cache and prefix copy
eng.reset()
eng.use_slot(1)
for _ in eng.generate_ids(prompts[1], GenParams(max_new_tokens=4, temperature=0), speculative=False):
    pass
s = eng.claim(prompts[1], busy=set())
check(s == 1, "claim picks the slot holding the prompt", f"slot {s}")
s = eng.claim(prompts[1], busy={1})
check(s != 1 and eng.slot_tokens(s) == prompts[1][:len(prompts[1]) - 1], "a busy slot's prefix is copied",
      f"slot {s} holds {len(eng.slot_tokens(s))} tokens")
eng.use_slot(s)
st = GenStats()
out = list(eng.generate_ids(prompts[1], G, st, speculative=False))
eng.use_slot(1)                     # the original continues the same way: cached prefix, last prompt token alone
orig = list(eng.generate_ids(prompts[1], G, speculative=False))
check(st.prompt_tokens == 1 and out == orig, "generation from the copied prefix = from the original slot",
      f"{st.prompt_tokens} prefilled, {len(out)} tokens")

if not BATCHED:
    print("-> all passed" if not fails else f"-> {len(fails)} FAILED: {fails}")
    sys.exit(1 if fails else 0)

# Seq in batched steps vs the single runs
eng.reset()
busy, seqs = set(), []
for p in prompts:
    sq = Seq(eng, p, G, speculative=False)
    s = eng.claim(sq.ids, busy)
    busy.add(s)
    for _ in sq.prefill(s):
        pass
    seqs.append(sq)
outs = [[] for _ in seqs]
while not all(q.done for q in seqs):
    for i, q in enumerate(seqs):
        if not q.done:
            outs[i] += list(q.emit())
    live = [q for q in seqs if not q.done]
    if live:
        rows = [q.batch_input() for q in live]
        L = eng.forward_batch(*map(list, zip(*rows)))
        for b, q in enumerate(live):
            q.batch_output(L[b])


def tied_at(ids, toks, k):
    """The single run's top-2 logit margin at its k-th generated token."""
    eng.use_slot(0)
    eng.tokens = []
    lg = eng.prefill(ids + toks[:k], 0)
    v = torch.topk(lg, 2).values
    return (v[0] - v[1]).item()


for i, (o, r) in enumerate(zip(outs, ref)):
    k = next((j for j in range(min(len(o), len(r))) if o[j] != r[j]), None)
    if k is None:
        check(o == r, f"batched sequence {i}: same tokens", f"{len(o)} tokens")
    else:
        gap = tied_at(prompts[i], r, k)
        check(gap < 0.5, f"batched sequence {i}: diverges only at a near tie", f"token {k}, top-2 margin {gap:.3f}")
print("-> all passed" if not fails else f"-> {len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)

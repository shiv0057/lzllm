"""Speculative decoding (spec/SPEC_46_speculative_decoding.md) and logprobs (spec/SPEC_47_logprobs.md).

usage: python tests/test_spec.py [model] [gpu]   (default: Qwen2.5-0.5B-Instruct-speed on GPU 0)

  * NGram: the most recent earlier occurrence, longest n first, never the context's own end
  * verify (sampling): the emitted tokens follow the target distribution (first token, and the second one after
    an accepted draft), against fixed logits
  * Policy: no drafts when a forward of several tokens costs too much, long drafts when they are accepted
  * engine, greedy: speculative and plain decoding give the same tokens up to a position where the plain run's
    top two logits are nearly tied (the verification forward rounds differently); drafts are accepted on a
    prompt the answer copies; max_new_tokens / stop ids end both the same way
  * logprobs: one entry per token, the chosen token's raw log-probability, close between the two runs
  * NaN / inf logits: sample() and verify() raise NonFiniteLogits instead of tripping multinomial's device assert
"""
import sys
from pathlib import Path

import torch

from lzllm import spec
from lzllm.engine import Engine, GenParams, GenStats
from lzllm.gpu import list_gpus
from lzllm.placement import make_plan
from lzllm.store import CompressedModel

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen2.5-0.5B-Instruct-speed"
GPU = int(sys.argv[2]) if len(sys.argv) > 2 else 0
fails = []


def check(ok, name, info=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({info})" if info else ""), flush=True)
    if not ok:
        fails.append(name)


# ---------------------------------------------------------------- n-gram drafter
ng = spec.NGram([1, 2, 3, 9, 1, 2, 3, 7, 5, 1, 2], n_max=3, n_min=2)
check(ng.propose(4) == ([3, 7, 5, 1], 2), "ngram: most recent occurrence of the longest n", str(ng.propose(4)))
ng.push(3)
check(ng.propose(2) == ([7, 5], 3), "ngram: 3-gram preferred", str(ng.propose(2)))
check(spec.NGram([4, 5, 6]).propose(3) == ([], 0), "ngram: no match, never its own end")
ng = spec.NGram([8, 8, 8, 8], n_max=2, n_min=2)
check(ng.propose(5) == ([8], 2), "ngram: continuation stops at the context end", str(ng.propose(5)))

# ---------------------------------------------------------------- acceptance rule
dev = torch.device("cuda", GPU)
torch.manual_seed(0)
V, N = 12, 40000
logits = torch.randn(3, V, device=dev) * 1.5
P = spec.probs(logits, 0.8, 0, 1.0)
draft = [int(P[0].argmax()), int(P[1].argsort()[-2])]           # the most likely and the second most likely
first = torch.zeros(V)
second = torch.zeros(V)
for _ in range(N):
    a, nxt = spec.verify(logits, draft, 0.8, 0, 1.0)
    first[draft[0] if a >= 1 else nxt] += 1
    if a >= 1:
        second[draft[1] if a >= 2 else nxt] += 1
e1 = (first / first.sum() - P[0].cpu()).abs().max().item()
e2 = (second / second.sum() - P[1].cpu()).abs().max().item()
tol = lambda n: 4.5 * (0.25 / n) ** 0.5                         # 4.5 sigma of a frequency at worst (p = 0.5)
check(e1 < tol(N), "verify: first token ~ P0", f"max |freq - p| {e1:.4f} over {N} rounds, tol {tol(N):.4f}")
n2 = int(second.sum())
check(n2 > 2000 and e2 < tol(n2), "verify: second token ~ P1 after an accepted draft",
      f"max |freq - p| {e2:.4f} over {n2} rounds, tol {tol(n2):.4f}")
Pk = spec.probs(logits, 0.7, 5, 0.8)
ref = torch.softmax(logits / 0.7, -1)
top = ref.topk(5, -1)
keep = (top.values.cumsum(-1) - top.values) < 0.8 * top.values.sum(-1, keepdim=True)
check(bool(((Pk > 0).sum(-1) == keep.sum(-1)).all()) and torch.allclose(Pk.sum(-1), torch.ones(3, device=dev)),
      "probs: top-k then top-p, normalised")

# ---------------------------------------------------------------- policy
pol = spec.Policy({1: 1.0, 2: 3.0, 4: 6.0, 8: 12.0})
check(pol.choose(2, 7) == 0, "policy: no drafts when verification costs too much")
pol = spec.Policy({1: 1.0, 2: 1.05, 4: 1.1, 8: 1.2})
for _ in range(20):
    pol.update(3, 7, 7)
check(pol.choose(3, 7) == 7, "policy: long drafts when they are accepted", f"alpha {pol.alpha(3):.2f}")

# NaN / inf logits: a clear per-request error, never torch.multinomial's device-side assert (on ROCm that aborts
# the whole daemon at the next sync: the Qwen4 prefill NaN of spec/SPEC_37 §5 took the engine down that way)
raised = []
for bad in (float("nan"), float("inf")):
    lb = torch.randn(1000, device=dev)
    lb[5] = bad
    for t, tk, tp in ((0, 0, 1.0), (0.7, 0, 1.0), (0.7, 40, 0.9)):
        try:
            Engine.sample(lb, GenParams(temperature=t, top_k=tk, top_p=tp))
            raised.append(False)
        except spec.NonFiniteLogits:
            raised.append(True)
    lv = torch.randn(3, 1000, device=dev)
    lv[2, 9] = bad
    for t in (0, 0.7):
        try:
            spec.verify(lv, [1, 2], t, 0, 1.0)
            raised.append(False)
        except spec.NonFiniteLogits:
            raised.append(True)
torch.cuda.synchronize(dev)
lf = torch.randn(1000, device=dev)
check(all(raised) and Engine.sample(lf, GenParams(temperature=0)) == int(lf.argmax())
      and 0 <= Engine.sample(lf, GenParams(temperature=0.7)) < 1000,
      "NaN / inf logits raise NonFiniteLogits (no device assert); finite ones sample as before", str(raised))

# ---------------------------------------------------------------- engine
cm = CompressedModel.open(Path.home() / ".lzllm/models" / MODEL)
eng = Engine(cm, make_plan(cm, [g for g in list_gpus() if g.index == GPU], 4096, False))
check(eng.spec_ok(GenParams()), "speculative decoding on for this engine")
eng.reset()
ids0 = eng.tok.encode("The quick brown fox jumps over the lazy dog. " * 3)
l1 = eng.forward(ids0, 0)
eng.reset()
l3 = eng.forward(ids0, 0, last=3)
check(l3.shape == (3, l1.numel()) and (l3[-1] - l1).abs().max().item() < 0.05 * l1.abs().max().item(),
      "forward(last=3): rows of the last 3 tokens", f"last row vs forward: {(l3[-1] - l1).abs().max().item():.3f}")

code = (Path(__file__).resolve().parents[1] / "lzllm/spec.py").read_text()[:2500]
msgs = [{"role": "user", "content": f"Repeat the following code exactly, adding nothing.\n\n```python\n{code}\n```"}]
ids = eng.tok.encode(eng.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False),
                     add_special_tokens=False)


def run(sp, temp=0.0, n=200, stop_ids=None, lp=None):
    eng.reset()
    torch.manual_seed(1)
    st, lps = GenStats(), []
    out = list(eng.generate_ids(ids, GenParams(max_new_tokens=n, temperature=temp), st, speculative=sp,
                                stop_ids=stop_ids, logprobs=lp, lps=lps))
    return out, st, lps


o0, s0, lp0 = run(False, lp=2)
o1, s1, lp1 = run(True, lp=2)
same = next((i for i, (a, b) in enumerate(zip(o0, o1)) if a != b), min(len(o0), len(o1)))
if same < min(len(o0), len(o1)):
    eng.reset()
    lg = eng.forward(ids + o0[:same], 0)
    top2 = lg.topk(2).values
    gap = (top2[0] - top2[1]).item()
    check(gap < 0.5, "greedy: speculative = plain up to a near-tie",
          f"same first {same}/{len(o0)} tokens, top-2 gap there {gap:.3f}")
else:
    check(len(o0) == len(o1), "greedy: speculative = plain", f"{len(o0)} tokens identical")
check(s1.spec_drafted > 0 and s1.spec_accepted > 0.5 * s1.spec_drafted, "drafts accepted on a copying answer",
      f"drafted {s1.spec_drafted}, accepted {s1.spec_accepted}, {s0.decode_tps:.0f} -> {s1.decode_tps:.0f} Tok/s")
check(len(lp0) == len(o0) and len(lp1) == len(o1) and all(len(t) == 2 for _, t in lp1),
      "logprobs: one entry per token, 2 alternatives")
k = min(same, 32)
d = max(abs(a[0] - b[0]) for a, b in zip(lp0[:k], lp1[:k])) if k else 0.0
check(all(a[0] <= 1e-6 for a in lp1) and d < 0.1, "logprobs: chosen token's log-probability, close in both runs",
      f"max diff over the first {k} tokens {d:.3f}")
check(all(t[0][0] == tok for (lp, t), tok in zip(lp1, o1)), "logprobs: greedy token is the top alternative")
o0, s0, _ = run(False, n=37)
o1, s1, _ = run(True, n=37)
check(len(o0) == len(o1) == 37 and s0.reason == s1.reason == "length", "max_new_tokens ends both runs",
      f"{len(o0)} / {len(o1)}")
o_full, _, _ = run(False, n=60)
stop_tok = o_full[40]
o0, s0, _ = run(False, n=60, stop_ids={stop_tok})
o1, s1, _ = run(True, n=60, stop_ids={stop_tok})
check(s0.reason == s1.reason == "stop" and stop_tok not in o0 and stop_tok not in o1, "a stop id ends both runs",
      f"{len(o0)} / {len(o1)} tokens")
o1, s1, _ = run(True, temp=0.8, n=120)
check(len(o1) == 120 or s1.reason in ("eos", "stop"), "sampling with drafts runs",
      f"drafted {s1.spec_drafted}, accepted {s1.spec_accepted}")
print("-> all passed" if not fails else f"-> {len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)

"""Compressed model vs transformers on the real checkpoint (models whose BF16 weights fit on one GPU).

usage: test_real_vs_hf.py <compressed model name> <hf source dir> [--gpu 0] [--tokens 32] [--json out.json]

Two chat prompts: a short question and a long one (~900 tokens: beyond Gemma 3's 512-token sliding window,
within one prefill chunk). For each: the hidden state after every decoder layer and the last-token logits of
the prefill against HF (sdpa attention, the output layer on the last token alone), then a greedy continuation
against HF generate. With LZLLM_FUSED_MAX_M=0 hidden states and logits should be bit-exact; with the default
fused kernels they differ in the last bits (summation order) and only the tokens are compared.
"""
import argparse
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM

from lzllm.engine import Engine, GenParams
from lzllm.gpu import list_gpus
from lzllm.model import Layer
from lzllm.placement import make_plan
from lzllm.qlinear import FUSED_MAX_M
from lzllm.store import list_compressed

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("src")
ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--tokens", type=int, default=32)
ap.add_argument("--json")
a = ap.parse_args()
dev = f"cuda:{a.gpu}"
cm = next(m for m in list_compressed() if m.name == a.model)
hf = AutoModelForCausalLM.from_pretrained(a.src, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
plan = make_plan(cm, [g for g in list_gpus() if g.index == a.gpu], 2048, True)
print(f"plan: {plan.message}  (LZLLM_FUSED_MAX_M={FUSED_MAX_M}, FUSED_OPS={os.environ.get('LZLLM_FUSED_OPS', '1')})")
eng = Engine(cm, plan)
text = ("The history of astronomy spans thousands of years, from the earliest observations of the night sky by "
        "ancient civilizations to the modern era of space telescopes and gravitational wave detectors. ")
prompts = {"short": "Explain in two sentences why the sky is blue.",
           "long": text * 24 + "\nSummarize the paragraph above in one sentence."}
fails, report = [], {"model": a.model, "src": a.src, "fused_max_m": FUSED_MAX_M, "arch": eng.cfg.arch, "cases": {}}


def bits_equal(x, y):
    return x.shape == y.shape and torch.equal(x.contiguous().view(torch.int16), y.contiguous().view(torch.int16))


for pname, prompt in prompts.items():
    ids = eng.chat_ids([{"role": "user", "content": prompt}])
    assert len(ids) <= eng.PREFILL_CHUNK, len(ids)
    with torch.inference_mode():
        out = hf(torch.tensor([ids], device=dev), output_hidden_states=True, logits_to_keep=1)
        ref_h = [h[0] for h in out.hidden_states[1:-1]]          # the last one is after the final norm
        ref_logits = out.logits[0, -1].float()
    rec = []
    orig = Layer.forward
    Layer.forward = lambda self, x, *args, **kw: rec.append(orig(self, x, *args, **kw)) or rec[-1]
    try:
        eng.reset()
        logits = eng.prefill(ids, 0)
    finally:
        Layer.forward = orig
    eq = [(r == h).float().mean().item() * 100 for r, h in zip(rec, ref_h)]
    exact = all(bits_equal(r, h) for r, h in zip(rec, ref_h))
    first_bad = next((i for i, e in enumerate(eq) if e < 100), None)
    rel = ((logits - ref_logits).abs().max() / ref_logits.abs().max()).item()
    lexact = torch.equal(logits, ref_logits)
    print(f"[{pname}] {len(ids)} prompt tokens")
    print(f"  hidden after {len(ref_h)} layers: " + ("all bit-exact" if exact else
          f"first difference in layer {first_bad} ({eq[first_bad]:.3f}% bit-equal), lowest {min(eq):.3f}%"))
    print(f"  prefill logits: {'bit-exact' if lexact else f'max rel {rel:.1e}'}, "
          f"argmax {int(logits.argmax())} / HF {int(ref_logits.argmax())}")
    del rec, ref_h, out
    eng.reset()
    t0 = time.perf_counter()
    gen = list(eng.generate_ids(ids, GenParams(max_new_tokens=a.tokens, temperature=0)))
    dt = time.perf_counter() - t0
    with torch.inference_mode():
        g = hf.generate(torch.tensor([ids], device=dev), max_new_tokens=a.tokens, do_sample=False, temperature=None,
                        top_p=None, top_k=None, repetition_penalty=1.0)[0, len(ids):].tolist()
    eos = eng.eos
    ref_gen = []
    for t in g:                  # HF yields the EOS token and pads after it; lzllm stops before it
        if t in eos:
            break
        ref_gen.append(t)
    same = next((i for i, (x, y) in enumerate(zip(gen, ref_gen)) if x != y), min(len(gen), len(ref_gen)))
    tok_ok = gen == ref_gen
    print(f"  greedy: {same}/{max(len(gen), len(ref_gen))} tokens identical to HF generate"
          + ("" if tok_ok else f" (diverge at {same})") + f", {len(gen)} tokens in {dt:.1f}s")
    print("  lzllm:", eng.tok.decode(gen, skip_special_tokens=True).replace("\n", " ")[:300])
    if not tok_ok:
        print("  HF   :", eng.tok.decode(ref_gen, skip_special_tokens=True).replace("\n", " ")[:300])
    report["cases"][pname] = dict(prompt_tokens=len(ids), hidden_bit_exact=exact, hidden_lowest_pct=min(eq),
                                  hidden_first_diff_layer=first_bad, logits_bit_exact=lexact, logits_max_rel=rel,
                                  argmax_equal=int(logits.argmax()) == int(ref_logits.argmax()),
                                  greedy_identical=same, greedy_len=max(len(gen), len(ref_gen)),
                                  text=eng.tok.decode(gen, skip_special_tokens=True))
    if FUSED_MAX_M == 0 and not (exact and lexact):
        fails.append(f"{pname}: not bit-exact")
    if FUSED_MAX_M == 0 and not tok_ok:
        fails.append(f"{pname}: greedy differs")
    if int(logits.argmax()) != int(ref_logits.argmax()):
        fails.append(f"{pname}: argmax")
report["fails"] = fails
if a.json:
    with open(a.json, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
print("-> all passed" if not fails else f"-> FAILED: {fails}")
raise SystemExit(1 if fails else 0)

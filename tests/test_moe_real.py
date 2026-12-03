"""Qwen3-MoE / Mixtral engine (compressed model) vs transformers on the real checkpoint, layer by layer.

usage: test_moe_real.py <compressed model name> <hf source dir> [--gpus 0,1] [--tokens 32] [--json out.json]

The BF16 model does not fit in VRAM, so (as tests/test_qwen35_real.py) the HF reference runs one decoder layer
at a time with its real weights, on the GPU lzllm used for that layer (sdpa attention, eager experts).
Prompts: a short chat question and a long one (~800 tokens, one prefill chunk).
  * hidden state after every layer and the last-token logits of the prefill (bit-exact with LZLLM_FUSED_MAX_M=0)
  * decode: lzllm's greedy continuation, and HF's greedy pick at every generated position by teacher forcing
    (HF on prompt + generated tokens in one pass). lzllm decodes with the fused grouped GEMV, so a near-tie
    can flip: the agreement and HF's logit gap at the first difference are reported.
Run it under a memory cap (systemd-run --user --scope -p MemoryMax=18G ...).
"""
import argparse
import json
import re
from pathlib import Path

import torch
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("src"); ap.add_argument("--gpus", default="0,1")
ap.add_argument("--tokens", type=int, default=32); ap.add_argument("--json")
a = ap.parse_args()

from lzllm.engine import Engine, GenParams
from lzllm.gpu import list_gpus, move
from lzllm.model import Layer
from lzllm.placement import make_plan
from lzllm.qlinear import FUSED_MAX_M
from lzllm.store import list_compressed

text = ("The history of astronomy spans thousands of years, from the earliest observations of the night sky by "
        "ancient civilizations to the modern era of space telescopes and gravitational wave detectors. ")
prompts = {"short": "Explain in two sentences why the sky is blue.",
           "long": text * 24 + "\nSummarize the paragraph above in one sentence."}

# ------------------------------------------------------------------ 1. lzllm
cm = next(m for m in list_compressed() if m.name == a.model)
order = [int(x) for x in a.gpus.split(",")]
gs = sorted([g for g in list_gpus() if g.index in order], key=lambda g: order.index(g.index))
plan = make_plan(cm, gs, 4096)
print("plan:", plan.message, f"(LZLLM_FUSED_MAX_M={FUSED_MAX_M})")
for row in plan.summary():
    print("  ", *row)
eng = Engine(cm, plan)
ours = {}
for pname, prompt in prompts.items():
    ids = eng.chat_ids([{"role": "user", "content": prompt}])
    rec = []
    orig = Layer.forward
    Layer.forward = lambda self, x, *args, **kw: rec.append(orig(self, x, *args, **kw).cpu()) or rec[-1].to(x.device)
    try:
        eng.reset()
        logits = eng.prefill(ids, 0).cpu()
    finally:
        Layer.forward = orig
    eng.reset()
    gen = list(eng.generate_ids(ids, GenParams(max_new_tokens=a.tokens, temperature=0)))
    ours[pname] = dict(ids=ids, hidden=rec, logits=logits, gen=gen, text=eng.tok.decode(gen, skip_special_tokens=True))
    print(f"[{pname}] {len(ids)} tokens; lzllm greedy:", ours[pname]["text"].replace("\n", " ")[:200])
ldev = [str(d) for d in eng.layer_dev]
head_dev = str(eng.head_dev)
arch = eng.cfg.arch
del eng
torch.cuda.empty_cache()

# ------------------------------------------------------------------ 2. HF, one layer at a time
import transformers as tf
src = Path(a.src)
cfgd = json.loads((src / "config.json").read_text())
mixtral = arch == "MixtralForCausalLM"
mod = tf.models.mixtral.modeling_mixtral if mixtral else tf.models.qwen3_moe.modeling_qwen3_moe
P = "Mixtral" if mixtral else "Qwen3Moe"
hcfg = getattr(tf, f"{P}Config")(**cfgd)
hcfg._attn_implementation = "sdpa"
hcfg._experts_implementation = "eager"
wmap = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
handles = {}


def tensor(name):
    f = handles.get(wmap[name]) or handles.setdefault(wmap[name], safe_open(str(src / wmap[name]), framework="pt"))
    return f.get_tensor(name)


def layer_state(i):
    """checkpoint tensors of layer i -> the transformers 5 module's state dict (experts stacked, gate|up)."""
    pre = f"model.layers.{i}."
    sd, ex = {}, {}
    rx = re.compile(r"(?:mlp|block_sparse_moe)\.experts\.(\d+)\.(\w+)\.weight$")
    for k in wmap:
        if not k.startswith(pre):
            continue
        m = rx.search(k)
        if m:
            ex.setdefault(int(m.group(1)), {})[m.group(2)] = tensor(k)
        else:
            sd[k[len(pre):].replace("block_sparse_moe.", "mlp.")] = tensor(k)
    g, u, d = ("w1", "w3", "w2") if mixtral else ("gate_proj", "up_proj", "down_proj")
    E = len(ex)
    sd["mlp.experts.gate_up_proj"] = torch.stack([torch.cat([ex[e][g], ex[e][u]]) for e in range(E)])
    sd["mlp.experts.down_proj"] = torch.stack([ex[e][d] for e in range(E)])
    return sd


report = {"model": a.model, "arch": arch, "fused_max_m": FUSED_MAX_M, "plan": plan.message, "cases": {}}
fails = []
with torch.inference_mode():
    emb = tensor("model.embed_tokens.weight")
    xs = {}
    for pname, o in ours.items():
        seq = o["ids"] + o["gen"]
        xs[pname] = [torch.nn.functional.embedding(torch.tensor([o["ids"]]), emb),     # prompt alone (= prefill)
                     torch.nn.functional.embedding(torch.tensor([seq]), emb)]          # prompt + generated
        o["ref_h"] = []
    del emb
    ropes = {}
    for i in range(hcfg.num_hidden_layers):
        d = ldev[i]
        with torch.device("meta"):
            layer = getattr(mod, f"{P}DecoderLayer")(hcfg, i)
        layer = layer.to_empty(device=d).to(torch.bfloat16)
        layer.load_state_dict(layer_state(i), strict=True)
        layer.eval()
        if d not in ropes:
            ropes[d] = getattr(mod, f"{P}RotaryEmbedding")(hcfg).to(d)
        for pname, pair in xs.items():
            for j in range(2):
                x = move(pair[j], d)
                pos = torch.arange(x.shape[1], device=d)[None]
                pe = ropes[d](x, pos)
                pair[j] = layer(x, position_embeddings=pe, attention_mask=None, position_ids=pos)
            ours[pname]["ref_h"].append(pair[0][0].cpu())
        del layer
        handles.clear()
        print(f"\rHF layer {i + 1}/{hcfg.num_hidden_layers}", end="", flush=True)
    print()
    norm = getattr(mod, f"{P}RMSNorm")(hcfg.hidden_size, eps=hcfg.rms_norm_eps).to(head_dev)
    norm.weight.data = tensor("model.norm.weight").to(head_dev)
    lm = tensor("lm_head.weight").to(head_dev)
    for pname, o in ours.items():
        xp, xf = move(xs[pname][0], head_dev), move(xs[pname][1], head_dev)
        o["ref_prefill"] = torch.nn.functional.linear(norm(xp[0, -1:]), lm).float().cpu()[0]
        o["ref_tf"] = torch.nn.functional.linear(norm(xf[0]), lm).float().cpu()

# ------------------------------------------------------------------ 3. compare
for pname, o in ours.items():
    eq = [(h == r).float().mean().item() * 100 for h, r in zip(o["hidden"], o["ref_h"])]
    exact = all(e == 100 for e in eq)
    first_bad = next((i for i, e in enumerate(eq) if e < 100), None)
    pl, lg = o["ref_prefill"], o["logits"]
    lexact = torch.equal(lg, pl)
    rel = ((lg - pl).abs().max() / pl.abs().max()).item()
    n = len(o["ids"])
    picks = o["ref_tf"][n - 1: n - 1 + len(o["gen"])].argmax(-1).tolist()
    agree = sum(p == t for p, t in zip(picks, o["gen"]))
    first = next((j for j, (p, t) in enumerate(zip(picks, o["gen"])) if p != t), None)
    print(f"[{pname}] {n} prompt tokens")
    print(f"  hidden after {len(eq)} layers: " + ("all bit-exact" if exact else
          f"first difference in layer {first_bad} ({eq[first_bad]:.3f}% bit-equal), lowest {min(eq):.3f}%"))
    print(f"  prefill logits: {'bit-exact' if lexact else f'max rel {rel:.1e}'}, argmax {int(lg.argmax())} / HF {int(pl.argmax())}")
    gap = None
    if first is not None:
        row = o["ref_tf"][n - 1 + first]
        gap = float(row[picks[first]] - row[o["gen"][first]])
    print(f"  decode: HF's greedy pick equals lzllm's token at {agree}/{len(o['gen'])} positions"
          + (f" (first difference at {first}, HF logit gap {gap:.3f})" if first is not None else ""))
    report["cases"][pname] = dict(prompt_tokens=n, hidden_bit_exact=exact, hidden_lowest_pct=min(eq),
                                  hidden_first_diff_layer=first_bad, logits_bit_exact=lexact, logits_max_rel=rel,
                                  argmax_equal=int(lg.argmax()) == int(pl.argmax()), decode_agree=agree,
                                  decode_len=len(o["gen"]), first_diff=first, first_diff_gap=gap, text=o["text"])
    if FUSED_MAX_M == 0 and not (exact and lexact):
        fails.append(f"{pname}: not bit-exact")
    if int(lg.argmax()) != int(pl.argmax()):
        fails.append(f"{pname}: argmax")
    if agree < 0.9 * len(o["gen"]):
        fails.append(f"{pname}: decode agreement")
report["fails"] = fails
if a.json:
    Path(a.json).write_text(json.dumps(report, ensure_ascii=False, indent=1))
print("-> all passed" if not fails else f"-> FAILED: {fails}")
raise SystemExit(1 if fails else 0)

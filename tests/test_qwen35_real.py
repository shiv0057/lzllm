"""Qwen3.5-MoE engine (compressed model) vs transformers on the real checkpoint, layer by layer.

usage: test_qwen35_real.py <compressed model name> <hf source dir> [--gpus 0,1] [--tokens 32]

The full BF16 model does not fit in memory, so the HF reference runs one decoder layer at a time:
each Qwen3_5MoeDecoderLayer is built, loaded with its real weights from the checkpoint, run on the
whole sequence and freed (sdpa attention, eager experts = the reference MoE loop).

  1. lzllm: hidden states after every layer for the prompt (prefill), last-token logits, and a greedy
     continuation of N tokens (decode: one token at a time through the recurrent / KV state)
  2. HF   : the same prompt + the N generated tokens in one forward pass (teacher forcing)
  3. compare: per-layer hidden states and prefill logits, and HF's greedy choice at every generated position
     against the token lzllm decoded (decode uses the fused M=1 kernels: last-bit differences can flip
     a near-tie, so the agreement and the logit margin at the first mismatch are reported)

Bit-exact hidden states need LZLLM_FUSED_MAX_M=0. In prefill, each routed expert only sees the few
tokens sent to it (27 tokens x top-8 of 256 experts: mostly 1-3), so with the default FUSED_MAX_M=8 the
experts run the fused ZN4 / EH kernels (and the dense ZN4 linears the fused prefill GEMM,
kernels/tuning.MM_DEFAULTS), whose summation order differs from HF's BF16 GEMM: layer 0
is then 99.99% bit-equal and the gap grows layer by layer (the tokens still agree). With
FUSED_MAX_M=0 every layer was bit-exact on one GPU (layers 0-7, speed and capacity, 2026-12-01).
HF runs each layer on the GPU lzllm used for it: GEMMs on gfx1201 and gfx1100 differ in the last bit.
Run it under a memory cap (systemd-run --user --scope -p MemoryMax=18G ...).
"""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("src"); ap.add_argument("--gpus", default="0,1")
ap.add_argument("--tokens", type=int, default=32)
ap.add_argument("--prompt", default="富士山について、高さと最後の噴火を含めて3文で説明してください。")
a = ap.parse_args()

from lzllm.engine import Engine, GenParams
from lzllm.gpu import move     # GPU-to-GPU copies via host (ROCm exit crash, tests/repro_rocm_d2d_exit_crash.py)
from lzllm.gpu import list_gpus
from lzllm.placement import make_plan
from lzllm.store import list_compressed

# ------------------------------------------------------------------ 1. lzllm
cm = next(m for m in list_compressed() if m.name == a.model)
order = [int(x) for x in a.gpus.split(",")]
gs = sorted([g for g in list_gpus() if g.index in order], key=lambda g: order.index(g.index))
plan = make_plan(cm, gs, 4096)
print("plan:", plan.message)
for row in plan.summary():
    print("  ", *row)
eng = Engine(cm, plan)
ids = eng.chat_ids([{"role": "user", "content": a.prompt}])
print(f"prompt: {len(ids)} tokens")
ours_h = [h.cpu() for h in eng.hidden_after(ids, eng.cfg.layers)]
ours_logits = eng.prefill(ids, 0).cpu()
eng.reset()
gen = list(eng.generate_ids(ids, GenParams(max_new_tokens=a.tokens, temperature=0)))
text = eng.tok.decode(gen, skip_special_tokens=True)
print("lzllm greedy:", text.replace("\n", " "))
eos = eng.eos
ldev = [str(d) for d in eng.layer_dev]      # HF computes every layer on the GPU lzllm used for it
head_dev = str(eng.head_dev)
del eng
torch.cuda.empty_cache()

# ------------------------------------------------------------------ 2. HF, one layer at a time
# same trsm, minus the spurious ROCm mixed-arch error lzllm's use of the other GPU leaves behind
# (lzllm.qwen35._solve_unit_lower; HF calls solve_triangular with exactly these arguments)
from lzllm.qwen35 import _solve_unit_lower
_trsm = torch.linalg.solve_triangular
torch.linalg.solve_triangular = lambda a, b, upper, unitriangular=False, **k: (
    _solve_unit_lower(a, b) if (not upper and unitriangular and not k) else _trsm(a, b, upper=upper, unitriangular=unitriangular, **k))
from transformers import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (Qwen3_5MoeDecoderLayer, Qwen3_5MoeRMSNorm,
                                                                    Qwen3_5MoeTextRotaryEmbedding)
src = Path(a.src)
cfgd = json.loads((src / "config.json").read_text())
tcfg = Qwen3_5MoeTextConfig(**cfgd["text_config"])
tcfg._attn_implementation = "sdpa"
tcfg._experts_implementation = "eager"
wmap = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
handles = {}


def tensor(name):
    f = handles.get(wmap[name]) or handles.setdefault(wmap[name], safe_open(str(src / wmap[name]), framework="pt"))
    return f.get_tensor(name)


dev = f"cuda:{order[0]}"
seq = ids + gen
P = "model.language_model."
with torch.inference_mode():
    emb = tensor(P + "embed_tokens.weight").to(dev)
    x = torch.nn.functional.embedding(torch.tensor([seq], device=dev), emb)        # prompt + generated
    xp = torch.nn.functional.embedding(torch.tensor([ids], device=dev), emb)       # prompt alone (as lzllm's prefill)
    del emb
    ref_h = [xp[0].cpu()]
    pos = torch.arange(len(seq), device=dev)[None]
    pos_p = pos[:, :len(ids)]
    pes = {}

    def rope_on(d):     # cos/sin computed on that GPU, as lzllm does (Rope35 per device)
        if d not in pes:
            r = Qwen3_5MoeTextRotaryEmbedding(tcfg).to(d)
            pq, pp = move(pos, d), move(pos_p, d)
            pes[d] = (pq, pp, r(move(x, d), pq[None].expand(3, 1, -1)), r(move(xp, d), pp[None].expand(3, 1, -1)))
        return pes[d]
    for i in range(tcfg.num_hidden_layers):
        with torch.device("meta"):
            layer = Qwen3_5MoeDecoderLayer(tcfg, i)
        pre = f"{P}layers.{i}."
        sd = {k[len(pre):]: tensor(k) for k in wmap if k.startswith(pre)}
        d = ldev[i]
        x, xp = move(x, d), move(xp, d)
        pos_d, pos_pd, pe, pe_p = rope_on(d)
        layer = layer.to_empty(device=d).to(torch.bfloat16)
        layer.load_state_dict(sd, strict=True)
        layer.eval()
        x = layer(x, position_embeddings=pe, attention_mask=None, position_ids=pos_d)
        xp = layer(xp, position_embeddings=pe_p, attention_mask=None, position_ids=pos_pd)
        ref_h.append(xp[0].cpu())
        del layer, sd
        handles.clear()     # open handles keep host memory resident (see lzllm.qwen35._Files)
        print(f"\rHF layer {i + 1}/{tcfg.num_hidden_layers}", end="", flush=True)
    print()
    x, xp = move(x, head_dev), move(xp, head_dev)
    norm = Qwen3_5MoeRMSNorm(tcfg.hidden_size, eps=tcfg.rms_norm_eps).to(head_dev)
    norm.weight.data = tensor(P + "norm.weight").to(head_dev)
    lm = tensor("lm_head.weight").to(head_dev)
    ref_logits = torch.nn.functional.linear(norm(x[0]), lm).float().cpu()       # [len(seq), vocab]
    ref_prefill = torch.nn.functional.linear(norm(xp[0, -1:]), lm).float().cpu()[0]   # last prompt token alone

# ------------------------------------------------------------------ 3. compare
fails = []
worst = 100.0
for i in range(1, len(ref_h)):
    eq = (ours_h[i] == ref_h[i]).float().mean().item() * 100
    worst = min(worst, eq)
    if eq < 100:
        rel = ((ours_h[i].float() - ref_h[i].float()).abs().max() / ref_h[i].float().abs().max()).item()
        print(f"  layer {i - 1:2d} ({tcfg.layer_types[i - 1]}): {eq:.3f}% bit-equal, max rel {rel:.1e}")
print(f"hidden states, {len(ref_h) - 1} layers x {len(ids)} prompt tokens: "
      + ("all bit-exact" if worst == 100 else f"lowest {worst:.3f}% bit-equal"))
if worst < 100:
    fails.append("hidden states")
pl = ref_prefill
rel = ((ours_logits - pl).abs().max() / pl.abs().max()).item()
print(f"prefill last-token logits: max rel diff {rel:.1e}, argmax ours {int(ours_logits.argmax())} HF {int(pl.argmax())}"
      + (" (bit-exact)" if torch.equal(ours_logits, pl) else ""))
if int(ours_logits.argmax()) != int(pl.argmax()):
    fails.append("prefill argmax")
# teacher forcing: HF's greedy pick after prompt + gen[:j] vs lzllm's gen[j]
picks = ref_logits[len(ids) - 1: len(ids) - 1 + len(gen)].argmax(-1).tolist()
agree = sum(p == t for p, t in zip(picks, gen))
first = next((j for j, (p, t) in enumerate(zip(picks, gen)) if p != t), None)
print(f"decode: HF's greedy choice equals lzllm's token at {agree}/{len(gen)} positions")
if first is not None:
    lg = ref_logits[len(ids) - 1 + first]
    top2 = lg.topk(2)
    print(f"  first difference at {first}: HF {picks[first]} vs lzllm {gen[first]}, "
          f"HF logit gap there {float(lg[picks[first]] - lg[gen[first]]):.3f} (top-2 gap {float(top2.values[0] - top2.values[1]):.3f})")
    if agree < len(gen) * 0.9:
        fails.append("decode agreement")
print("-> all passed" if not fails else f"-> FAILED: {fails}")
raise SystemExit(1 if fails else 0)

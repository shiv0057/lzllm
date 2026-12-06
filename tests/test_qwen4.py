"""Qwen4-MoE engine (lzllm/qwen4.py, spec/SPEC_30_qwen4_moe.md) vs transformers on a tiny random model.

usage: PYTHONPATH=<transformers main> python tests/test_qwen4.py [gpu]

Qwen4-MoE is in transformers main (>= 5.26.0.dev0), not in the pinned version: install it apart, e.g.
  uv pip install --python .venv/bin/python --no-deps --target /tmp/tfmain "transformers @ git+https://github.com/huggingface/transformers"

Builds a random Qwen4MoeForCausalLM (3 Gated DeltaNet layers + 1 indexed attention layer, PLE on layer 2,
hyper-connections, 16 experts top-4 + shared expert) with an indexer budget of 32 tokens, so the 150-token
prompt exercises the top-k group selection. Saves it in the checkpoint layout of Qwen4MoeForConditionalGeneration
(model.language_model.*, stacked experts, n-gram table in row shards, mtp / visual), compresses it and checks:
  * lossless compression, n-gram table kept raw
  * hc streams after each layer bit-exact against HF, prefill logits, greedy decode against HF generate
  * prompt extension (state continued) equals a fresh run; experts in host memory give the same tokens
"""
import json
import os

os.environ.setdefault("LZLLM_ZN4_MM", "0")
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

try:
    from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
except ImportError:
    raise SystemExit(__doc__)

from lzllm.compress import compress
from lzllm.engine import Engine, GenParams
from lzllm.gpu import list_gpus
from lzllm.placement import make_plan
from lzllm.qlinear import QLinear
from lzllm.store import CompressedModel, hf_dir

gi = int(sys.argv[1]) if len(sys.argv) > 1 else 0
dev = f"cuda:{gi}"
torch.manual_seed(0)
fails = []


def check(ok, what, info=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}" + (f"  ({info})" if info else ""))
    if not ok:
        fails.append(what)


PARTS = 4
tc = dict(vocab_size=1024, hidden_size=256, num_hidden_layers=4,
          layer_types=["linear_attention"] * 3 + ["full_attention"],
          num_attention_heads=4, num_key_value_heads=2, head_dim=128,
          linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=64,
          linear_conv_kernel_dim=4, num_experts=16, num_experts_per_tok=4, moe_intermediate_size=128,
          shared_expert_intermediate_size=128, rms_norm_eps=1e-6, max_position_embeddings=4096,
          rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                           "mrope_section": [6, 5, 5], "mrope_interleaved": True},
          tie_word_embeddings=False, attention_bias=False, hidden_act="silu", output_gate_type="sigmoid",
          hc_count=4, hc_lowrank=64, ple_layer_ids=[2], ple_embed_dim=256, ple_conv_kernel_size=4,
          ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=1000, make_ngram_vocab_size_divisible_by=64,
          split_ngram_parts=PARTS, seed=1234, indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=64,
          indexer_budget=32, indexer_compress_ratio=4, eos_token_id=7, bos_token_id=7, pad_token_id=None)
cfg = Qwen4MoeTextConfig(**tc)
cfg._attn_implementation = "sdpa"
cfg._experts_implementation = "eager"
hf = Qwen4MoeForCausalLM(cfg)
inv = hf.model.rotary_emb.inv_freq.clone()
hf = hf.to(torch.bfloat16)
hf.model.rotary_emb.inv_freq = inv
with torch.no_grad():
    for n, p in hf.named_parameters():
        if p.dtype != torch.bfloat16:
            continue
        if n.endswith("norm.weight") or "layernorm" in n or "norm_" in n:
            p.normal_(0, 0.1) if "linear_attn.norm" not in n else p.normal_(1, 0.1)
        elif p.dim() >= 2:
            p.normal_(0, 0.05)
hf = hf.to(dev).eval()

tmp = Path(tempfile.mkdtemp(prefix="lzq4"))
src = tmp / "src"
src.mkdir()
sd = {}
for k, v in hf.state_dict().items():
    v = v.detach().cpu().contiguous()
    k = "model.language_model." + k[len("model."):] if k.startswith("model.") else k
    if k.endswith("ngram_embedding.weight"):           # the checkpoint stores the table in row shards
        for j, part in enumerate(v.chunk(PARTS, 0)):
            sd[k.replace("ngram_embedding.weight", f"ngram_embedding.shard_{j}.weight")] = part.contiguous()
        continue
    sd[k] = v
sd["mtp.fc_hidden.weight"] = torch.zeros(256, 512, dtype=torch.bfloat16)
sd["model.visual.patch_embed.proj.weight"] = torch.zeros(16, 16, dtype=torch.bfloat16)
save_file(sd, str(src / "model.safetensors"))
(src / "config.json").write_text(json.dumps({"architectures": ["Qwen4MoeForConditionalGeneration"],
                                             "model_type": "qwen4_moe", "text_config": tc,
                                             "tie_word_embeddings": False}))
tok_src = next(p for p in sorted(hf_dir().glob("*")) if (p / "tokenizer.json").exists())
for fn in ("tokenizer.json", "tokenizer_config.json"):
    shutil.copy2(tok_src / fn, src / fn)

g = torch.Generator().manual_seed(1)
ids = torch.randint(0, 1024, (150,), generator=g).tolist()
ids[40] = ids[90] = 7                 # eos inside the prompt: the n-gram context restarts there
with torch.inference_mode():
    out = hf(torch.tensor([ids], device=dev), output_hidden_states=True)
    ref_hidden = [h[0] for h in out.hidden_states]
    ref_logits = out.logits[0, -1].float()
    ref_gen = hf.generate(torch.tensor([ids], device=dev), max_new_tokens=24, do_sample=False,
                          eos_token_id=None, pad_token_id=0)[0, len(ids):].tolist()

gpus = [g_ for g_ in list_gpus() if g_.index == gi]
params = GenParams(max_new_tokens=24, temperature=0)
for policy in ("none", "speed", "capacity"):
    print(f"policy {policy}")
    mdir = compress(src, tmp / policy, policy=policy, device=dev)
    cm = CompressedModel.open(mdir)
    T = cm.manifest["tensors"]
    check(all(T[k]["fmt"] == "raw" for k in T if ".ngram_embedding." in k)
          and sum(".ngram_embedding.shard_" in k for k in T) == PARTS, "n-gram table raw, in row shards")
    lossless = True
    sdict = hf.state_dict()
    for name, meta in T.items():
        if name.startswith("_src/") or ".ngram_embedding.shard_" in name:
            continue
        parts = cm.load_parts(name, dev)
        w = QLinear(meta["fmt"], tuple(meta["shape"]), parts).dense() if meta["fmt"] != "raw" else parts["w"]
        if ".mlp.experts." in name:
            stack, e, which, _ = name.rsplit(".", 3)
            refw = sdict[f"{stack}.{which}"][int(e)]
        else:
            refw = sdict[name]
        lossless &= torch.equal(w.view(-1).view(torch.int16), refw.to(dev).reshape(-1).view(torch.int16)) \
            if refw.dtype == torch.bfloat16 else torch.equal(w.reshape(-1), refw.to(dev).reshape(-1))
    check(lossless, "every tensor decodes bit-exact to the checkpoint")

    plan = make_plan(cm, gpus, 2048)
    eng = Engine(cm, plan)
    check(type(eng).__name__ == "Engine4", "engine dispatch", plan.message)
    hs = eng.hidden_after(ids, cfg.num_hidden_layers)
    for i in range(0, cfg.num_hidden_layers + 1):
        if i >= len(ref_hidden) - 1:     # HF's last hidden state is after the mixer
            break
        a, b = hs[i].float(), ref_hidden[i].float()
        rel = ((a - b).abs().max() / b.abs().max()).item()
        eq = (hs[i] == ref_hidden[i]).float().mean().item() * 100
        what = "embedding x hc" if i == 0 else f"layer {i - 1} ({cfg.layer_types[i - 1]})"
        check(eq == 100.0, f"{what} streams bit-exact vs HF", f"max rel {rel:.1e}, {eq:.2f}% bit-equal")
    logits = eng.prefill(ids, 0)
    rel = ((logits - ref_logits).abs().max() / ref_logits.abs().max()).item()
    check(torch.equal(logits, ref_logits) if policy == "none" else rel < 3e-2 and int(logits.argmax()) == int(ref_logits.argmax()),
          "prefill logits", f"max rel {rel:.1e}")
    eng.reset()
    gen = list(eng.generate_ids(ids, params))
    same = next((i for i, (x, y) in enumerate(zip(gen, ref_gen)) if x != y), len(gen))
    check(same == len(gen) if policy == "none" else same >= 8, "greedy decode vs HF generate", f"first {same}/24 tokens identical")
    ext = ids + gen[:8] + [5, 6, 7]
    a = list(eng.generate_ids(ext, GenParams(max_new_tokens=8, temperature=0)))
    eng.reset()
    b = list(eng.generate_ids(ext, GenParams(max_new_tokens=8, temperature=0)))
    check(a == b, "prompt extension reuses the state", f"cached {a[:4]}.. fresh {b[:4]}..")
    eng.reset()
    hplan = make_plan(cm, gpus, 2048)
    hplan.layers[1] = hplan.layers[3] = "host"
    hplan.compute_host = hplan.head
    eng2 = Engine(cm, hplan)
    c = list(eng2.generate_ids(ids, params))
    check(c == gen, "experts in pinned host memory: same tokens")
    del eng, eng2
    torch.cuda.empty_cache()

shutil.rmtree(tmp)
print("-> all passed" if not fails else f"-> {len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)

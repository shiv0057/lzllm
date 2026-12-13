"""Qwen3.5-MoE engine vs transformers on a tiny random model (same architecture, small dimensions).

usage: test_qwen35.py [gpu]

Builds a random Qwen3_5MoeForCausalLM (3 Gated DeltaNet layers + 1 gated attention layer, 16 experts,
top-4 + shared expert), saves it in the checkpoint layout of Qwen3_5MoeForConditionalGeneration
(model.language_model.*, stacked expert tensors), compresses it with every policy and checks:
  * compression is lossless (every stored tensor decodes to the source bits)
  * hidden states after each layer bit-exact against HF (eager experts), prefill logits and greedy decoding
    (with the recurrent / KV state) against HF generate, for raw / ZN4-RS / EH weights
  * prompt extension (state continued) and a diverging prompt (state recomputed) equal a fresh run
  * experts in pinned host memory give the same results as experts in VRAM
"""
import json
import os

# the layer-by-layer check needs prefill through decode + BF16 GEMM (the fused ZN4 prefill GEMM sums in a
# different order); set before lzllm is imported
os.environ.setdefault("LZLLM_ZN4_MM", "0")
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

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


tc = dict(vocab_size=1024, hidden_size=512, num_hidden_layers=4,
          layer_types=["linear_attention"] * 3 + ["full_attention"], full_attention_interval=4,
          num_attention_heads=4, num_key_value_heads=2, head_dim=128,
          linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=128, linear_value_head_dim=128,
          linear_conv_kernel_dim=4, num_experts=16, num_experts_per_tok=4, moe_intermediate_size=256,
          shared_expert_intermediate_size=256, rms_norm_eps=1e-6, max_position_embeddings=4096,
          rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                           "mrope_section": [6, 5, 5], "mrope_interleaved": True},
          tie_word_embeddings=False, attention_bias=False)
cfg = Qwen3_5MoeTextConfig(**tc)
cfg._attn_implementation = "sdpa"
cfg._experts_implementation = "eager"     # the reference loop (grouped_mm rounds differently)
hf = Qwen3_5MoeForCausalLM(cfg)
inv = hf.model.rotary_emb.inv_freq.clone()          # .to(bf16) would round this fp32 buffer (from_pretrained keeps it)
hf = hf.to(torch.bfloat16)
hf.model.rotary_emb.inv_freq = inv
with torch.no_grad():                         # make the zero-initialised norms (1 + w) and gates non-trivial
    for n, p in hf.named_parameters():
        if n.endswith("norm.weight"):
            p.normal_(0, 0.1) if "linear_attn.norm" not in n else p.normal_(1, 0.1)
        if "experts" in n or "shared_expert" in n or "embed" in n or "lm_head" in n:
            p.normal_(0, 0.05)
hf = hf.to(dev).eval()

tmp = Path(tempfile.mkdtemp())
src = tmp / "src"
src.mkdir()
sd = {}
for k, v in hf.state_dict().items():
    k = "model.language_model." + k[len("model."):] if k.startswith("model.") else k
    sd[k] = v.detach().cpu().contiguous()
sd["mtp.fc.weight"] = torch.zeros(512, 1024, dtype=torch.bfloat16)          # dropped by compress
sd["model.visual.patch_embed.proj.weight"] = torch.zeros(16, 16, dtype=torch.bfloat16)
save_file(sd, str(src / "model.safetensors"))
(src / "config.json").write_text(json.dumps({"architectures": ["Qwen3_5MoeForConditionalGeneration"],
                                             "model_type": "qwen3_5_moe", "text_config": tc,
                                             "tie_word_embeddings": False}))
tok_src = next(p for p in sorted(hf_dir().glob("*")) if (p / "tokenizer.json").exists())
for fn in ("tokenizer.json", "tokenizer_config.json"):
    shutil.copy2(tok_src / fn, src / fn)

g = torch.Generator().manual_seed(1)
ids = torch.randint(0, 1024, (150,), generator=g).tolist()          # > 2 delta-rule chunks of 64
with torch.inference_mode():
    out = hf(torch.tensor([ids], device=dev), output_hidden_states=True)
    ref_hidden = [h[0] for h in out.hidden_states]
    ref_logits = out.logits[0, -1].float()
    ref_gen = hf.generate(torch.tensor([ids], device=dev), max_new_tokens=24, do_sample=False,
                          eos_token_id=None, pad_token_id=0)[0, len(ids):].tolist()

gpus = [g_ for g_ in list_gpus() if g_.index == gi]
params = GenParams(max_new_tokens=24, temperature=0)
results = {}
for policy in ("none", "speed", "capacity"):
    print(f"policy {policy}")
    mdir = compress(src, tmp / policy, policy=policy, device=dev)
    cm = CompressedModel.open(mdir)
    st = cm.manifest["stats"]
    check(not any(k.startswith(("mtp.", "model.visual", "model.language_model")) for k in cm.manifest["tensors"])
          and "model.layers.0.mlp.experts.15.gate_up_proj.weight" in cm.manifest["tensors"],
          "vision / MTP kept apart (_src/), experts split", f"{len(cm.manifest['tensors'])} tensors, {st['ratio']:.3f}x")
    # lossless: every tensor decodes to the source bits
    lossless = True
    for name, meta in cm.manifest["tensors"].items():
        if name.startswith("_src/"):     # vision tower / MTP: kept for `lzllm export` (tests/test_export.py)
            continue
        parts = cm.load_parts(name, dev)
        w = QLinear(meta["fmt"], tuple(meta["shape"]), parts).dense() if meta["fmt"] != "raw" else parts["w"]
        if ".mlp.experts." in name:     # model.layers.0.mlp.experts.3.gate_up_proj.weight -> stacked [3]
            stack, e, which, _ = name.rsplit(".", 3)
            refw = hf.state_dict()[f"{stack}.{which}"][int(e)]
        else:
            refw = hf.state_dict()[name]
        lossless &= torch.equal(w.view(-1).view(torch.int16), refw.to(dev).reshape(-1).view(torch.int16)) \
            if refw.dtype == torch.bfloat16 else torch.equal(w.view(-1), refw.to(dev).reshape(-1))
    check(lossless, "every tensor decodes bit-exact to the checkpoint")

    plan = make_plan(cm, gpus, 2048)
    eng = Engine(cm, plan)
    check(type(eng).__name__ == "Engine35", "engine dispatch", plan.message)
    hs = eng.hidden_after(ids, cfg.num_hidden_layers)
    for i in range(1, cfg.num_hidden_layers):        # HF's last hidden state is after the final norm
        a, b = hs[i].float(), ref_hidden[i].float()
        rel = ((a - b).abs().max() / b.abs().max()).item()
        eq = (hs[i] == ref_hidden[i]).float().mean().item() * 100
        check(eq == 100.0, f"layer {i - 1} ({cfg.layer_types[i - 1]}) hidden bit-exact vs HF", f"max rel {rel:.1e}, {eq:.2f}% bit-equal")
    logits = eng.prefill(ids, 0)
    rel = ((logits - ref_logits).abs().max() / ref_logits.abs().max()).item()
    check(rel < 3e-2 and int(logits.argmax()) == int(ref_logits.argmax()), "prefill logits", f"max rel {rel:.1e}")
    eng.reset()
    gen = list(eng.generate_ids(ids, params))
    same = next((i for i, (x, y) in enumerate(zip(gen, ref_gen)) if x != y), len(gen))
    check(same >= 8, "greedy decode vs HF generate", f"first {same}/24 tokens identical")
    results[policy] = gen
    # continuation: extend the prompt by what was generated -> state continues, equals a fresh run
    ext = ids + gen[:8] + [5, 6, 7]
    a = list(eng.generate_ids(ext, GenParams(max_new_tokens=8, temperature=0)))
    eng.reset()
    b = list(eng.generate_ids(ext, GenParams(max_new_tokens=8, temperature=0)))
    check(a == b, "prompt extension reuses the state", f"cached run {a[:4]}.. fresh {b[:4]}..")
    div = ids[:100] + [9, 9, 9]
    a = list(eng.generate_ids(div, GenParams(max_new_tokens=8, temperature=0)))
    eng.reset()
    b = list(eng.generate_ids(div, GenParams(max_new_tokens=8, temperature=0)))
    check(a == b, "diverging prompt recomputes the state")
    # experts of layers 1 and 3 in host memory
    eng.reset()
    hplan = make_plan(cm, gpus, 2048)
    hplan.layers[1] = hplan.layers[3] = "host"
    hplan.compute_host = hplan.head
    eng2 = Engine(cm, hplan)
    c = list(eng2.generate_ids(ids, params))
    l1 = eng2.layers[1]
    if l1.host is not None:         # slot layout (spec/SPEC_40_host_expert_offload.md): one pinned buffer
        held = l1.host.buf
    else:                           # per-expert parts
        held = l1.experts[0][0].parts["sm" if policy == "speed" else next(iter(l1.experts[0][0].parts))]
    check(c == gen and l1.host_experts and held.is_pinned(),
          "experts in pinned host memory: same tokens", "slots" if l1.host is not None else "per expert")
    del eng, eng2
    torch.cuda.empty_cache()

shutil.rmtree(tmp)
print("-> all passed" if not fails else f"-> {len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)

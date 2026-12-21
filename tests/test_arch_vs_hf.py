"""Dense and MoE architectures vs transformers on tiny random models (same architecture, small dimensions).

usage: test_arch_vs_hf.py [arch ...] [--gpu 0]      (default: every arch below)

For each architecture: build a random model with the transformers class, give its norms non-trivial weights,
save it as a checkpoint, compress it with none / speed / capacity, and check against HF (sdpa attention):
  * the hidden state after every decoder layer, bit-exact
  * the last-token logits of the prefill, bit-exact
  * greedy decoding (KV cache) against HF generate, all tokens identical
LZLLM_FUSED_MAX_M=0 and LZLLM_FUSED_OPS=0 are set (bit-exact needs decompress + BF16 GEMM of the same shapes as
HF; merging q|k|v or gate|up changes the GEMM shape and its last bit), so this checks the model code, not the
fused kernels (tests/test_kernels.py, tests/test_ops.py, tests/test_grouped_gemv.py cover those). The Llama
variants never use the fused path.
"""
import argparse
import os
import shutil
import tempfile
from pathlib import Path

os.environ["LZLLM_FUSED_MAX_M"] = "0"
os.environ["LZLLM_FUSED_OPS"] = "0"      # merged q|k|v, gate|up change the GEMM shapes -> last-bit differences

import torch
import transformers as tf

from lzllm.compress import compress
from lzllm.engine import Engine, GenParams
from lzllm.gpu import list_gpus
from lzllm.model import Layer
from lzllm.placement import make_plan
from lzllm.store import CompressedModel, hf_dir

BASE = dict(vocab_size=1024, hidden_size=512, intermediate_size=1024, num_hidden_layers=4, num_attention_heads=8,
            num_key_value_heads=2, head_dim=64, max_position_embeddings=4096, rms_norm_eps=1e-6, tie_word_embeddings=False)
GEMMA3 = dict(sliding_window=16, query_pre_attn_scalar=64, final_logit_softcapping=30.0, tie_word_embeddings=True,
              layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"],
              rope_parameters={"full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1e6},
                               "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}})
GEMMA3_VISION = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=1, num_attention_heads=2,
                     image_size=56, patch_size=14)
# Muse-Glimmer (spec/SPEC_52_muse_glimmer.md): layers 0-2 sliding with RoPE, layer 3 full attention without RoPE
# (HF's default pattern); a tiny vision tower that compress keeps out of the engine
MUSE = dict(sliding_window=16, final_logit_softcapping=20.0, qk_scale_factor=3.87, output_multiplier=0.25,
            post_norm_eps=1e-8, rope_parameters={"rope_type": "default", "rope_theta": 5e5})
MUSE_VISION = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2,
                   layer_types=["window_attention", "full_attention"])
YARN = {"rope_type": "yarn", "rope_theta": 1e6, "factor": 4.0, "original_max_position_embeddings": 32}
ARCHS = {
    "llama": ("LlamaConfig", "LlamaForCausalLM", {}),
    "qwen3": ("Qwen3Config", "Qwen3ForCausalLM", {}),
    "granite": ("GraniteConfig", "GraniteForCausalLM",
                dict(embedding_multiplier=12.0, residual_multiplier=0.22, attention_multiplier=0.0078125, logits_scaling=8.0)),
    "smollm3": ("SmolLM3Config", "SmolLM3ForCausalLM", dict(no_rope_layer_interval=2, tie_word_embeddings=True, pad_token_id=None)),
    "olmo2": ("Olmo2Config", "Olmo2ForCausalLM", {}),
    "qwen3_moe": ("Qwen3MoeConfig", "Qwen3MoeForCausalLM",
                  dict(num_experts=16, num_experts_per_tok=4, moe_intermediate_size=256, norm_topk_prob=True)),
    # YaRN (spec/SPEC_33_yarn_rope.md): factor 4 over an original 32-token window, so the ramp mixes interpolated
    # and extrapolated frequencies; qwen3_yarn_ms adds attention_factor via mscale / mscale_all_dim
    "llama_yarn": ("LlamaConfig", "LlamaForCausalLM", dict(rope_parameters=YARN)),
    "qwen3_yarn": ("Qwen3Config", "Qwen3ForCausalLM", dict(rope_parameters=YARN)),
    "qwen3_yarn_ms": ("Qwen3Config", "Qwen3ForCausalLM", dict(rope_parameters={**YARN, "mscale": 0.707, "mscale_all_dim": 1.0})),
    "qwen3_moe_yarn": ("Qwen3MoeConfig", "Qwen3MoeForCausalLM",
                       dict(num_experts=16, num_experts_per_tok=4, moe_intermediate_size=256, norm_topk_prob=True,
                            rope_parameters=YARN)),
    "mixtral": ("MixtralConfig", "MixtralForCausalLM", dict(num_local_experts=8, num_experts_per_tok=2)),
    "gemma3": ("Gemma3TextConfig", "Gemma3ForCausalLM", GEMMA3),        # 40 tokens > window 16: masks exercised
    "gemma3_mm": (lambda **kw: tf.Gemma3Config(text_config=kw, vision_config=GEMMA3_VISION, mm_tokens_per_image=4),
                  "Gemma3ForConditionalGeneration", GEMMA3),
    "muse_glimmer": (lambda **kw: tf.MuseGlimmerConfig(text_config=kw, vision_config=MUSE_VISION, out_hidden_size=256,
                                                       projector_hidden_size=128),
                     "MuseGlimmerForConditionalGeneration", MUSE),
}

ap = argparse.ArgumentParser()
ap.add_argument("archs", nargs="*", default=list(ARCHS))
ap.add_argument("--gpu", type=int, default=0)
a = ap.parse_args()
dev = f"cuda:{a.gpu}"
gpus = [g for g in list_gpus() if g.index == a.gpu]
tok_src = next(p for p in sorted(hf_dir().glob("*")) if (p / "tokenizer.json").exists())
fails = []


def check(ok, what, info=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}" + (f"  ({info})" if info else ""), flush=True)
    if not ok:
        fails.append(what)


def bits_equal(a, b):
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


for name in a.archs:
    cname, mname, extra = ARCHS[name]
    print(f"== {name} ({mname})", flush=True)
    torch.manual_seed(0)
    cfg = (cname if callable(cname) else getattr(tf, cname))(**{**BASE, **extra})
    cfg._attn_implementation = "sdpa"
    cfg._experts_implementation = "eager"     # the reference expert loop (no grouped_mm)
    hf = getattr(tf, mname)(cfg)
    bufs = {n: b.clone() for n, b in hf.named_buffers() if "inv_freq" in n}     # keep the fp32 RoPE buffers
    hf = hf.to(torch.bfloat16)
    for n, b in bufs.items():
        mod = hf.get_submodule(n.rsplit(".", 1)[0])
        setattr(mod, n.rsplit(".", 1)[1], b)
    with torch.no_grad():
        for n, p in hf.named_parameters():
            if n.endswith("norm.weight"):
                p.normal_(1.0, 0.1)
    hf = hf.to(dev).eval()
    tmp = Path(tempfile.mkdtemp())
    src = tmp / "src"
    hf.save_pretrained(src)
    for fn in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(tok_src / fn, src / fn)

    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 1024, (40,), generator=g).tolist()
    with torch.inference_mode():
        out = hf(torch.tensor([ids], device=dev), output_hidden_states=True)
        ref_hidden = [h[0] for h in out.hidden_states]
        # the output layer on the last token alone, as lzllm computes it (M=1 and M=T GEMMs differ in the last bit)
        ref_logits = hf(torch.tensor([ids], device=dev), logits_to_keep=1).logits[0, -1]
        ref_gen = hf.generate(torch.tensor([ids], device=dev), max_new_tokens=16, do_sample=False,
                              eos_token_id=None, pad_token_id=0)[0, len(ids):].tolist()

    moe = "num_experts_per_tok" in extra
    for policy in ("none", "speed", "capacity") + (("speed+host",) if moe else ()):
        host = policy.endswith("+host")
        policy = policy.removesuffix("+host")
        cm = CompressedModel.open(compress(src, tmp / policy, policy=policy, device=dev))
        plan = make_plan(cm, gpus, 1024)
        if host:        # routed experts of the odd layers in pinned host memory (staged per call)
            plan.layers = ["host" if i % 2 else d for i, d in enumerate(plan.layers)]
            plan.compute_host = plan.head
            policy = "spd+host"
        eng = Engine(cm, plan)
        rec = []
        orig = Layer.forward
        Layer.forward = lambda self, x, *args, **kw: rec.append(orig(self, x, *args, **kw)) or rec[-1]
        try:
            logits = eng.prefill(ids, 0)
        finally:
            Layer.forward = orig
        L = getattr(cfg, "text_config", cfg).num_hidden_layers
        same = [bits_equal(rec[i], ref_hidden[i + 1]) for i in range(L - 1)]   # HF's last one is after the final norm
        worst = min(((rec[i] == ref_hidden[i + 1]).float().mean().item() * 100 for i in range(L - 1)))
        check(all(same), f"{policy:8} hidden after layers 0..{L - 2} bit-exact", f"lowest {worst:.2f}% bit-equal")
        ref_out = ref_logits.float()
        check(torch.equal(logits, ref_out), f"{policy:8} prefill logits bit-exact",
              f"max abs {(logits - ref_out).abs().max().item():.2e}, argmax {int(logits.argmax())} / {int(ref_out.argmax())}")
        eng.reset()
        gen = list(eng.generate_ids(ids, GenParams(max_new_tokens=16, temperature=0)))
        n_same = next((i for i, (x, y) in enumerate(zip(gen, ref_gen)) if x != y), len(gen))
        check(gen == ref_gen, f"{policy:8} greedy decode vs HF generate", f"first {n_same}/16 tokens identical")
        del eng
    shutil.rmtree(tmp, ignore_errors=True)

print("-> all passed" if not fails else f"-> FAILED: {len(fails)}")
raise SystemExit(1 if fails else 0)

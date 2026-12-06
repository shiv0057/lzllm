"""GLM-4-MoE (spec/SPEC_39_glm4_moe.md) against HF transformers on a tiny random model.

usage: python tests/test_glm4moe.py [gpu]     (sets LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0)

One dense layer then MoE layers (sigmoid router with correction bias, 2 groups, shared expert), partial RoPE
(factor 0.5), q/k/v biases, plus an MTP layer in the checkpoint (as the hub's GLM-4.5 files have; not loaded).
Checks per-layer hidden states, prefill logits and greedy decoding against HF for the raw / speed / capacity policies.
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("LZLLM_FUSED_MAX_M", "0")
os.environ.setdefault("LZLLM_FUSED_OPS", "0")
home = Path(tempfile.mkdtemp(prefix="lzglm"))
real_hf = Path(os.environ.get("LZLLM_HOME", Path.home() / ".lzllm")) / "hf"
os.environ["LZLLM_HOME"] = str(home)            # before lzllm is imported

import torch                                    # noqa: E402
from safetensors.torch import save_file         # noqa: E402
from transformers import Glm4MoeConfig, Glm4MoeForCausalLM        # noqa: E402

from lzllm.compress import compress             # noqa: E402
from lzllm.engine import Engine, GenParams      # noqa: E402
from lzllm.gpu import list_gpus                 # noqa: E402
from lzllm.placement import make_plan           # noqa: E402
from lzllm.store import CompressedModel         # noqa: E402

gi = int(sys.argv[1]) if len(sys.argv) > 1 else 0
dev = f"cuda:{gi}"
fails = []


def check(ok, what, info=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}" + (f"  ({info})" if info else ""), flush=True)
    if not ok:
        fails.append(what)


tok_src = next(p for p in sorted(real_hf.glob("Qwen--*")) if (p / "tokenizer.json").exists())
V = json.loads((tok_src / "config.json").read_text())["vocab_size"]
L = 4
tc = dict(vocab_size=V, hidden_size=256, intermediate_size=512, moe_intermediate_size=256, num_hidden_layers=L,
          num_attention_heads=4, num_key_value_heads=2, head_dim=64, n_routed_experts=8, num_experts_per_tok=3,
          n_shared_experts=1, n_group=2, topk_group=1, first_k_dense_replace=1, norm_topk_prob=True,
          routed_scaling_factor=1.5, attention_bias=True, use_qk_norm=False, max_position_embeddings=4096,
          rms_norm_eps=1e-5, tie_word_embeddings=False, num_nextn_predict_layers=1,
          rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5})
torch.manual_seed(0)
cfg = Glm4MoeConfig(**tc)
cfg._attn_implementation = "sdpa"           # as tests/test_arch_vs_hf.py (lzllm uses SDPA)
cfg._experts_implementation = "eager"
hf = Glm4MoeForCausalLM(cfg)
keep32 = {n: b.clone() for n, b in hf.named_buffers() if b.dtype == torch.float32}
with torch.no_grad():
    for n, p in hf.named_parameters():
        if n.endswith("norm.weight"):
            p.normal_(1, 0.1)
        elif n.endswith(".bias"):
            p.normal_(0, 0.05)
        elif p.dim() >= 2:
            p.normal_(0, 0.05)
hf = hf.to(torch.bfloat16)
for n, b in keep32.items():         # rope inv_freq, router correction bias: fp32 as in HF's checkpoints
    mod, attr = n.rsplit(".", 1)
    setattr(hf.get_submodule(mod), attr, b)
with torch.no_grad():
    for lyr in hf.model.layers[cfg.first_k_dense_replace:]:
        g = lyr.mlp.gate
        g.weight.data = g.weight.data.float()                    # HF's router weight is fp32
        g.e_score_correction_bias.normal_(0, 0.1)
hf = hf.to(dev).eval()

tmp = Path(tempfile.mkdtemp(prefix="lzglmsrc"))
src = tmp / "src"
src.mkdir()
sd = {}
for k, v in hf.state_dict().items():
    if k.endswith(("experts.gate_up_proj", "experts.down_proj")):       # hub format: one tensor per expert
        for e in range(v.shape[0]):
            pre = k.rsplit(".", 1)[0] + f".{e}."
            if k.endswith("gate_up_proj"):
                g_, u_ = v[e].chunk(2, 0)
                sd[pre + "gate_proj.weight"], sd[pre + "up_proj.weight"] = g_.cpu().contiguous(), u_.cpu().contiguous()
            else:
                sd[pre + "down_proj.weight"] = v[e].cpu().contiguous()
    elif "rotary_emb" not in k:
        sd[k] = v.detach().cpu().contiguous()
for k in [k for k in sd if k.startswith("model.layers.1.")]:           # MTP layer (index L): must be ignored
    sd[k.replace("model.layers.1.", f"model.layers.{L}.")] = torch.randn_like(sd[k].float()).to(sd[k].dtype)
save_file(sd, str(src / "model.safetensors"), metadata={"format": "pt"})
conf = cfg.to_dict()
conf["architectures"] = ["Glm4MoeForCausalLM"]
(src / "config.json").write_text(json.dumps(conf))
for fn in ("tokenizer.json", "tokenizer_config.json"):
    shutil.copy2(tok_src / fn, src / fn)

ids = torch.randint(0, 5000, (70,), generator=torch.Generator().manual_seed(1)).tolist()
with torch.inference_mode():
    out = hf(torch.tensor([ids], device=dev), output_hidden_states=True)
    ref_hidden = [h_[0] for h_ in out.hidden_states]
    ref_logits = hf(torch.tensor([ids], device=dev), logits_to_keep=1).logits[0, -1].float()
    ref_gen = hf.generate(torch.tensor([ids], device=dev), max_new_tokens=24, do_sample=False,
                          eos_token_id=None, pad_token_id=0)[0, len(ids):].tolist()

gpus = [g for g in list_gpus() if g.index == gi]
for policy in os.environ.get("POLICIES", "none speed capacity").split():
    print(f"policy {policy}", flush=True)
    cm = CompressedModel.open(compress(src, tmp / policy, policy=policy, device=dev))
    check(not any(k.startswith(f"model.layers.{L}.") for k in cm.manifest["tensors"]), "MTP layer not stored")
    eng = Engine(cm, make_plan(cm, gpus, 2048))
    check(type(eng).__name__ == "EngineMoE", "engine dispatch")
    hs = eng.hidden_after(ids, L)
    for i in range(1, L):
        eq = (hs[i] == ref_hidden[i]).float().mean().item() * 100
        rel = ((hs[i].float() - ref_hidden[i].float()).abs().max() / ref_hidden[i].float().abs().max()).item()
        check(eq == 100.0, f"layer {i - 1} ({'dense' if i - 1 < cfg.first_k_dense_replace else 'moe'}) hidden bit-exact vs HF",
              f"max rel {rel:.1e}, {eq:.2f}% bit-equal")
    eng.reset()
    logits = eng.prefill(ids, 0)
    rel = ((logits - ref_logits).abs().max() / ref_logits.abs().max()).item()
    check(rel < 2e-2 and int(logits.argmax()) == int(ref_logits.argmax()), "prefill logits vs HF", f"max rel {rel:.1e}")
    eng.reset()
    gen = list(eng.generate_ids(ids, GenParams(max_new_tokens=24, temperature=0)))
    same = next((j for j, (x, y) in enumerate(zip(gen, ref_gen)) if x != y), len(gen))
    check(same >= 16, "greedy decode vs HF", f"first {same}/24 tokens identical")
    del eng
    torch.cuda.empty_cache()

shutil.rmtree(tmp)
shutil.rmtree(home)
print("-> all passed" if not fails else f"-> {len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)

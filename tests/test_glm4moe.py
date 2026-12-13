"""GLM-4-MoE (spec/SPEC_39_glm4_moe.md) against HF transformers on a tiny random model.

usage: python tests/test_glm4moe.py [gpu]     (sets LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0)
       LZLLM_FUSED_OPS=1 LZLLM_FUSED_MAX_M=16 python tests/test_glm4moe.py   (the fused path, spec/SPEC_41_fast_launch.md:
       hidden states per token and teacher-forced decode logits close to the unfused engine)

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
# LZLLM_FUSED_OPS=1: the fused path (spec/SPEC_41_fast_launch.md), compared with HF within a tolerance
PARITY = os.environ["LZLLM_FUSED_OPS"] == "0"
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


def close_rows(a, b, tol=2e-2):
    """Fraction of rows (tokens) whose max abs difference is within tol of b's max."""
    return ((a.float() - b.float()).abs().amax(-1) <= tol * b.float().abs().max()).float().mean().item()


def teacher_forced(eng, n=24):
    """Logits of decode steps (T = 1) over the last n prompt tokens."""
    eng.reset()
    n0 = len(ids) - n
    eng.prefill(ids[:n0], 0)
    return torch.stack([eng.step(ids[j], j).clone() for j in range(n0, len(ids))])


def verify_rows(eng, n=8):
    """Logits of the last n prompt tokens from one forward of n tokens (speculative verification, spec/SPEC_46):
    with the T x k grouped expert GEMVs and with the per-expert loop (LZLLM_MOE_GROUPED_MAX_T=0)."""
    import lzllm.moe as lz_moe
    import lzllm.qwen35 as lz_q35
    out = []
    for mt in (16, 0):
        lz_moe.GROUPED_MAX_T = lz_q35.GROUPED_MAX_T = mt
        eng.reset()
        n0 = len(ids) - n
        eng.prefill(ids[:n0], 0)
        out.append(eng.forward(ids[n0:], n0, last=n).clone())
    lz_moe.GROUPED_MAX_T = lz_q35.GROUPED_MAX_T = 16
    return out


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
    if not PARITY:      # reference: the same engine without the fused kernels (same GEMV / GEMM paths; against
        import lzllm.engine as lz_engine      # HF, the GEMV rounding alone flips experts in this tiny random MoE)
        lz_engine.FUSED_OPS = False
        eng0 = Engine(cm, make_plan(cm, gpus, 2048))
        lz_engine.FUSED_OPS = True
        base_h, base_tf = eng0.hidden_after(ids, L), teacher_forced(eng0)
        del eng0
    eng = Engine(cm, make_plan(cm, gpus, 2048))
    check(type(eng).__name__ == "EngineMoE", "engine dispatch")
    check(all(not ly.fused for ly in eng.layers) if PARITY else all(ly.fused for ly in eng.layers),
          "fused layers" if not PARITY else "eager layers (HF parity path)")
    hs = eng.hidden_after(ids, L)
    for i in range(1, L):
        ref = ref_hidden[i] if PARITY else base_h[i]
        eq = (hs[i] == ref).float().mean().item() * 100
        rel = ((hs[i].float() - ref.float()).abs().max() / ref.float().abs().max()).item()
        near = close_rows(hs[i], ref)
        check(eq == 100.0 if PARITY else near >= 0.9, f"layer {i - 1} ({'dense' if i - 1 < cfg.first_k_dense_replace else 'moe'}) hidden {'bit-exact vs HF' if PARITY else 'close to unfused'}",
              f"max rel {rel:.1e}, {eq:.2f}% bit-equal, {near * 100:.0f}% of tokens within 2e-2")
    eng.reset()
    logits = eng.prefill(ids, 0)
    rel = ((logits - ref_logits).abs().max() / ref_logits.abs().max()).item()
    check(not PARITY or rel < 2e-2 and int(logits.argmax()) == int(ref_logits.argmax()), "prefill logits vs HF",
          f"max rel {rel:.1e}" + ("" if PARITY else ", informational"))
    if not PARITY:          # the decode kernels, teacher-forced
        near = close_rows(teacher_forced(eng), base_tf, 5e-2)
        check(near >= 0.9, "teacher-forced decode logits close to unfused", f"{near * 100:.0f}% of 24 steps within 5e-2")
        grouped, loop = verify_rows(eng)
        near_g = close_rows(grouped, teacher_forced(eng)[-8:], 5e-2)
        near_l = close_rows(grouped, loop, 5e-2)
        # vs the loop: the same routing, only the GEMV kind differs; vs decode steps also the attention of T = 8
        # (rounding flips experts of a few rows in this tiny random MoE)
        check(near_l >= 0.9 and near_g >= 0.6, "forward of 8 tokens (grouped experts) close to loop and decode steps",
              f"{near_l * 100:.0f}% / {near_g * 100:.0f}% of 8 rows within 5e-2")
    eng.reset()
    gen = list(eng.generate_ids(ids, GenParams(max_new_tokens=24, temperature=0)))
    same = next((j for j, (x, y) in enumerate(zip(gen, ref_gen)) if x != y), len(gen))
    check(not PARITY or same >= 16, "greedy decode vs HF",
          f"first {same}/24 tokens identical" + ("" if PARITY else ", informational"))
    del eng
    torch.cuda.empty_cache()

shutil.rmtree(tmp)
shutil.rmtree(home)
print("-> all passed" if not fails else f"-> {len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)

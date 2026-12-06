"""gpt-oss (spec/SPEC_38_gpt_oss.md) against HF transformers on a tiny random model.

usage: python tests/test_gptoss.py [gpu]     (sets LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0)

The checkpoint is written as the hub's gpt-oss checkpoints are: experts as MXFP4 blocks + e8m0 scales
(`...experts.gate_up_proj_blocks` [E, 2I, H/32, 16], `..._scales`, `..._bias`), everything else BF16. HF runs the
same weights dequantized (transformers' convert_moe_packed_tensors), eager attention (HF's only one with sinks).
Checks: the MXFP4 bits are stored unchanged (gate_up rows gate first), hidden states per layer, prefill logits and
greedy decoding against HF with a prompt longer than the sliding window, for the raw / speed / capacity policies.
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

# HF parity path (as tests/test_arch_vs_hf.py): with the fused kernels the rounding differs and, in a MoE, a
# flipped expert choice changes a token a lot
os.environ.setdefault("LZLLM_FUSED_MAX_M", "0")
os.environ.setdefault("LZLLM_FUSED_OPS", "0")
home = Path(tempfile.mkdtemp(prefix="lzgo"))
real_hf = Path(os.environ.get("LZLLM_HOME", Path.home() / ".lzllm")) / "hf"
os.environ["LZLLM_HOME"] = str(home)            # before lzllm is imported (lzllm.store reads it at import)

import numpy as np                              # noqa: E402
import torch                                    # noqa: E402
from safetensors.torch import save_file         # noqa: E402
from transformers import GptOssConfig, GptOssForCausalLM          # noqa: E402
from transformers.integrations.mxfp4 import convert_moe_packed_tensors   # noqa: E402

from lzllm.compress import compress             # noqa: E402
from lzllm.engine import Engine, GenParams      # noqa: E402
from lzllm.gpu import list_gpus                 # noqa: E402
from lzllm.kernels.kquant import mxfp4_pack     # noqa: E402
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
E, H, I, L = 8, 256, 256, 4
tc = dict(vocab_size=V, hidden_size=H, intermediate_size=I, num_hidden_layers=L, num_attention_heads=4,
          num_key_value_heads=2, head_dim=64, num_local_experts=E, num_experts_per_tok=2, sliding_window=16,
          layer_types=["sliding_attention", "full_attention"] * (L // 2), max_position_embeddings=4096,
          rms_norm_eps=1e-5, tie_word_embeddings=False, attention_bias=True,
          rope_parameters={"rope_type": "yarn", "rope_theta": 150000.0, "factor": 32.0, "beta_fast": 32.0,
                           "beta_slow": 1.0, "original_max_position_embeddings": 4096, "truncate": False})
torch.manual_seed(0)
cfg = GptOssConfig(**tc)
cfg._attn_implementation = "eager"
cfg._experts_implementation = "eager"
hf = GptOssForCausalLM(cfg)
inv = hf.model.rotary_emb.inv_freq.clone()          # keep the fp32 RoPE buffer (.to(bf16) would round it)
hf = hf.to(torch.bfloat16)
hf.model.rotary_emb.inv_freq = inv
rng = np.random.default_rng(0)
mx = {}
with torch.no_grad():
    for n, p in hf.named_parameters():
        if n.endswith("norm.weight"):
            p.normal_(1, 0.1)
        elif n.endswith(("_bias", ".bias", "sinks")):
            p.normal_(0, 0.5 if n.endswith("sinks") else 0.05)
        elif p.dim() >= 2 and "experts" not in n:
            p.normal_(0, 0.05)
    for i in range(L):
        ex = hf.model.layers[i].mlp.experts
        for which, (n, k) in (("gate_up_proj", (2 * I, H)), ("down_proj", (H, I))):
            blocks = torch.from_numpy(rng.integers(0, 256, size=(E, n, k // 32, 16), dtype=np.uint8))
            scales = torch.from_numpy(rng.integers(118, 124, size=(E, n, k // 32), dtype=np.uint8))
            mx[(i, which)] = (blocks, scales)
            getattr(ex, which).copy_(convert_moe_packed_tensors(blocks, scales))      # [E, K, N], HF's layout
hf = hf.to(dev).eval()

tmp = Path(tempfile.mkdtemp(prefix="lzgosrc"))
src = tmp / "src"
src.mkdir()
sd = {}
for k, v in hf.state_dict().items():
    if k.endswith(("experts.gate_up_proj", "experts.down_proj")):
        i = int(k.split(".")[2])
        blocks, scales = mx[(i, k.rsplit(".", 1)[1])]
        sd[k + "_blocks"], sd[k + "_scales"] = blocks, scales
    else:
        sd[k] = v.detach().cpu().contiguous()
save_file(sd, str(src / "model.safetensors"), metadata={"format": "pt"})
conf = cfg.to_dict()
conf["architectures"] = ["GptOssForCausalLM"]
(src / "config.json").write_text(json.dumps(conf))
for fn in ("tokenizer.json", "tokenizer_config.json"):
    shutil.copy2(tok_src / fn, src / fn)

ids = torch.randint(0, 5000, (90,), generator=torch.Generator().manual_seed(1)).tolist()   # > window (16)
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
    T = cm.manifest["tensors"]
    ok = True
    for i in range(L):
        for which in ("gate_up_proj", "down_proj"):
            blocks, scales = mx[(i, which)]
            for e in (0, E - 1):
                b, s = blocks[e], scales[e]
                if which == "gate_up_proj":
                    perm = torch.cat([torch.arange(0, b.shape[0], 2), torch.arange(1, b.shape[0], 2)])
                    b, s = b[perm], s[perm]
                name = f"model.layers.{i}.mlp.experts.{e}.{which}.weight"
                ok &= T[name]["fmt"] == "mxfp4" and torch.equal(cm.load_parts(name, "cpu")["blk"], mxfp4_pack(b, s))
    check(ok, "experts stored as the checkpoint's MXFP4 bits (gate_up rows gate first)")
    eng = Engine(cm, make_plan(cm, gpus, 2048))
    check(type(eng).__name__ == "EngineMoE", "engine dispatch")
    hs = eng.hidden_after(ids, L) if hasattr(eng, "hidden_after") else None
    if hs is not None:
        for i in range(1, L):
            eq = (hs[i] == ref_hidden[i]).float().mean().item() * 100
            rel = ((hs[i].float() - ref_hidden[i].float()).abs().max() / ref_hidden[i].float().abs().max()).item()
            check(eq == 100.0, f"layer {i - 1} ({cfg.layer_types[i - 1]}) hidden bit-exact vs HF",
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

"""`lzllm export` rebuilds the source checkpoint byte for byte; `lzllm rm` guards sources.

usage: test_export.py [--gpu 0]

Tiny random checkpoints of the layouts compress rewrites: Llama in 3 shards (plain), Mixtral (w1 / w3 merged
into gate_up, block_sparse_moe renamed), Qwen3-MoE (gate_proj / up_proj merged), Gemma 3 multimodal (vision
tower kept as _src/, language_model renamed), Qwen3.5-MoE (stacked [E, N, K] experts split, MTP / visual kept).
Each is compressed with speed and capacity, exported, and every file compared with the source (bytes and
SHA-256), plus --check. Then rm: a source with no verified compressed model is refused, a verified one goes.
"""
import argparse
import filecmp
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import transformers as tf
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0)
a = ap.parse_args()
dev = f"cuda:{a.gpu}"
home = Path(tempfile.mkdtemp())
os.environ["LZLLM_HOME"] = str(home)
from lzllm.compress import compress          # noqa: E402  (LZLLM_HOME is read at import)
from lzllm.export import export              # noqa: E402
from lzllm.store import CompressedModel      # noqa: E402

REAL_HF = Path.home() / ".lzllm" / "hf"
tok_src = next(p for p in sorted(REAL_HF.glob("*")) if (p / "tokenizer.json").exists())
BASE = dict(vocab_size=1024, hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=64, tie_word_embeddings=False)
fails = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        fails.append(what)


def hf_model(name, cfg_cls, model_cls, extra, shard=None):
    torch.manual_seed(0)
    cfg = cfg_cls(**{**BASE, **extra}) if not callable(extra) else extra()
    m = model_cls(cfg).to(torch.bfloat16)
    d = home / "hf" / name
    m.save_pretrained(d, max_shard_size=shard) if shard else m.save_pretrained(d)
    return d


def qwen35_ckpt(name):
    """Qwen3.5-MoE layout as tests/test_qwen35.py writes it (language_model prefix, stacked experts, mtp, visual)."""
    from transformers import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM
    torch.manual_seed(0)
    c = Qwen3_5MoeTextConfig(vocab_size=1024, hidden_size=256, num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=64, linear_num_key_heads=2, linear_num_value_heads=4,
                             linear_key_head_dim=32, linear_value_head_dim=32, num_experts=8, num_experts_per_tok=2,
                             moe_intermediate_size=128, shared_expert_intermediate_size=128,
                             layer_types=["linear_attention", "full_attention"])
    m = Qwen3_5MoeForCausalLM(c).to(torch.bfloat16)
    sd = {("model.language_model." + k[len("model."):] if k.startswith("model.") else k): v.contiguous()
          for k, v in m.state_dict().items()}
    sd["mtp.fc.weight"] = torch.randn(256, 512).to(torch.bfloat16)
    sd["model.visual.patch_embed.proj.weight"] = torch.randn(16, 16).to(torch.bfloat16)
    d = home / "hf" / name
    d.mkdir(parents=True)
    save_file(sd, str(d / "model.safetensors"), metadata={"format": "pt"})
    import json
    cfg = {"architectures": ["Qwen3_5MoeForConditionalGeneration"], "text_config": c.to_dict(), "tie_word_embeddings": False}
    (d / "config.json").write_text(json.dumps(cfg))
    return d


GV = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=1, num_attention_heads=2, image_size=56, patch_size=14)
cases = {
    "llama-3shards": lambda n: hf_model(n, tf.LlamaConfig, tf.LlamaForCausalLM, {}, shard="1MB"),
    "mixtral": lambda n: hf_model(n, tf.MixtralConfig, tf.MixtralForCausalLM, dict(num_local_experts=4, num_experts_per_tok=2)),
    "qwen3-moe": lambda n: hf_model(n, tf.Qwen3MoeConfig, tf.Qwen3MoeForCausalLM,
                                    dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=128)),
    "gemma3-mm": lambda n: hf_model(n, None, tf.Gemma3ForConditionalGeneration,
                                    lambda: tf.Gemma3Config(text_config={**BASE, "tie_word_embeddings": True},
                                                            vision_config=GV, mm_tokens_per_image=4)),
    "qwen35": qwen35_ckpt,
}

for name, make in cases.items():
    print(f"== {name}", flush=True)
    src = make(name)
    for fn in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(tok_src / fn, src / fn)
    (src / "README.md").write_text("model card\n")
    n_st = len(list(src.glob("*.safetensors")))
    for policy in ("speed", "capacity"):
        cm = CompressedModel.open(compress(src, home / "models" / f"{name}-{policy}", policy, device=dev,
                                           source_name=name))
        out = home / "export" / f"{name}-{policy}"
        r = export(cm, out, dev)
        same = all(filecmp.cmp(p, out / p.name, shallow=False) for p in src.iterdir() if p.is_file())
        check(r["ok"] and same, f"{policy:8} export: {n_st} safetensors + other files byte-identical to the source")
        cm2 = CompressedModel.open(cm.path)
        r2 = export(cm2, None, dev, check=True)
        check(r2["ok"] and bool(cm2.manifest.get("source_verified")), f"{policy:8} export --check, manifest marked verified")
        if name == "llama-3shards" and policy == "speed":      # a corrupted part must be caught
            sd = load_file(str(cm.path / "weights-00001.safetensors"))
            k = next(k for k in sd if k.endswith("::w") and sd[k].dtype == torch.bfloat16)
            sd[k] = sd[k].clone(); sd[k].view(-1)[0] += 1
            save_file(sd, str(cm.path / "weights-00001.safetensors"))
            r3 = export(CompressedModel.open(cm.path), None, dev, check=True)
            check(not r3["ok"] and "source_verified" not in CompressedModel.open(cm.path).manifest,
                  "a changed stored tensor fails the check and clears the verified mark")

# rm (through the Rust CLI and its engine daemon, LZLLM_HOME = the temp dir; spec/SPEC_27_rust_only_frontend.md)
print("== rm", flush=True)
env = {**os.environ, "LZLLM_HOME": str(home)}
exe = Path(__file__).resolve().parents[1] / "rust" / "target" / "release" / "lzllm"
if not exe.exists():
    raise SystemExit(f"build the Rust front end first: cd rust && cargo build --release ({exe})")
lz = [str(exe)]
shutil.copytree(home / "hf" / "mixtral", home / "hf" / "orphan")       # no compressed model of it
r = subprocess.run(lz + ["rm", "orphan", "-y"], env=env, capture_output=True, text=True)
check(r.returncode != 0 and (home / "hf" / "orphan").exists(), "rm refuses a source nothing can restore")
r = subprocess.run(lz + ["rm", "mixtral", "-y"], env=env, capture_output=True, text=True)
check(r.returncode == 0 and not (home / "hf" / "mixtral").exists(), "rm deletes a source with a verified compressed model")
r = subprocess.run(lz + ["rm", "mixtral-speed", "mixtral-capacity", "-y"], env=env, capture_output=True, text=True)
check(r.returncode != 0 and (home / "models" / "mixtral-capacity").exists(),
      "rm keeps the last verified copy of a deleted source")
r = subprocess.run(lz + ["export", "mixtral-capacity"], env=env, capture_output=True, text=True)
check(r.returncode == 0 and (home / "hf" / "mixtral" / "model.safetensors").exists(), "export restores it into hf/")
r = subprocess.run(lz + ["list"], env=env, capture_output=True, text=True)
check(any(ln.split()[:1] == ["mixtral"] and "mixtral-capacity" in ln.split() for ln in r.stdout.splitlines())
      and "RESTORABLE FROM" in r.stdout and "GiB free of" in r.stdout, "list shows restorable sources and free space")

shutil.rmtree(home, ignore_errors=True)
print("-> all passed" if not fails else f"-> FAILED: {fails}")
raise SystemExit(1 if fails else 0)

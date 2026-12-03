"""ZN4 embedding: compress stores model.embed_tokens as ZN4, the engines decode only the looked-up rows.

usage: test_embed_zn4.py [--gpu 0]

  * zn4.rows == the decoded table rows, bit for bit (random ids, repeats, every row of a block of 16)
  * tiny Llama (tied and untied) / Qwen3-MoE compressed with speed and capacity: the embedding is ZN4, and the
    engine's prefill logits equal the uncompressed run (LZLLM_FUSED_MAX_M=0, bit-exact), also with the
    embedding kept in host memory
"""
import argparse
import os
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0)
a = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
os.environ["LZLLM_FUSED_MAX_M"] = "0"
os.environ["LZLLM_FUSED_OPS"] = "0"
home = Path(tempfile.mkdtemp())
os.environ["LZLLM_HOME"] = str(home)

import shutil                                  # noqa: E402
import torch                                   # noqa: E402
import transformers as tf                      # noqa: E402
from lzllm.compress import compress            # noqa: E402
from lzllm.engine import Engine                # noqa: E402
from lzllm.gpu import list_gpus                # noqa: E402
from lzllm.kernels import zn4                  # noqa: E402
from lzllm.placement import make_plan          # noqa: E402
from lzllm.store import CompressedModel        # noqa: E402

fails = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        fails.append(what)


dev = "cuda:0"
torch.manual_seed(0)
w = (torch.randn(4096, 512) * 0.02).to(torch.bfloat16)
w.view(-1)[torch.randint(0, w.numel(), (200,))] = 3.0e4          # escapes
w = w.to(dev)
p = zn4.tile(zn4.encode(w), 4096, 512)
ids = torch.cat([torch.randint(0, 4096, (300,)), torch.arange(32, 48), torch.tensor([5, 5, 4095])]).to(dev)
check(torch.equal(zn4.rows(p, ids, 4096, 512), w[ids]), "zn4.rows equals the table rows (tiled)")
p2 = zn4.encode(w)
check(torch.equal(zn4.rows(p2, ids, 4096, 512), w[ids]), "zn4.rows equals the table rows (row-major)")

REAL_HF = Path.home() / ".lzllm" / "hf"
tok_src = next(q for q in sorted(REAL_HF.glob("*")) if (q / "tokenizer.json").exists())
BASE = dict(vocab_size=1024, hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=64)
cases = {
    "llama-tied": (tf.LlamaConfig, tf.LlamaForCausalLM, dict(tie_word_embeddings=True)),
    "llama": (tf.LlamaConfig, tf.LlamaForCausalLM, dict(tie_word_embeddings=False)),
    "qwen3moe": (tf.Qwen3MoeConfig, tf.Qwen3MoeForCausalLM, dict(num_experts=4, num_experts_per_tok=2,
                                                                 moe_intermediate_size=128, tie_word_embeddings=False)),
}
gpus = [g for g in list_gpus() if g.index == 0]
ids = list(range(3, 300, 7))
for name, (C, M, extra) in cases.items():
    torch.manual_seed(0)
    src = home / "hf" / name
    M(C(**BASE, **extra)).to(torch.bfloat16).save_pretrained(src)
    for fn in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(tok_src / fn, src / fn)
    ref = None
    for policy in ("none", "speed", "capacity"):
        cm = CompressedModel.open(compress(src, home / "models" / f"{name}-{policy}", policy, device=dev))
        fmt = cm.manifest["tensors"]["model.embed_tokens.weight"]["fmt"]
        if policy != "none":
            check(fmt == "zn4", f"{name} {policy}: embedding stored as {fmt}")
        for host in ((False, True) if policy == "speed" else (False,)):
            plan = make_plan(cm, gpus, 512)
            if host:
                plan.embed = "host"
            eng = Engine(cm, plan)
            eng.reset()
            lg = eng.prefill(ids, 0).float().cpu()
            if ref is None:
                ref = lg
            else:
                check(torch.equal(lg, ref), f"{name} {policy}{' (embedding on host)' if host else ''}: "
                                            f"prefill logits bit-exact vs uncompressed")
            del eng
            torch.cuda.empty_cache()

shutil.rmtree(home, ignore_errors=True)
print("-> all passed" if not fails else f"-> FAILED: {fails}")
raise SystemExit(1 if fails else 0)

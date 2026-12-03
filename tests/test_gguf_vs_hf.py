"""A GGUF model (lzllm import-gguf) vs transformers loading the same .gguf (its own dequantization and Q / K
un-permutation, an independent implementation), on a real small file, e.g. Llama-3.2-1B-Instruct-Q4_K_M.

  PYTHONPATH=<dir with the gguf package> python tests/test_gguf_vs_hf.py <file.gguf> <hf dir> [--gpu 0] [--fused]

<hf dir>: config.json + tokenizer of the same model. transformers gets the same config.json (its GGUF config
mapping drops Llama 3's rope_scaling). Default (exact) mode sets LZLLM_FUSED_MAX_M=0 / LZLLM_FUSED_OPS=0: every
linear is dequantized to BF16 and multiplied as HF does, so the hidden state after each layer and the logits
must be bit-exact. --fused keeps the k-quant GEMV for decode (fp32 weights, not rounded to BF16): then the logits
agree to rounding and greedy decoding is compared token by token.
"""
import argparse
import os
import shutil
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("gguf"); ap.add_argument("hf"); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--fused", action="store_true")
a = ap.parse_args()
if not a.fused:
    os.environ["LZLLM_FUSED_MAX_M"] = "0"
    os.environ["LZLLM_FUSED_OPS"] = "0"
home = Path(tempfile.mkdtemp())
os.environ["LZLLM_HOME"] = str(home)

import torch                                          # noqa: E402
import transformers as tf                             # noqa: E402

from lzllm.engine import Engine, GenParams            # noqa: E402
from lzllm.gguf import import_gguf                    # noqa: E402
from lzllm.gpu import list_gpus                       # noqa: E402
from lzllm.model import Layer                         # noqa: E402
from lzllm.placement import make_plan                 # noqa: E402
from lzllm.store import CompressedModel               # noqa: E402

dev = f"cuda:{a.gpu}"
fails = []


def check(ok, what, info=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}" + (f"  ({info})" if info else ""), flush=True)
    if not ok:
        fails.append(what)


def bits_equal(x, y):
    return x.shape == y.shape and torch.equal(x.contiguous().view(torch.int16), y.contiguous().view(torch.int16))


gf = Path(a.gguf).resolve()
cm = CompressedModel.open(import_gguf(gf, a.hf, "m"))
print(f"imported: {cm.manifest['stats']['count']}, skipped {cm.manifest['skipped']}")
cfg = tf.AutoConfig.from_pretrained(a.hf)
cfg._attn_implementation = "sdpa"
hf = tf.AutoModelForCausalLM.from_pretrained(str(gf.parent), gguf_file=gf.name, config=cfg, torch_dtype=torch.bfloat16)
hf = hf.to(dev).eval()
tok = tf.AutoTokenizer.from_pretrained(a.hf)
ids = tok.apply_chat_template([{"role": "user", "content": "Explain in two sentences why the sky is blue."}],
                              add_generation_prompt=True)
ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
with torch.inference_mode():
    out = hf(torch.tensor([ids], device=dev), output_hidden_states=True)
    ref_hidden = [h[0] for h in out.hidden_states]
    ref_logits = hf(torch.tensor([ids], device=dev), logits_to_keep=1).logits[0, -1].float()
    ref_gen = hf.generate(torch.tensor([ids], device=dev), max_new_tokens=32, do_sample=False,
                          eos_token_id=None, pad_token_id=0)[0, len(ids):].tolist()

gpus = [g for g in list_gpus() if g.index == a.gpu]
eng = Engine(cm, make_plan(cm, gpus, 2048))
rec = []
orig = Layer.forward
Layer.forward = lambda self, x, *args, **kw: rec.append(orig(self, x, *args, **kw)) or rec[-1]
try:
    logits = eng.prefill(ids, 0)
finally:
    Layer.forward = orig
L = cfg.num_hidden_layers
mode = "fused" if a.fused else "exact"
if not a.fused:
    same = [bits_equal(rec[i], ref_hidden[i + 1]) for i in range(L - 1)]
    worst = min((rec[i] == ref_hidden[i + 1]).float().mean().item() * 100 for i in range(L - 1))
    check(all(same), f"{mode}: hidden after layers 0..{L - 2} bit-exact", f"lowest {worst:.2f}% bit-equal")
    check(torch.equal(logits, ref_logits), f"{mode}: prefill logits bit-exact",
          f"max abs {(logits - ref_logits).abs().max().item():.2e}")
else:
    rel = ((logits - ref_logits).abs().max() / ref_logits.abs().max()).item()
    check(int(logits.argmax()) == int(ref_logits.argmax()) and rel < 2e-2, f"{mode}: prefill logits",
          f"rel max diff {rel:.1e}, argmax {int(logits.argmax())} / {int(ref_logits.argmax())}")
eng.reset()
gen = list(eng.generate_ids(ids, GenParams(max_new_tokens=32, temperature=0)))
n_same = next((i for i, (x, y) in enumerate(zip(gen, ref_gen)) if x != y), len(gen))
check(gen == ref_gen if not a.fused else n_same >= 16, f"{mode}: greedy decode vs HF generate",
      f"first {n_same}/32 tokens identical")
print("  lzllm:", repr(tok.decode(gen)))
print("  HF:   ", repr(tok.decode(ref_gen)))
shutil.rmtree(home, ignore_errors=True)
print("-> all passed" if not fails else f"-> FAILED: {fails}")
raise SystemExit(1 if fails else 0)

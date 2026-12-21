"""Muse-Glimmer (spec/SPEC_52_muse_glimmer.md) with real weights vs transformers, on a truncated checkpoint.

  python tests/test_muse_glimmer_real.py <source dir> [--layers 4] [--tokens 2600] [--gpu 0]

The full model (56 GB of text weights) fits neither one GPU nor host memory for HF, so this keeps the first
`--layers` decoder layers (3 sliding-window layers with RoPE + 1 full-attention NoPE layer for 4), the real
embedding, final norm and lm_head, writes them as a checkpoint, compresses it (speed and capacity) and checks
against HF (sdpa, BF16, same GPU) with LZLLM_FUSED_MAX_M=0 / LZLLM_FUSED_OPS=0:
  * the hidden state after every decoder layer but the last, bit-exact
  * the last-token prefill logits, bit-exact (prompt longer than the 2048 window: the sliding masks matter;
    the prompt is prefilled in one forward as HF does, not in the engine's 1024-token chunks)
  * greedy decode of 16 tokens vs HF generate, identical
Wrap it in a memory cap: systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=2G ...
"""
import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

os.environ["LZLLM_FUSED_MAX_M"] = "0"
os.environ["LZLLM_FUSED_OPS"] = "0"

import torch
import transformers as tf
from safetensors import safe_open
from safetensors.torch import save_file

from lzllm.compress import compress
from lzllm.engine import Engine, GenParams
from lzllm.gpu import list_gpus
from lzllm.model import Layer
from lzllm.placement import make_plan
from lzllm.store import CompressedModel

ap = argparse.ArgumentParser()
ap.add_argument("src", type=Path)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--tokens", type=int, default=2600)
ap.add_argument("--gpu", type=int, default=0)
a = ap.parse_args()
dev = f"cuda:{a.gpu}"
fails = []


def check(ok, what, info=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}" + (f"  ({info})" if info else ""), flush=True)
    if not ok:
        fails.append(what)


def bits_equal(x, y):
    return x.shape == y.shape and torch.equal(x.contiguous().view(torch.int16), y.contiguous().view(torch.int16))


tmp = Path(tempfile.mkdtemp(prefix="muse_real_", dir=os.environ.get("TMPDIR")))
try:
    # truncated checkpoint: the text model's first N layers (vision weights dropped)
    cfg = json.loads((a.src / "config.json").read_text())
    tc = cfg["text_config"]
    N = a.layers
    for k in ("layer_types", "layer_rope_theta"):
        tc[k] = tc[k][:N]
    tc["num_hidden_layers"] = N
    src = tmp / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(cfg, indent=1))
    for fn in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"):
        if (a.src / fn).exists():
            shutil.copy2(a.src / fn, src / fn)
    wm = json.loads((a.src / "model.safetensors.index.json").read_text())["weight_map"]
    keep = [k for k in wm if k == "lm_head.weight" or k.startswith(("model.language_model.embed_tokens.",
                                                                       "model.language_model.norm."))
            or any(k.startswith(f"model.language_model.layers.{i}.") for i in range(N))]
    tensors = {}
    for f in sorted({wm[k] for k in keep}):
        with safe_open(str(a.src / f), framework="pt") as h:
            for k in keep:
                if wm[k] == f:
                    tensors[k] = h.get_tensor(k).clone()
    save_file(tensors, str(src / "model.safetensors"), metadata={"format": "pt"})
    del tensors
    print(f"truncated checkpoint: {N} layers ({tc['layer_types']}, rope {tc['layer_rope_theta']})", flush=True)

    # HF reference: the text model with the real weights (no vision tower)
    tcfg = tf.MuseGlimmerTextConfig(**{k: v for k, v in tc.items() if k != "model_type"})
    tcfg._attn_implementation = "sdpa"
    full_cfg = tf.MuseGlimmerConfig(text_config=tcfg.to_dict(), vision_config=dict(
        hidden_size=64, intermediate_size=128, num_hidden_layers=1, num_attention_heads=2, layer_types=["full_attention"]),
        out_hidden_size=256, projector_hidden_size=128)
    full_cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        hf = tf.MuseGlimmerForConditionalGeneration(full_cfg)
    hf = hf.to_empty(device=dev)
    sd = {}
    with safe_open(str(src / "model.safetensors"), framework="pt", device=dev) as h:
        for k in h.keys():
            sd[k] = h.get_tensor(k)
    missing, unexpected = hf.load_state_dict(sd, strict=False)
    missing = [m for m in missing if not m.startswith("model.vision")]
    assert not missing and not unexpected, (missing, unexpected)
    del sd
    rot = hf.model.language_model.rotary_emb      # fp32 inv_freq, computed as HF does at init
    inv = rot.compute_default_rope_parameters(tcfg)[0].to(dev)
    rot.inv_freq, rot.original_inv_freq = inv, inv.clone()
    hf = hf.to(torch.bfloat16)
    rot.inv_freq, rot.original_inv_freq = inv, inv.clone()
    hf.eval()

    tok = tf.AutoTokenizer.from_pretrained(str(src))
    text = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    ids = tok(text, add_special_tokens=False)["input_ids"][: a.tokens]
    print(f"prompt: {len(ids)} tokens (window {tc['sliding_window']})", flush=True)
    with torch.inference_mode():
        x = torch.tensor([ids], device=dev)
        out = hf(x, output_hidden_states=True)
        ref_hidden = [h[0] for h in out.hidden_states]
        del out
        ref_logits = hf(x, logits_to_keep=1).logits[0, -1].float()
        ref_gen = hf.generate(x, max_new_tokens=16, do_sample=False, eos_token_id=None,
                              pad_token_id=0)[0, len(ids):].tolist()
    del hf
    torch.cuda.empty_cache()

    gpus = [g for g in list_gpus() if g.index == a.gpu]
    for policy in ("speed", "capacity"):
        cm = CompressedModel.open(compress(src, tmp / policy, policy=policy, device=dev))
        eng = Engine(cm, make_plan(cm, gpus, len(ids) + 64))
        eng.PREFILL_CHUNK = len(ids)     # one forward like HF's (1024-token chunks change GEMM shapes, last bits)
        rec = []
        _fwd = Layer.forward
        Layer.forward = lambda self, x, *args, **kw: rec.append(_fwd(self, x, *args, **kw)) or rec[-1]
        try:
            logits = eng.prefill(ids, 0)
        finally:
            Layer.forward = _fwd
        nch = len(rec) // N                      # the engine prefills in chunks: join each layer's outputs
        hid = [torch.cat([rec[k * N + i] for k in range(nch)]) for i in range(N)]
        same = [bits_equal(hid[i], ref_hidden[i + 1]) for i in range(N - 1)]
        worst = min((hid[i] == ref_hidden[i + 1]).float().mean().item() * 100 for i in range(N - 1))
        check(all(same), f"{policy:8} hidden after layers 0..{N - 2} bit-exact", f"lowest {worst:.2f}% bit-equal")
        check(torch.equal(logits, ref_logits), f"{policy:8} prefill logits bit-exact",
              f"max abs {(logits - ref_logits).abs().max().item():.2e}, argmax {int(logits.argmax())} / "
              f"{int(ref_logits.argmax())}")
        eng.reset()
        gen = list(eng.generate_ids(ids, GenParams(max_new_tokens=16, temperature=0)))
        n_same = next((i for i, (p, q) in enumerate(zip(gen, ref_gen)) if p != q), len(gen))
        check(gen == ref_gen, f"{policy:8} greedy decode vs HF generate", f"first {n_same}/16 tokens identical")
        st = cm.manifest["stats"]
        print(f"    {policy}: ratio {st.get('ratio', 0):.3f}", flush=True)
        del eng
        torch.cuda.empty_cache()
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("-> all passed" if not fails else f"-> FAILED: {len(fails)}")
raise SystemExit(1 if fails else 0)

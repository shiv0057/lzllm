"""GGUF import of Qwen2 / Qwen3 / Qwen3-MoE (spec/SPEC_34_gguf_qwen3.md) through llama.cpp's own converter.

usage: python tests/test_gguf_qwen3.py <llama.cpp checkout> [arch ...] [--gpu 0]

Tiny random models with the real Qwen vocabulary (llama.cpp converts the tokenizer; the tokenizer files come from
a Qwen model in $LZLLM_HOME/hf) are converted with convert_hf_to_gguf.py (--outtype bf16 and q8_0), imported with
`import_gguf` and checked:
  * every imported weight equals the HF weight (bf16: exact; q8_0: within the quantization error)
  * prefill logits / greedy tokens follow HF running the imported (dequantized) weights
"""
import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("llama")
ap.add_argument("archs", nargs="*", default=["qwen2", "qwen3", "qwen3_moe"])
ap.add_argument("--gpu", type=int, default=0)
a = ap.parse_args()
llama = Path(a.llama).resolve()
if not (llama / "convert_hf_to_gguf.py").exists():
    raise SystemExit(__doc__)
os.environ.setdefault("LZLLM_FUSED_MAX_M", "0")
os.environ.setdefault("LZLLM_FUSED_OPS", "0")
# models go to a temporary $LZLLM_HOME (set before lzllm is imported: lzllm.store reads it at import);
# the tokenizer comes from a Qwen model in the real one
real_hf = Path(os.environ.get("LZLLM_HOME", Path.home() / ".lzllm")) / "hf"
home = Path(tempfile.mkdtemp(prefix="lzg3"))
os.environ["LZLLM_HOME"] = str(home)

import torch                                            # noqa: E402
import transformers as tf                               # noqa: E402
from safetensors.torch import save_file                # noqa: E402

from lzllm.engine import Engine, GenParams             # noqa: E402
from lzllm.gpu import list_gpus                        # noqa: E402
from lzllm.placement import make_plan                  # noqa: E402
from lzllm.qlinear import QLinear                      # noqa: E402
from lzllm.gguf import import_gguf                     # noqa: E402
from lzllm.store import CompressedModel, models_dir    # noqa: E402

assert models_dir().is_relative_to(home), models_dir()
tok_src = next((p for p in sorted(real_hf.glob("Qwen--*")) if (p / "tokenizer.json").exists()), None)
if tok_src is None:
    raise SystemExit("needs a Qwen model with tokenizer.json in $LZLLM_HOME/hf (e.g. lzllm pull Qwen/Qwen3-0.6B)")

dev = f"cuda:{a.gpu}"
gpus = [g for g in list_gpus() if g.index == a.gpu]
V = json.loads((tok_src / "config.json").read_text())["vocab_size"]
BASE = dict(vocab_size=V, hidden_size=256, intermediate_size=512, num_hidden_layers=3, num_attention_heads=4,
            num_key_value_heads=2, head_dim=64, max_position_embeddings=4096, rms_norm_eps=1e-6,
            tie_word_embeddings=False, rope_parameters={"rope_type": "default", "rope_theta": 1e6})
ARCHS = {"qwen2": ("Qwen2Config", "Qwen2ForCausalLM", {}),
         "qwen3": ("Qwen3Config", "Qwen3ForCausalLM", {}),
         "qwen3_moe": ("Qwen3MoeConfig", "Qwen3MoeForCausalLM",
                       dict(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=256, norm_topk_prob=True))}
fails = []


def check(ok, what, info=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}" + (f"  ({info})" if info else ""), flush=True)
    if not ok:
        fails.append(what)


tmp = Path(tempfile.mkdtemp(prefix="lzg3src"))
for arch in a.archs:
    cname, mname, extra = ARCHS[arch]
    print(f"== {arch}", flush=True)
    torch.manual_seed(0)
    cfg = getattr(tf, cname)(**BASE, **extra)
    cfg._attn_implementation = "sdpa"
    cfg._experts_implementation = "eager"          # lzllm's expert loop order (as tests/test_qwen4.py)
    hf = getattr(tf, mname)(cfg)
    bufs = {n: b.clone() for n, b in hf.named_buffers() if "inv_freq" in n}     # keep the fp32 RoPE buffers
    hf = hf.to(torch.bfloat16)
    for n, b in bufs.items():
        setattr(hf.get_submodule(n.rsplit(".", 1)[0]), n.rsplit(".", 1)[1], b)
    with torch.no_grad():
        for n, p in hf.named_parameters():
            if n.endswith("norm.weight"):
                p.normal_(1, 0.1)
            elif p.dim() >= 2:
                p.normal_(0, 0.05)
            else:
                p.normal_(0, 0.05)                      # Qwen2 q / k / v biases
    hf = hf.to(dev).eval()
    sd = {k: v.detach().cpu().contiguous() for k, v in hf.state_dict().items()}
    src = tmp / arch
    src.mkdir()
    save_file(sd, str(src / "model.safetensors"), metadata={"format": "pt"})
    conf = cfg.to_dict()
    conf["architectures"] = [mname]
    (src / "config.json").write_text(json.dumps(conf))
    for f in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        if (tok_src / f).exists():
            shutil.copy2(tok_src / f, src / f)
    ids = torch.randint(0, 5000, (120,), generator=torch.Generator().manual_seed(1)).tolist()
    for outtype in ("bf16", "q8_0"):
        gg = tmp / f"{arch}-{outtype}.gguf"
        env = {**os.environ, "PYTHONPATH": f"{llama / 'gguf-py'}:{os.environ.get('PYTHONPATH', '')}"}
        r = subprocess.run([sys.executable, str(llama / "convert_hf_to_gguf.py"), str(src), "--outtype", outtype,
                            "--outfile", str(gg)], env=env, capture_output=True, text=True)
        check(r.returncode == 0, f"{outtype}: llama.cpp convert_hf_to_gguf.py",
              r.stderr.strip().splitlines()[-1] if r.returncode else "")
        if r.returncode:
            print(r.stderr[-2000:])
            continue
        out = import_gguf(gg, src, f"{arch}-{outtype}")
        cm = CompressedModel.open(out)
        T = cm.manifest["tensors"]
        deq, bad, worst = {}, [], 0.0
        for name, meta in T.items():
            parts = cm.load_parts(name, dev)
            if meta["fmt"] == "raw":
                w = parts["w"].float()
            else:
                w = QLinear(meta["fmt"], tuple(meta["shape"]), {k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
                                                                 for k, v in parts.items()}).dense().float()
            if ".mlp.experts." in name:
                stack, e, which, _ = name.rsplit(".", 3)
                if which == "gate_up_proj":
                    ref = torch.cat([sd[f"{stack}.{e}.gate_proj.weight"], sd[f"{stack}.{e}.up_proj.weight"]]) \
                        if f"{stack}.{e}.gate_proj.weight" in sd else sd[f"{stack}.gate_up_proj"][int(e)]
                else:
                    ref = sd.get(f"{stack}.{e}.down_proj.weight", sd.get(f"{stack}.down_proj", None))
                    ref = ref if ref.dim() == 2 else ref[int(e)]
            else:
                ref = sd[name]
            ref = ref.to(dev).float().reshape(w.shape)
            deq[name] = w.reshape(ref.shape)
            err = ((w.reshape(ref.shape) - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item()
            worst = max(worst, err)
            if err > (0.0 if outtype == "bf16" else 1.5e-2):
                bad.append(f"{name} {err:.1e}")
        check(not bad, f"{outtype}: {len(T)} imported tensors match HF", f"worst rel {worst:.1e}" + (f"; {bad[:3]}" if bad else ""))
        hq = copy.deepcopy(hf)
        sq = hq.state_dict()
        with torch.no_grad():
            for name, w in deq.items():
                if ".mlp.experts." in name:
                    stack, e, which, _ = name.rsplit(".", 3)
                    if f"{stack}.{e}.gate_proj.weight" in sq:
                        if which == "gate_up_proj":
                            g_, u_ = w.chunk(2, 0)
                            sq[f"{stack}.{e}.gate_proj.weight"].copy_(g_); sq[f"{stack}.{e}.up_proj.weight"].copy_(u_)
                        else:
                            sq[f"{stack}.{e}.down_proj.weight"].copy_(w)
                    else:
                        sq[f"{stack}.{which}"][int(e)].copy_(w.reshape(sq[f"{stack}.{which}"][int(e)].shape))
                else:
                    sq[name].copy_(w.reshape(sq[name].shape))
            # the output layer on the last token alone, as lzllm computes it (M=1 and M=T GEMMs differ in the last bit)
            ref_logits = hq(torch.tensor([ids], device=dev), logits_to_keep=1).logits[0, -1].float()
            ref_gen = hq.generate(torch.tensor([ids], device=dev), max_new_tokens=16, do_sample=False,
                                  eos_token_id=None, pad_token_id=0)[0, len(ids):].tolist()
        del hq
        eng = Engine(cm, make_plan(cm, gpus, 2048))
        logits = eng.prefill(ids, 0)
        rel = ((logits - ref_logits).abs().max() / ref_logits.abs().max()).item()
        check(rel < 2e-2 and int(logits.argmax()) == int(ref_logits.argmax()), f"{outtype}: prefill logits vs HF",
              f"max rel {rel:.1e}")
        eng.reset()
        gen = list(eng.generate_ids(ids, GenParams(max_new_tokens=16, temperature=0)))
        same = next((i for i, (x, y) in enumerate(zip(gen, ref_gen)) if x != y), len(gen))
        check(same >= 8, f"{outtype}: greedy decode vs HF", f"first {same}/16 tokens identical")
        del eng
        torch.cuda.empty_cache()

shutil.rmtree(tmp)
shutil.rmtree(home)
print("-> all passed" if not fails else f"-> {len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)

"""GGUF import of Qwen4-MoE (lzllm/gguf_qwen4.py, spec/SPEC_31_gguf_qwen4.md) through llama.cpp's own converter.

usage: PYTHONPATH=<transformers main> python tests/test_gguf_qwen4.py <llama.cpp checkout> [gpu]

A tiny random Qwen4MoeForConditionalGeneration (real vocabulary: llama.cpp converts the tokenizer) is converted with
llama.cpp's convert_hf_to_gguf.py (--outtype bf16 and q8_0), imported with `import_gguf` and checked:
  * every imported weight equals the HF weight (bf16: exact for the matrices, norms within the 1 + w rounding;
    q8_0: within the quantization error), i.e. the un-merging, V-head reordering and block permutations are right
  * the engine's logits / greedy tokens follow HF (bf16 GGUF), and stay close for q8_0
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("LZLLM_ZN4_MM", "0")
llama = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
if llama is None or not (llama / "convert_hf_to_gguf.py").exists():
    raise SystemExit(__doc__)
gi = int(sys.argv[2]) if len(sys.argv) > 2 else 0
home = Path(tempfile.mkdtemp(prefix="lzg"))
os.environ["LZLLM_HOME"] = str(home)

import torch                                            # noqa: E402
from huggingface_hub import hf_hub_download            # noqa: E402
from safetensors.torch import save_file                # noqa: E402
from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig   # noqa: E402

from lzllm.engine import Engine, GenParams             # noqa: E402
from lzllm.gguf import import_gguf                     # noqa: E402
from lzllm.gpu import list_gpus                        # noqa: E402
from lzllm.placement import make_plan                  # noqa: E402
from lzllm.qlinear import QLinear                      # noqa: E402
from lzllm.store import CompressedModel                # noqa: E402

dev = f"cuda:{gi}"
torch.manual_seed(0)
fails = []


def check(ok, what, info=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}" + (f"  ({info})" if info else ""), flush=True)
    if not ok:
        fails.append(what)


REPO = "Qwen/Qwen4-35B-A3B"
real = json.loads(Path(hf_hub_download(REPO, "config.json")).read_text())
V = real["text_config"]["vocab_size"]
tc = dict(vocab_size=V, hidden_size=256, num_hidden_layers=4,
          layer_types=["linear_attention"] * 3 + ["full_attention"],
          num_attention_heads=4, num_key_value_heads=2, head_dim=128,
          linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=64,
          linear_conv_kernel_dim=4, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=256,
          shared_expert_intermediate_size=256, rms_norm_eps=1e-6, max_position_embeddings=4096,
          rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                           "mrope_section": [6, 5, 5], "mrope_interleaved": True},
          tie_word_embeddings=False, attention_bias=False, hidden_act="silu", output_gate_type="sigmoid",
          hc_count=4, hc_lowrank=256, ple_layer_ids=[2], ple_embed_dim=256, ple_conv_kernel_size=4,
          ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=1000, make_ngram_vocab_size_divisible_by=64,
          split_ngram_parts=4, seed=1234, indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=64,
          indexer_budget=32, indexer_compress_ratio=4,
          eos_token_id=real["text_config"]["eos_token_id"], bos_token_id=real["text_config"]["bos_token_id"],
          pad_token_id=None)
cfg = Qwen4MoeTextConfig(**tc)
cfg._attn_implementation = "sdpa"
cfg._experts_implementation = "eager"
hf = Qwen4MoeForCausalLM(cfg)
inv = hf.model.rotary_emb.inv_freq.clone()
hf = hf.to(torch.bfloat16)
hf.model.rotary_emb.inv_freq = inv
with torch.no_grad():
    for n, p in hf.named_parameters():
        if p.dtype != torch.bfloat16:
            continue
        if n.endswith("norm.weight") or "layernorm" in n or "norm_" in n:
            p.normal_(0, 0.1) if "linear_attn.norm" not in n else p.normal_(1, 0.1)
        elif p.dim() >= 2:
            p.normal_(0, 0.05)
        elif "A_log" in n or "dt_bias" in n:
            p.normal_(0, 0.5)
hf = hf.to(dev).eval()
sdict = {k: v.detach().cpu() for k, v in hf.state_dict().items()}

tmp = Path(tempfile.mkdtemp(prefix="lzgq4"))
src = tmp / "src"
(src / "tokenizer-compat").mkdir(parents=True)
sd = {}
for k, v in sdict.items():
    k = "model.language_model." + k[len("model."):] if k.startswith("model.") else k
    if k.endswith("ngram_embedding.weight"):
        for j, part in enumerate(v.chunk(4, 0)):
            sd[k.replace("ngram_embedding.weight", f"ngram_embedding.shard_{j}.weight")] = part.contiguous()
        continue
    sd[k] = v.contiguous()
save_file(sd, str(src / "model.safetensors"), metadata={"format": "pt"})
conf = {k: v for k, v in real.items() if k not in ("text_config",)}
conf["text_config"] = {**real["text_config"], **tc, "model_type": "qwen4_moe_text"}
conf["text_config"].pop("mtp", None)
conf["text_config"]["mtp_num_hidden_layers"] = 0
conf["language_model_only"] = True
(src / "config.json").write_text(json.dumps(conf))
for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
    p = Path(hf_hub_download(REPO, f"tokenizer-compat/{f}"))
    (src / "tokenizer-compat" / f).write_bytes(p.read_bytes())
for f in ("generation_config.json",):
    (src / f).write_bytes(Path(hf_hub_download(REPO, f)).read_bytes())

g = torch.Generator().manual_seed(1)
ids = torch.randint(0, 5000, (150,), generator=g).tolist()
with torch.inference_mode():
    ref_logits = hf(torch.tensor([ids], device=dev)).logits[0, -1].float()
    ref_gen = hf.generate(torch.tensor([ids], device=dev), max_new_tokens=16, do_sample=False,
                          eos_token_id=None, pad_token_id=0)[0, len(ids):].tolist()
gpus = [g_ for g_ in list_gpus() if g_.index == gi]

for outtype in ("bf16", "q8_0"):
    print(f"outtype {outtype}", flush=True)
    gg = tmp / f"m-{outtype}.gguf"
    env = {**os.environ, "PYTHONPATH": f"{llama / 'gguf-py'}:{os.environ.get('PYTHONPATH', '')}"}
    r = subprocess.run([sys.executable, str(llama / "convert_hf_to_gguf.py"), str(src), "--outtype", outtype,
                        "--outfile", str(gg), "--no-mtp"], env=env, capture_output=True, text=True)
    if r.returncode:
        r = subprocess.run([sys.executable, str(llama / "convert_hf_to_gguf.py"), str(src), "--outtype", outtype,
                            "--outfile", str(gg)], env=env, capture_output=True, text=True)
    check(r.returncode == 0, "llama.cpp convert_hf_to_gguf.py", r.stderr.strip().splitlines()[-1] if r.returncode else gg.name)
    if r.returncode:
        print(r.stderr[-3000:])
        continue
    out = import_gguf(gg, src, f"q4-{outtype}")
    cm = CompressedModel.open(out)
    T = cm.manifest["tensors"]
    worst, bad = 0.0, []
    deq = {}                                       # imported weights, for an HF reference with the same weights
    for name, meta in T.items():
        parts = cm.load_parts(name, dev)
        if meta["fmt"] == "raw":
            w = parts["w"].float()
        else:
            w = QLinear(meta["fmt"], tuple(meta["shape"]), {k: v.to(dev) for k, v in parts.items()}).dense().float()
        if ".mlp.experts." in name:
            stack, e, which, _ = name.rsplit(".", 3)
            ref = sdict[f"{stack}.{which}"][int(e)]
        else:
            ref = sdict[name]
        ref = ref.to(dev).float().reshape(w.shape)
        deq[name] = w.clone()
        if name.endswith("A_log"):
            w, ref = -w.exp(), -ref.exp()              # stored as -exp(A_log)
        err = ((w - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item()
        exact = torch.equal(w, ref)
        is_norm = name.endswith(("norm.weight", "layernorm.weight", "hc_norm.weight")) and "linear_attn.norm" not in name
        lim = 0.0 if (outtype == "bf16" and meta["fmt"] == "raw" and not is_norm and not name.endswith("A_log")) else \
            (2e-2 if is_norm or name.endswith("A_log") or outtype == "bf16" else 1.5e-2)
        if err > lim and not exact:
            bad.append(f"{name} {err:.1e}")
        worst = max(worst, err)
    check(not bad, f"{len(T)} imported tensors match HF", f"worst rel {worst:.1e}" + (f"; {bad[:4]}" if bad else ""))
    r_logits, r_gen = ref_logits, ref_gen
    if outtype != "bf16":      # quantized: compare with HF running the dequantized weights (same math, same weights)
        import copy
        hq = copy.deepcopy(hf)
        sdq = hq.state_dict()
        with torch.no_grad():
            for name, w in deq.items():
                if ".mlp.experts." in name:
                    stack, e, which, _ = name.rsplit(".", 3)
                    sdq[f"{stack}.{which}"][int(e)].copy_(w.reshape(sdq[f"{stack}.{which}"][int(e)].shape))
                else:
                    sdq[name].copy_(w.reshape(sdq[name].shape))
        with torch.inference_mode():
            r_logits = hq(torch.tensor([ids], device=dev)).logits[0, -1].float()
            r_gen = hq.generate(torch.tensor([ids], device=dev), max_new_tokens=16, do_sample=False,
                                eos_token_id=None, pad_token_id=0)[0, len(ids):].tolist()
        del hq
    plan = make_plan(cm, gpus, 2048)
    eng = Engine(cm, plan)
    check(type(eng).__name__ == "Engine4", "engine dispatch", plan.message)
    logits = eng.prefill(ids, 0)
    rel = ((logits - r_logits).abs().max() / r_logits.abs().max()).item()
    top = int(logits.argmax()) == int(r_logits.argmax())
    check(rel < 5e-2 and top, "prefill logits vs HF" + (" (dequantized weights)" if outtype != "bf16" else ""), f"max rel {rel:.1e}, top-1 {'same' if top else 'differs'}")
    eng.reset()
    gen = list(eng.generate_ids(ids, GenParams(max_new_tokens=16, temperature=0)))
    same = next((i for i, (x, y) in enumerate(zip(gen, r_gen)) if x != y), len(gen))
    check(same >= 8, "greedy decode vs HF", f"first {same}/16 tokens identical")
    del eng
    torch.cuda.empty_cache()

import shutil                                          # noqa: E402
shutil.rmtree(tmp)
shutil.rmtree(home)
print("-> all passed" if not fails else f"-> {len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)

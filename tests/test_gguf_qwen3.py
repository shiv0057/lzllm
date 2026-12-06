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
ap.add_argument("archs", nargs="*", default=["qwen2", "qwen3", "qwen3_moe", "mistral", "gemma3", "qwen3_5_moe"])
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


def tokenizer_dir(pat):
    d = next((p for p in sorted(real_hf.glob(pat)) if (p / "tokenizer.json").exists()), None)
    if d is None:
        raise SystemExit(f"needs a model {pat} with tokenizer.json in $LZLLM_HOME/hf "
                         "(lzllm pull Qwen/Qwen3-0.6B, google/gemma-3-1b-it)")
    return d


dev = f"cuda:{a.gpu}"
gpus = [g for g in list_gpus() if g.index == a.gpu]
BASE = dict(hidden_size=256, intermediate_size=512, num_hidden_layers=3, num_attention_heads=4,
            num_key_value_heads=2, head_dim=64, max_position_embeddings=4096, rms_norm_eps=1e-6,
            tie_word_embeddings=False, rope_parameters={"rope_type": "default", "rope_theta": 1e6})
ARCHS = {"qwen2": ("Qwen2Config", "Qwen2ForCausalLM", {}),
         "qwen3": ("Qwen3Config", "Qwen3ForCausalLM", {}),
         "qwen3_moe": ("Qwen3MoeConfig", "Qwen3MoeForCausalLM",
                       dict(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=256, norm_topk_prob=True)),
         # llama.cpp converts Mistral as "llama" (Q / K rows permuted)
         "mistral": ("MistralConfig", "MistralForCausalLM", dict(sliding_window=None)),
         # norms stored as 1 + w (in BF16: rounded), OOV embedding rows dropped, sliding / full layers
         "gemma3": ("Gemma3TextConfig", "Gemma3ForCausalLM",
                    dict(num_hidden_layers=4, sliding_window=64, layer_types=["sliding_attention"] * 3 + ["full_attention"],
                         query_pre_attn_scalar=64, tie_word_embeddings=True,
                         rope_parameters={"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                                          "full_attention": {"rope_type": "default", "rope_theta": 1e6}}))}
# Gated DeltaNet + gated attention (llama.cpp "qwen35moe"): norms 1 + w, A_log as -exp, V heads reordered
ARCHS["qwen3_5_moe"] = ("Qwen3_5MoeTextConfig", "Qwen3_5MoeForCausalLM",
                        dict(hidden_size=512, num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"],
                             full_attention_interval=4, head_dim=128, linear_num_key_heads=2, linear_num_value_heads=4,
                             linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
                             num_experts=8, num_experts_per_tok=2, moe_intermediate_size=256,
                             shared_expert_intermediate_size=256, attention_bias=False,
                             rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                                              "mrope_section": [6, 5, 5], "mrope_interleaved": True}))
# GLM-4-MoE (llama.cpp "glm4moe"): dense first layer, sigmoid router + correction bias (F32), shared expert,
# partial RoPE, q/k/v biases; the converter needs GLM's tokenizer (config + tokenizer of zai-org/GLM-4.5-Air)
ARCHS["glm4_moe"] = ("Glm4MoeConfig", "Glm4MoeForCausalLM",
                     dict(n_routed_experts=8, num_experts_per_tok=2, moe_intermediate_size=256, n_shared_experts=1,
                          first_k_dense_replace=1, norm_topk_prob=True, routed_scaling_factor=1.5, n_group=1,
                          topk_group=1, attention_bias=True, use_qk_norm=False, num_nextn_predict_layers=0,
                          rope_parameters={"rope_type": "default", "rope_theta": 1e6, "partial_rotary_factor": 0.5}))
TOKENIZER = {"gemma3": "*gemma-3*", "glm4_moe": "zai-org--GLM-4.5-Air*"}


def tolerance(arch, outtype, name):
    """Max relative error of an imported tensor. The converter computed some tensors in BF16: Gemma 3 / Qwen3.5
    norms as 1 + w (rounded at |1 + w|), Qwen3.5 A_log as -exp(A_log) (imported as log(-a))."""
    if outtype != "bf16":
        return 1.5e-2 if not name.endswith("A_log") else 2e-2
    if arch == "gemma3" and name.endswith("norm.weight"):
        return 8e-3
    if arch == "qwen3_5_moe" and (name.endswith("A_log") or name.endswith("norm.weight") and "linear_attn.norm" not in name):
        return 4e-2
    return 0.0
fails = []


def check(ok, what, info=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}" + (f"  ({info})" if info else ""), flush=True)
    if not ok:
        fails.append(what)


tmp = Path(tempfile.mkdtemp(prefix="lzg3src"))
for arch in a.archs:
    cname, mname, extra = ARCHS[arch]
    print(f"== {arch}", flush=True)
    tok_src = tokenizer_dir(TOKENIZER.get(arch, "Qwen--*"))
    V = json.loads((tok_src / "config.json").read_text()).get("vocab_size") or \
        json.loads((tok_src / "config.json").read_text())["text_config"]["vocab_size"]
    torch.manual_seed(0)
    cfg = getattr(tf, cname)(**{**BASE, "vocab_size": V, **extra})
    cfg._attn_implementation = "sdpa"
    cfg._experts_implementation = "eager"          # lzllm's expert loop order (as tests/test_qwen4.py)
    hf = getattr(tf, mname)(cfg)
    bufs = {n: b.clone() for n, b in hf.named_buffers() if "inv_freq" in n}     # keep the fp32 RoPE buffers
    hf = hf.to(torch.bfloat16)
    for n, b in hf.named_buffers():
        if n.endswith("e_score_correction_bias"):
            b.normal_(0, 0.1)
    for n, b in bufs.items():
        setattr(hf.get_submodule(n.rsplit(".", 1)[0]), n.rsplit(".", 1)[1], b)
    with torch.no_grad():
        for n, p in hf.named_parameters():
            if n.endswith("norm.weight") and arch == "qwen3_5_moe" and "linear_attn.norm" not in n:
                p.normal_(0, 0.1)                       # zero-centred (1 + w) norms
            elif n.endswith("A_log"):
                p.uniform_(-1, 1)
            elif n.endswith("norm.weight"):
                p.normal_(1, 0.1)
            elif p.dim() >= 2:
                p.normal_(0, 0.05)
            elif n.endswith("e_score_correction_bias"):
                p.normal_(0, 0.1)
            else:
                p.normal_(0, 0.05)                      # Qwen2 q / k / v biases
    hf = hf.to(dev).eval()
    sd = {k: v.detach().cpu().contiguous() for k, v in hf.state_dict().items()}
    if arch == "glm4_moe":          # hub format (what llama.cpp's converter reads): one tensor per expert
        for k in [k for k in sd if k.endswith(("experts.gate_up_proj", "experts.down_proj"))]:
            v = sd.pop(k)
            for e in range(v.shape[0]):
                pre = k.rsplit(".", 1)[0] + f".{e}."
                if k.endswith("gate_up_proj"):
                    sd[pre + "gate_proj.weight"], sd[pre + "up_proj.weight"] = (t.contiguous() for t in v[e].chunk(2, 0))
                else:
                    sd[pre + "down_proj.weight"] = v[e].contiguous()
    src = tmp / arch
    src.mkdir()
    save_file(sd, str(src / "model.safetensors"), metadata={"format": "pt"})
    conf = cfg.to_dict()
    conf["architectures"] = [mname]
    (src / "config.json").write_text(json.dumps(conf))
    for f in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "tokenizer.model", "chat_template.jinja"):
        if (tok_src / f).exists():
            shutil.copy2(tok_src / f, src / f)
    ids = torch.randint(0, 5000, (120,), generator=torch.Generator().manual_seed(1)).tolist()
    # Qwen3.5: also with out_proj kept in llama.cpp's tiled V order (as Q4_K files need; the engine reorders)
    runs = [("bf16", 0), ("q8_0", 0)] + ([("q8_0", 1)] if arch == "qwen3_5_moe" else [])
    for outtype, tiled in runs:
        os.environ["LZLLM_GGUF_OUT_TILED"] = str(tiled)
        lab = f"{outtype} (out_proj tiled)" if tiled else outtype
        gg = tmp / f"{arch}-{outtype}{'-tiled' if tiled else ''}.gguf"
        env = {**os.environ, "PYTHONPATH": f"{llama / 'gguf-py'}:{os.environ.get('PYTHONPATH', '')}"}
        r = subprocess.run([sys.executable, str(llama / "convert_hf_to_gguf.py"), str(src), "--outtype", outtype,
                            "--outfile", str(gg), *(["--no-mtp"] if arch == "qwen3_5_moe" else [])], env=env, capture_output=True, text=True)
        check(r.returncode == 0, f"{lab}: llama.cpp convert_hf_to_gguf.py",
              r.stderr.strip().splitlines()[-1] if r.returncode else "")
        if r.returncode:
            print(r.stderr[-2000:])
            continue
        out = import_gguf(gg, src, f"{arch}-{outtype}{'-tiled' if tiled else ''}")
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
            ref = ref.to(dev).float()
            if name == "model.embed_tokens.weight" and ref.shape[0] > w.shape[0]:
                ref = ref[:w.shape[0]]                  # Gemma 3: OOV rows dropped by the converter
            ref = ref.reshape(w.shape)
            if tiled and name.endswith("linear_attn.out_proj.weight"):    # tiled -> grouped input columns
                kh, vh, dv = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_value_head_dim
                w = w.view(-1, vh // kh, kh, dv).transpose(1, 2).reshape(w.shape)
            deq[name] = w.reshape(ref.shape)
            err = ((w.reshape(ref.shape) - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item()
            worst = max(worst, err)
            if err > tolerance(arch, outtype, name):
                bad.append(f"{name} {err:.1e}")
        check(not bad, f"{lab}: {len(T)} imported tensors match HF", f"worst rel {worst:.1e}" + (f"; {bad[:3]}" if bad else ""))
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
                elif name == "model.embed_tokens.weight":
                    sq[name][:w.shape[0]].copy_(w)
                else:
                    sq[name].copy_(w.reshape(sq[name].shape))
            # the output layer on the last token alone, as lzllm computes it (M=1 and M=T GEMMs differ in the last bit)
            ref_logits = hq(torch.tensor([ids], device=dev), logits_to_keep=1).logits[0, -1].float()
            ref_gen = hq.generate(torch.tensor([ids], device=dev), max_new_tokens=16, do_sample=False,
                                  eos_token_id=None, pad_token_id=0)[0, len(ids):].tolist()
        del hq
        eng = Engine(cm, make_plan(cm, gpus, 2048))
        logits = eng.prefill(ids, 0)
        ref_logits = ref_logits[:logits.shape[-1]]
        rel = ((logits - ref_logits).abs().max() / ref_logits.abs().max()).item()
        check(rel < 2e-2 and int(logits.argmax()) == int(ref_logits.argmax()), f"{lab}: prefill logits vs HF",
              f"max rel {rel:.1e}")
        eng.reset()
        gen = list(eng.generate_ids(ids, GenParams(max_new_tokens=16, temperature=0)))
        same = next((i for i, (x, y) in enumerate(zip(gen, ref_gen)) if x != y), len(gen))
        info = f"first {same}/16 tokens identical"
        tie = False
        if same < len(gen):         # how close HF itself was between its token and lzllm's at the divergence
            with torch.no_grad():
                hq2 = copy.deepcopy(hf)
                hq2.load_state_dict(sq)
                lg = hq2(torch.tensor([ids + ref_gen[:same]], device=dev), logits_to_keep=1).logits[0, -1].float()
                del hq2
            gap = ((lg[ref_gen[same]] - lg[gen[same]]) / lg.abs().max()).item()
            tie = gap < 5e-3
            info += f"; HF's margin over lzllm's token there {gap:.1e} of max |logit|"
        check(same >= 8 or tie, f"{lab}: greedy decode vs HF", info)
        del eng
        torch.cuda.empty_cache()

shutil.rmtree(tmp)
shutil.rmtree(home)
print("-> all passed" if not fails else f"-> {len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)

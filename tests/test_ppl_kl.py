"""Long-text quality check: perplexity and next-token KL divergence of lzllm (default settings) vs HF BF16.

usage: test_ppl_kl.py <compressed model name> <hf source dir> --text FILE [--tokens 2048] [--prefix 256]
                      [--gpus 0,1] [--out result.json]

The question: the default FUSED_MAX_M=8 (fused decode kernels for <= 8 tokens) and the recurrent decode
of the linear-attention state are not bit-identical to HF (README, "HF との不一致" (1)-(3)). Do these last-bit
differences cost quality over thousands of tokens? Reference for "harmless": (2), the difference that
running the very same HF model on the other GPU architecture already makes.

  lzllm : the engine as the user runs it (default env, the plan for --gpus). It prefills the first
          --prefix tokens, then decodes the rest one token at a time with teacher forcing (eng.step,
          the generation path: M=1 fused kernels, recurrent DeltaNet state, KV cache). Logits of every
          position from prefix-1 on are kept (bf16 = what lm_head returns, so lossless).
  HF-A  : transformers BF16 on the first GPU of --gpus (the reference), the whole sequence at once
  HF-B  : the same on the second GPU ((2): GPU architecture only; skipped with a single GPU)

Qwen3.5-MoE does not fit in RAM as a full HF model: it runs one decoder layer at a time (as in
test_qwen35_real.py). Dense models load AutoModelForCausalLM on each GPU in turn.

Reported over the scored positions: PPL of each, mean / p99 / max KL(HF-A || x) (nats), and top-1
agreement with HF-A. Exit code 0 when lzllm's mean KL is within 3x of HF-B's (or < 1e-4 nats) and
|PPL(lzllm) - PPL(HF-A)| is within 3x of |PPL(HF-B) - PPL(HF-A)| (or < 0.1% of PPL(HF-A)).
Run it under a memory cap (systemd-run --user --scope -p MemoryMax=18G ...).
Text used for the README table: wikitext-2-raw-v1 test (Salesforce/wikitext on the HF hub), joined.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("src")
ap.add_argument("--text", required=True, action="append")
ap.add_argument("--tokens", type=int, default=2048)
ap.add_argument("--prefix", type=int, default=256)
ap.add_argument("--gpus", default="0,1")
ap.add_argument("--out")
a = ap.parse_args()

from lzllm.engine import Engine
from lzllm.gpu import list_gpus, move
from lzllm.placement import make_plan
from lzllm.qwen35 import is_qwen35
from lzllm.store import list_compressed

cm = next(m for m in list_compressed() if m.name == a.model)
order = [int(x) for x in a.gpus.split(",")]
gs = sorted([g for g in list_gpus() if g.index in order], key=lambda g: order.index(g.index))
N, P = a.tokens, a.prefix
assert 1 <= P < N

# ------------------------------------------------------------------ 1. lzllm (default settings)
plan = make_plan(cm, gs, N + 16)
print("plan:", plan.message)
for row in plan.summary():
    print("  ", *row)
t0 = time.time()
eng = Engine(cm, plan)
print(f"loaded in {time.time() - t0:.0f} s")
text = "".join(Path(t).read_text() for t in a.text)
ids = eng.tok(text, add_special_tokens=False)["input_ids"][:N]
assert len(ids) == N, f"text too short: {len(ids)} tokens"
targets = torch.tensor(ids[P:])                          # scored: predictions of ids[P:], from positions P-1 .. N-2
rows = []
t0 = time.time()
with torch.inference_mode():
    lg = eng.prefill(ids[:P], 0)
    rows.append(lg.to(torch.bfloat16).cpu())
    for j in range(P, N - 1):
        lg = eng.step(ids[j], j)
        rows.append(lg.to(torch.bfloat16).cpu())
        if (j - P) % 256 == 0:
            print(f"\rlzllm decode {j - P + 1}/{N - 1 - P}", end="", flush=True)
dt = time.time() - t0
print(f"\rlzllm: prefill {P} + teacher-forced decode {N - 1 - P} tokens in {dt:.0f} s")
lz = torch.stack(rows)
assert lz.shape[0] == N - P
vocab = lz.shape[1]
ldev = [str(d) for d in eng.layer_dev]
del eng, rows
torch.cuda.empty_cache()

# ------------------------------------------------------------------ 2. HF on each GPU
devs = [f"cuda:{i}" for i in order]
seq = torch.tensor([ids[:N - 1]])


def hf_dense(dev: str) -> torch.Tensor:
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(a.src, dtype=torch.bfloat16).to(dev).eval()
    with torch.inference_mode():
        h = m.model(seq.to(dev)).last_hidden_state[0, P - 1:]
        out = torch.cat([m.lm_head(h[i: i + 256]).cpu() for i in range(0, h.shape[0], 256)])
    del m
    torch.cuda.empty_cache()
    return out


def hf_qwen35(devs: list[str]) -> list[torch.Tensor]:
    """One decoder layer at a time, the whole sequence, on every device of devs (weights read once)."""
    from safetensors import safe_open
    from lzllm.qwen35 import _solve_unit_lower
    _trsm = torch.linalg.solve_triangular
    torch.linalg.solve_triangular = lambda A, B, upper, unitriangular=False, **k: (
        _solve_unit_lower(A, B) if (not upper and unitriangular and not k) else _trsm(A, B, upper=upper, unitriangular=unitriangular, **k))
    from transformers import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (Qwen3_5MoeDecoderLayer, Qwen3_5MoeRMSNorm,
                                                                        Qwen3_5MoeTextRotaryEmbedding)
    src = Path(a.src)
    tcfg = Qwen3_5MoeTextConfig(**json.loads((src / "config.json").read_text())["text_config"])
    tcfg._attn_implementation = "sdpa"
    tcfg._experts_implementation = "eager"
    wmap = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    H = {}

    def tensor(n):
        f = H.get(wmap[n]) or H.setdefault(wmap[n], safe_open(str(src / wmap[n]), framework="pt"))
        return f.get_tensor(n)
    pre_ = "model.language_model."
    emb = tensor(pre_ + "embed_tokens.weight")
    xs, pes, poss = {}, {}, {}
    with torch.inference_mode():
        for d in devs:
            xs[d] = F.embedding(seq.to(d), emb.to(d))
            poss[d] = torch.arange(seq.shape[1], device=d)[None]
            pes[d] = Qwen3_5MoeTextRotaryEmbedding(tcfg).to(d)(xs[d], poss[d][None].expand(3, 1, -1))
        del emb
        for i in range(tcfg.num_hidden_layers):
            pre = f"{pre_}layers.{i}."
            sd = {k[len(pre):]: tensor(k) for k in wmap if k.startswith(pre)}
            for d in devs:
                with torch.device("meta"):
                    layer = Qwen3_5MoeDecoderLayer(tcfg, i)
                layer = layer.to_empty(device=d).to(torch.bfloat16)
                layer.load_state_dict(sd, strict=True)
                layer.eval()
                xs[d] = layer(xs[d], position_embeddings=pes[d], attention_mask=None, position_ids=poss[d])
                del layer
            del sd
            H.clear()       # open handles keep host memory resident (see lzllm.qwen35._Files)
            print(f"\rHF layer {i + 1}/{tcfg.num_hidden_layers}", end="", flush=True)
        print()
        nw, lmw = tensor(pre_ + "norm.weight"), tensor("lm_head.weight")
        outs = []
        for d in devs:
            norm = Qwen3_5MoeRMSNorm(tcfg.hidden_size, eps=tcfg.rms_norm_eps).to(d)
            norm.weight.data = nw.to(d)
            lm = lmw.to(d)
            h = norm(xs[d][0, P - 1:])
            outs.append(torch.cat([F.linear(h[i: i + 256], lm).cpu() for i in range(0, h.shape[0], 256)]))
            del lm, h
            xs[d] = None
            torch.cuda.empty_cache()
    return outs


t0 = time.time()
if is_qwen35(cm.config):
    hf = hf_qwen35(devs)
else:
    hf = [hf_dense(d) for d in devs]
print(f"HF on {', '.join(devs)} in {time.time() - t0:.0f} s")
assert all(h.shape == lz.shape for h in hf), (lz.shape, [h.shape for h in hf])

# ------------------------------------------------------------------ 3. compare (on the first GPU, fp32)
cdev = devs[0]


def stats(x: torch.Tensor, ref: torch.Tensor) -> dict:
    nll, kl, top = [], [], []
    for i in range(0, x.shape[0], 128):
        lx = F.log_softmax(x[i: i + 128].to(cdev).float(), -1)
        lr = F.log_softmax(ref[i: i + 128].to(cdev).float(), -1)
        t = targets[i: i + 128].to(cdev)
        nll.append(-lx.gather(1, t[:, None])[:, 0].cpu())
        kl.append((lr.exp() * (lr - lx)).sum(-1).clamp(min=0).cpu())
        top.append((lx.argmax(-1) == lr.argmax(-1)).cpu())
    nll, kl, top = torch.cat(nll), torch.cat(kl), torch.cat(top)
    return {"ppl": math.exp(nll.double().mean().item()), "kl_mean": kl.double().mean().item(),
            "kl_p99": kl.quantile(0.99).item(), "kl_max": kl.max().item(), "top1_agree": top.float().mean().item(),
            "bit_equal_logits": (x == ref).float().mean().item()}


ref = hf[0]
res = {"model": a.model, "tokens": N, "prefix": P, "scored": N - P, "plan": plan.message, "layer_devices": sorted(set(ldev)),
       "hf_ref": devs[0], "texts": a.text}
res["hf_a"] = stats(ref, ref)
res["lzllm"] = stats(lz, ref)
if len(hf) > 1:
    res["hf_b"] = stats(hf[1], ref)
    res["lzllm_vs_hf_b"] = stats(lz, hf[1])
print(f"\n{N - P} scored positions (prefix {P}), reference HF on {devs[0]}")
print(f"{'':16} {'PPL':>9} {'KL mean':>10} {'KL p99':>10} {'KL max':>10} {'top-1':>8} {'bit-eq':>8}")
for k, lab in (("hf_a", f"HF {devs[0]}"), ("hf_b", f"HF {devs[-1]}"), ("lzllm", "lzllm default"),
               ("lzllm_vs_hf_b", f"lzllm vs {devs[-1]}")):
    if k in res:
        s = res[k]
        print(f"{lab:16} {s['ppl']:9.4f} {s['kl_mean']:10.2e} {s['kl_p99']:10.2e} {s['kl_max']:10.2e} "
              f"{s['top1_agree'] * 100:7.2f}% {s['bit_equal_logits'] * 100:7.2f}%")
if a.out:
    Path(a.out).write_text(json.dumps(res, indent=1))
ok = True
if "hf_b" in res:
    b, z = res["hf_b"], res["lzllm"]
    ok_kl = z["kl_mean"] <= max(3 * b["kl_mean"], 1e-4)
    dp_b, dp_z = abs(b["ppl"] - res["hf_a"]["ppl"]), abs(z["ppl"] - res["hf_a"]["ppl"])
    ok_ppl = dp_z <= max(3 * dp_b, 1e-3 * res["hf_a"]["ppl"])
    print(f"KL within 3x of the GPU-only difference: {ok_kl};  PPL gap {dp_z:.4f} vs GPU-only {dp_b:.4f}: {ok_ppl}")
    ok = ok_kl and ok_ppl
print("-> passed" if ok else "-> FAILED")
raise SystemExit(0 if ok else 1)

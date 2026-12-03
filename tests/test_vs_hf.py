"""Compare lzllm engine (compressed, lossless) against HF transformers BF16 on the same GPU.
usage: test_vs_hf.py <compressed model name> <hf source dir> [gpu]

The HF model is loaded first and the engine is planned with host offload allowed, so lowering
LZLLM_GPU_MEM_FRACTION also checks the offloaded path (the plan is printed)."""
import sys
import torch
from transformers import AutoModelForCausalLM
from lzllm.engine import Engine, GenParams
from lzllm.gpu import list_gpus
from lzllm.placement import make_plan
from lzllm.store import list_compressed

name, src = sys.argv[1], sys.argv[2]
gi = int(sys.argv[3]) if len(sys.argv) > 3 else 0
cm = next(m for m in list_compressed() if m.name == name)
hf = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16).to(f"cuda:{gi}").eval()
plan = make_plan(cm, [g for g in list_gpus() if g.index == gi], 2048, True)   # after HF: plan within what is left
print(f"plan: {plan.message}")
if not plan.fits:
    raise SystemExit("does not fit even with host offload")
eng = Engine(cm, plan)
msgs = [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]
ids = eng.chat_ids(msgs)
with torch.inference_mode():
    ref = hf(torch.tensor([ids], device=f"cuda:{gi}")).logits[0, -1].float()
    ours = eng.prefill(ids, 0)
    eng.tokens = list(ids)
rel = ((ours - ref).abs().max() / ref.abs().max()).item()
print(f"prefill last-token logits: max rel diff {rel:.2e}, argmax ours {int(ours.argmax())} ref {int(ref.argmax())}, "
      f"top-5 overlap {len(set(ours.topk(5).indices.tolist()) & set(ref.topk(5).indices.tolist()))}/5")
# greedy continuation, 32 tokens
eng.reset()
out = "".join(eng.generate(ids, GenParams(max_new_tokens=32, temperature=0)))
with torch.inference_mode():
    g = hf.generate(torch.tensor([ids], device=f"cuda:{gi}"), max_new_tokens=32, do_sample=False,
                    repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)
ref_txt = eng.tok.decode(g[0, len(ids):], skip_special_tokens=True)
ta, tb = eng.tok.encode(out), eng.tok.encode(ref_txt)
same = next((i for i, (a, b) in enumerate(zip(ta, tb)) if a != b), min(len(ta), len(tb)))
print("ours:", out.replace("\n", " "))
print("hf  :", ref_txt.replace("\n", " "))
print("identical greedy text" if out == ref_txt else f"greedy texts differ (common prefix {same} tokens)")

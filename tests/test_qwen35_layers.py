"""Qwen3.5-MoE: the first N decoder layers of lzllm vs HF Qwen3_5MoeDecoderLayer, one GPU, same input per layer.

usage: LZLLM_FUSED_MAX_M=0 test_qwen35_layers.py <compressed model name> <hf source dir> [N=1]

Loads only the first N layers (the config is cut to N layers), on cuda:0, so it takes about a minute
instead of the ~10 of test_qwen35_real.py. Each HF layer gets lzllm's input for that layer, so a
difference shows in the layer that causes it and does not carry over. Exit code 1 unless every layer is
bit-exact. Bit-exact needs LZLLM_FUSED_MAX_M=0 (see test_qwen35_real.py).
"""
import sys, json, copy, torch
from pathlib import Path
from safetensors import safe_open
model, src, NL = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1
from lzllm.engine import Engine
from lzllm.gpu import list_gpus
from lzllm.placement import make_plan
from lzllm.store import list_compressed
from lzllm import qlinear
cm = next(m for m in list_compressed() if m.name == model)
cfg = copy.deepcopy(cm.config); t = cfg.get("text_config", cfg)
t["num_hidden_layers"] = NL; t["layer_types"] = t["layer_types"][:NL]
from lzllm.store import CompressedModel
class _CM(CompressedModel):
    config = property(lambda self: cfg)
cm.__class__ = _CM
g0 = [g for g in list_gpus() if g.index == 0]
eng = Engine(cm, make_plan(cm, g0, 512))
ids = eng.chat_ids([{"role": "user", "content": "富士山について、高さと最後の噴火を含めて3文で説明してください。"}])
ours = [h.cpu() for h in eng.hidden_after(ids, NL)]
# HF
from transformers import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDecoderLayer, Qwen3_5MoeTextRotaryEmbedding
full = json.loads((src / "config.json").read_text())
tc = Qwen3_5MoeTextConfig(**full["text_config"]); tc._attn_implementation = "sdpa"; tc._experts_implementation = "eager"
wmap = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
H = {}
def tensor(n):
    f = H.get(wmap[n]) or H.setdefault(wmap[n], safe_open(str(src / wmap[n]), framework="pt")); return f.get_tensor(n)
P = "model.language_model."; dev = "cuda:0"; bad = 0
with torch.inference_mode():
    x = ours[0].to(dev)[None]
    pos = torch.arange(len(ids), device=dev)[None]
    pe = Qwen3_5MoeTextRotaryEmbedding(tc).to(dev)(x, pos[None].expand(3, 1, -1))
    for i in range(NL):
        with torch.device("meta"): layer = Qwen3_5MoeDecoderLayer(tc, i)
        pre = f"{P}layers.{i}."
        layer = layer.to_empty(device=dev).to(torch.bfloat16)
        layer.load_state_dict({k[len(pre):]: tensor(k) for k in wmap if k.startswith(pre)}, strict=True); layer.eval()
        x = layer(x, position_embeddings=pe, attention_mask=None, position_ids=pos)
        a, b = ours[i + 1], x[0].cpu()
        print(f"{model[-8:]:>8} FUSED_MAX_M={qlinear.FUSED_MAX_M}  layer {i}: {(a == b).float().mean().item()*100:.3f}% bit-equal  max abs {(a.float()-b.float()).abs().max().item():.2e}", flush=True)
        bad += not torch.equal(a, b)
        x = ours[i + 1].to(dev)[None]          # next layer: same input on both sides
        del layer
print("-> all layers bit-exact" if not bad else f"-> {bad} layer(s) differ")
raise SystemExit(1 if bad else 0)

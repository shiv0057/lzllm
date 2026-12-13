"""Bit-exact decode + fused matmul accuracy for ZN4-RS / EH on every visible GPU (real weights)."""
import sys
from pathlib import Path
import torch
from safetensors import safe_open
from lzllm.kernels import LOSSLESS as FORMATS
from lzllm.qlinear import QLinear
from lzllm import gpu

src = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/lab/Documents/ai_fs/phase0/data/models/Qwen3-8B")
names = ["model.layers.1.mlp.gate_proj.weight", "model.layers.1.mlp.down_proj.weight", "model.layers.20.self_attn.k_proj.weight",
         "model.layers.20.self_attn.o_proj.weight"]
ws = {}
for p in sorted(src.glob("*.safetensors")):
    with safe_open(str(p), "pt") as f:
        for k in f.keys():
            if k in names: ws[k] = f.get_tensor(k)
gpu.init()
for dev in range(torch.cuda.device_count()):
    d = torch.device("cuda", dev)
    for name, w in ws.items():
        w = w.to(d)
        for fmt, mod in FORMATS.items():
            if not mod.supported(tuple(w.shape)): continue
            q = QLinear(fmt, tuple(w.shape), mod.encode(w))
            assert torch.equal(q.dense().view(torch.int16), w.view(torch.int16)), (dev, name, fmt)
            for m in (1, 2, 8, 16, 33):
                x = torch.randn(m, w.shape[1], dtype=torch.bfloat16, device=d)
                ref = x.float() @ w.float().t()
                y, yb = q(x), torch.nn.functional.linear(x, w)
                e, eb = [((v.float() - ref).abs().max() / ref.abs().max()).item() for v in (y, yb)]
                assert e < 2 * eb + 1e-3, (dev, name, fmt, m, e, eb)
            print(f"cuda:{dev} {torch.cuda.get_device_name(d):28s} {fmt:3s} {name:42s} ratio {w.numel()*2/q.nbytes():.3f} OK", flush=True)
print("ALL OK")

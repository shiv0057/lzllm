"""ZN4 16x256-tiled layout: decode / fused matmul identical to row-major, also after concat (uses Qwen3-8B-speed in $LZLLM_HOME)."""
import torch
from lzllm.kernels import zn4
from lzllm.store import list_compressed
cm = next(m for m in list_compressed() if m.name == "Qwen3-8B-speed")
for gi in range(torch.cuda.device_count()):
    d = f"cuda:{gi}"
    for name in ["model.layers.3.self_attn.o_proj.weight", "model.layers.3.mlp.down_proj.weight", "lm_head.weight"]:
        n, k = cm.tensor_meta(name)["shape"]
        p = cm.load_parts(name, d); t = zn4.tile(p, n, k)
        ref = zn4.decode(p, n, k, torch.empty(n * k, dtype=torch.bfloat16, device=d)).clone()
        dec = zn4.decode(t, n, k, torch.empty(n * k, dtype=torch.bfloat16, device=d))
        ok = torch.equal(ref, dec)
        res = []
        for m in (1, 2, 8):
            x = torch.randn(m, k, dtype=torch.bfloat16, device=d)
            res.append(torch.equal(zn4.matmul(x, p, n, k), zn4.matmul(x, t, n, k)))
        print(f"{d} {name:42s} decode tiled==row-major {ok}  matmul M=1/2/8 identical {res}")
    # merged + tiled
    ps = [zn4.tile(cm.load_parts(f"model.layers.0.self_attn.{x}_proj.weight", d), *cm.tensor_meta(f"model.layers.0.self_attn.{x}_proj.weight")["shape"]) for x in "qkv"]
    rs = [cm.load_parts(f"model.layers.0.self_attn.{x}_proj.weight", d) for x in "qkv"]
    a = zn4.decode(zn4.concat(ps), 6144, 4096, torch.empty(6144 * 4096, dtype=torch.bfloat16, device=d)).clone()
    b = zn4.decode(zn4.concat(rs), 6144, 4096, torch.empty(6144 * 4096, dtype=torch.bfloat16, device=d))
    print(f"{d} concat(tiled) decode == concat(row-major) {torch.equal(a, b)}")

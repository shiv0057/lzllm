"""Fused elementwise kernels vs the eager code in model.py, and ZN4 concat, on every GPU."""
import torch
import torch.nn.functional as F
from lzllm.kernels import ops, zn4
from lzllm.model import Config, Rope, rms_norm

cfg = Config("Qwen3ForCausalLM", 4096, 1, 32, 8, 128, 12288, 1e-6, 1e6, None, False, 1000, 4096, True)
torch.manual_seed(0)
for gi in range(torch.cuda.device_count()):
    d = torch.device(f"cuda:{gi}")
    bf = lambda *s, sc=1.0: (torch.randn(*s, device=d) * sc).to(torch.bfloat16)
    eq = lambda a, b: f"{(a == b).float().mean().item()*100:.3f}% bit-equal, max abs diff {(a.float()-b.float()).abs().max().item():.2e}"
    for T in (1, 7):
        x, r, w = bf(T, 4096), bf(T, 4096), bf(4096, sc=0.1) + 1
        h, xo = ops.rmsnorm(x, w, cfg.eps, residual=r)
        assert torch.equal(xo, x + r)
        print(f"cuda:{gi} T={T} rmsnorm+res : {eq(h, rms_norm(x + r, w, cfg.eps))}")
        qkv = bf(T, (32 + 16) * 128)
        qn, kn = bf(128, sc=0.1) + 1, bf(128, sc=0.1) + 1
        rope = Rope(cfg, 4096, d)
        kc, vc = torch.zeros(8, 4096, 128, dtype=torch.bfloat16, device=d), torch.zeros(8, 4096, 128, dtype=torch.bfloat16, device=d)
        pos0 = 100
        q = ops.qkv_rope(qkv, cfg, qn, kn, rope.cos, rope.sin, pos0, kc, vc)
        q_ref = qkv[:, :4096].view(T, 32, 128).transpose(0, 1)
        k_ref = qkv[:, 4096:5120].view(T, 8, 128).transpose(0, 1)
        v_ref = qkv[:, 5120:].view(T, 8, 128).transpose(0, 1)
        q_ref = rope.apply(rms_norm(q_ref, qn, cfg.eps), pos0)
        k_ref = rope.apply(rms_norm(k_ref, kn, cfg.eps), pos0)
        assert torch.equal(vc[:, pos0:pos0 + T], v_ref)
        print(f"cuda:{gi} T={T} qkv_rope q  : {eq(q, q_ref)}")
        print(f"cuda:{gi} T={T} qkv_rope k  : {eq(kc[:, pos0:pos0 + T], k_ref)}")
        gu = bf(T, 2 * 12288)
        print(f"cuda:{gi} T={T} silu_mul    : {eq(ops.silu_mul(gu), F.silu(gu[:, :12288]) * gu[:, 12288:])}")
    ws = [bf(n, 4096, sc=0.02) for n in (4096, 1024, 1024)]
    m = zn4.concat([zn4.encode(w) for w in ws])
    out = torch.empty(6144 * 4096, dtype=torch.bfloat16, device=d)
    assert torch.equal(zn4.decode(m, 6144, 4096, out), torch.cat(ws)), "concat decode"
    print(f"cuda:{gi} zn4 concat: lossless")
print("OK")

"""Fused Gated DeltaNet decode step (lzllm/kernels/deltanet.py) vs the PyTorch reference (qwen35.Layer35.deltanet).

usage: test_deltanet_kernel.py [--gpu 0]

Qwen3.5 / Ornith dimensions (16 key heads, 32 value heads, 128 dims, conv 4), random weights; a 64-token prefill
(chunked reference) then 64 decode steps through both paths from the same state. Checked every step: the output,
the recurrent state and the conv state (the conv state must be identical: it is a copy).
"""
import argparse
import os
import torch

ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0)
a = ap.parse_args()
from lzllm import qwen35                       # noqa: E402
from lzllm.kernels import deltanet as dn       # noqa: E402

dev = f"cuda:{a.gpu}"
torch.manual_seed(0)
c = qwen35.Config35.__new__(qwen35.Config35)
for k, v in dict(lk_heads=16, lv_heads=32, lk_dim=128, lv_dim=128, conv_k=4, eps=1e-6).items():
    object.__setattr__(c, k, v)
H = 2048
bf = torch.bfloat16
lin = lambda n, k: (lambda x, W=(torch.randn(n, k, device=dev) * k ** -0.5).to(bf): torch.nn.functional.linear(x, W))
conv_dim = 2 * 16 * 128 + 32 * 128
w = {"qkv": lin(conv_dim, H), "z": lin(32 * 128, H), "b": lin(32, H), "a": lin(32, H),
     "out": lambda x: x,          # compare before out_proj
     "conv": (torch.randn(conv_dim, 1, 4, device=dev) * 0.5).to(bf),
     "A_log": torch.randn(32, device=dev).to(bf), "dt_bias": torch.randn(32, device=dev).to(bf),
     "norm": (1 + 0.1 * torch.randn(128, device=dev)).to(bf)}
layer = qwen35.Layer35.__new__(qwen35.Layer35)
layer.cfg, layer.w = c, w
fails = []
def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        fails.append(what)
for act in ("silu", "sigmoid"):          # output gate: Qwen3.5-MoE SiLU, Qwen4-MoE sigmoid (SPEC_30)
    object.__setattr__(c, "gate_act", act)
    print(f"gate {act}")
    st = [torch.zeros(conv_dim, 3, dtype=bf, device=dev), torch.zeros(32, 128, 128, device=dev)]
    layer.deltanet(torch.randn(64, H, device=dev).to(bf), st)
    ref_st = [st[0].clone(), st[1].clone()]
    worst_o = worst_s = 0.0
    conv_same = True
    eq = []
    for t in range(64):
        x = torch.randn(1, H, device=dev).to(bf)
        dn.ENABLED = False
        yr = layer.deltanet(x, ref_st)
        dn.ENABLED = True
        yf = layer.deltanet(x, st)
        worst_o = max(worst_o, ((yf.float() - yr.float()).abs().max() / yr.float().abs().max()).item())
        worst_s = max(worst_s, ((st[1] - ref_st[1]).abs().max() / ref_st[1].abs().max()).item())
        conv_same &= torch.equal(st[0], ref_st[0])
        eq.append((yf == yr).float().mean().item())
    check(conv_same, "conv state identical to the reference at every step")
    check(worst_s < 1e-4, f"recurrent state: max rel difference {worst_s:.1e} over 64 steps (< 1e-4)")
    check(worst_o < 2e-2, f"output: max rel difference {worst_o:.1e} (< 2e-2: one bf16 ulp is 7.8e-3), "
                          f"{sum(eq) / len(eq) * 100:.1f}% of the values bit-equal")
print("-> all passed" if not fails else f"-> FAILED: {fails}")
raise SystemExit(1 if fails else 0)

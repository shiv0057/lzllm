"""DeltaNet chunk systems on gfx12: the blocked unit-lower inverse (lzllm/qwen35._unit_lower_inverse,
spec/SPEC_37_deltanet_inverse.md) against a float64 solve, at trsm's accuracy, also where the earlier doubling
inverse (I - N)(I + N^2)..(I + N^32) failed: similar keys with slow decay make N^p ~1e17 while (I + N)^-1 stays
O(1); its fp32 cancellation gave relative errors ~1e9 and NaN logits in Qwen4-35B-A3B prefill from ~250 tokens.

usage: python tests/test_dn_inverse.py [device]    (default cuda:0; cpu works too)

  * inverse: rel. error vs float64 within max(4x trsm's, 1e-6) (fp32 rounding), for random keys and for similar keys / slow decay,
    chunk 16 / 32 / 64 / 128, batched; the diagonal and upper triangle of the input are not read
  * delta_rule_chunk with the inverse forced on equals the trsm path to fp32 rounding on a 300-token
    similar-key sequence (output and state finite)
"""
import sys

import torch
import torch.nn.functional as F

from lzllm import qwen35
from lzllm.qwen35 import _unit_lower_inverse, delta_rule_chunk

dev = sys.argv[1] if len(sys.argv) > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)
fails = []


def check(ok, name, info=""):
    print(f"[{'OK' if ok else 'FAIL'}] {name}  {info}")
    if not ok:
        fails.append(name)


def systems(c, similar, H=(4, 6)):
    """ut as delta_rule_chunk builds it: (k_beta k^T) * decay, plus junk on and above the diagonal."""
    if similar:
        base = torch.randn(128)
        k = F.normalize(base + 0.1 * torch.randn(*H, c, 128), dim=-1)
        beta = torch.full((*H, c), 0.95)
        cg = torch.full((*H, c), -1e-3).cumsum(-1)
    else:
        k = F.normalize(torch.randn(*H, c, 128), dim=-1)
        beta = torch.rand(*H, c)
        cg = (-torch.rand(*H, c)).cumsum(-1)
    pair = (cg[..., :, None] - cg[..., None, :]).tril().exp().tril()
    ut = ((k * beta[..., None]) @ k.transpose(-1, -2)) * pair
    return (ut + torch.randn(*H, c, c).triu()).to(dev)


for c in (16, 32, 64, 128):
    for similar in (False, True):
        ut = systems(c, similar)
        eye = torch.eye(c, device=dev).expand_as(ut)
        ref = torch.linalg.solve_triangular(ut.double().cpu(), eye.double().cpu(), upper=False, unitriangular=True)
        trs = torch.linalg.solve_triangular(ut, eye, upper=False, unitriangular=True).double().cpu()
        inv = _unit_lower_inverse(ut).double().cpu()
        scale = ref.abs().max()
        e_inv, e_trs = float((inv - ref).abs().max() / scale), float((trs - ref).abs().max() / scale)
        check(e_inv <= max(4 * e_trs, 1e-6), f"inverse c={c} {'similar keys, slow decay' if similar else 'random keys'}",
              f"rel err {e_inv:.2e} (trsm {e_trs:.2e})")

# the whole chunked delta rule, inverse forced on vs trsm
H, T, dk, dv = 4, 300, 128, 128
base = torch.randn(dk)
k = F.normalize(base + 0.1 * torch.randn(H, T, dk), dim=-1).to(dev)
q = F.normalize(torch.randn(H, T, dk), dim=-1).to(dev)
v = torch.randn(H, T, dv, device=dev)
g = torch.full((H, T), -1e-3, device=dev)
beta = torch.full((H, T), 0.95, device=dev)
s0 = torch.zeros(H, dk, dv, device=dev)
use = qwen35._use_inverse
try:
    qwen35._use_inverse = lambda x: False
    o_t, s_t = delta_rule_chunk(q, k, v, g, beta, s0)
    qwen35._use_inverse = lambda x: True
    o_i, s_i = delta_rule_chunk(q, k, v, g, beta, s0)
finally:
    qwen35._use_inverse = use
rel = lambda a, b: float((a - b).abs().max() / b.abs().max())
check(bool(torch.isfinite(o_i).all() and torch.isfinite(s_i).all()) and rel(o_i, o_t) < 1e-4 and rel(s_i, s_t) < 1e-4,
      "delta_rule_chunk: inverse path = trsm path (similar keys, slow decay, 300 tokens)",
      f"out rel {rel(o_i, o_t):.2e}, state rel {rel(s_i, s_t):.2e}")

print("-> all passed" if not fails else f"-> {len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)

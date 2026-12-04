"""EH compact lane lengths (uint8 slen + int16 sbase, spec/SPEC_20_moe_compression.md) vs the old int16 layout.

The two layouts differ only in how the lane lengths are stored, so decode must give the original BF16 and
GEMV / tl.dot / grouped GEMV must give bit-identical outputs in both. Also checks the fallback (a row whose
lanes differ by more than 255 bits keeps the int16 layout) and the size saving.

usage: test_eh_compact.py [gpu]"""
import sys

import torch

from lzllm.kernels import eh

dev = f"cuda:{sys.argv[1] if len(sys.argv) > 1 else 0}"
torch.manual_seed(0)
fails = 0


def enc(w, compact):
    eh.COMPACT = compact
    p = eh.encode(w)
    p["_rowbase"] = bool(p["rbase"].any())
    return p


def nbytes(p):
    return sum(t.numel() * t.element_size() for t in p.values() if isinstance(t, torch.Tensor))


def ok(tag, cond):
    global fails
    fails += not cond
    print(f"{'ok  ' if cond else 'FAIL'} {tag}")


for (n, k) in ((2048, 768), (1536, 2048), (64, 256), (256, 4096)):
    w = (torch.randn(n, k) * 0.02).to(torch.bfloat16).to(dev)
    new, old = enc(w, True), enc(w, False)
    ok(f"[{n}x{k}] compact layout chosen (slen {new['slen'].dtype}, sbase {'sbase' in new})",
       new["slen"].dtype == torch.uint8 and "sbase" in new and "sbase" not in old)
    out = torch.empty(n, k, dtype=torch.bfloat16, device=dev)
    ok(f"[{n}x{k}] decode == original", torch.equal(eh.decode(new, n, k, out.clone()), w))
    for m in (1, 3):
        x = torch.randn(m, k, device=dev).to(torch.bfloat16)
        ok(f"[{n}x{k}] matmul M={m} new == old", torch.equal(eh.matmul(x, new, n, k), eh.matmul(x, old, n, k)))
    E = 6
    ws = [(torch.randn(n, k) * (0.02 if e % 2 else 1.0)).to(torch.bfloat16).to(dev) for e in range(E)]
    sn, so = eh.concat([enc(v, True) for v in ws]), eh.concat([enc(v, False) for v in ws])
    gi = torch.tensor([4, 0, 2, 2, 5], device=dev)
    x = torch.randn(1, k, device=dev).to(torch.bfloat16)
    ok(f"[{n}x{k}] grouped GEMV new == old", torch.equal(eh.grouped_gemv(x, sn, gi, n, k), eh.grouped_gemv(x, so, gi, n, k)))
    print(f"     size {nbytes(old)} -> {nbytes(new)} B ({(1 - nbytes(new) / nbytes(old)) * 100:.1f}% smaller)")

# fallback: one row with very different lanes (lane 0 all rare exponents, the rest one common exponent)
n, k = 16, 8192
w = torch.full((n, k), 0.01).to(torch.bfloat16)
w[:, ::32] = torch.tensor([1e-30, 1e30, 3e-20, 5e15]).repeat(k // 32 // 4).to(torch.bfloat16)
w = w.to(dev)
p = enc(w, True)
ok(f"spread > 255 keeps int16 lane lengths (slen {p['slen'].dtype})", p["slen"].dtype == torch.int16 and "sbase" not in p)
ok("fallback decode == original", torch.equal(eh.decode(p, n, k, torch.empty(n, k, dtype=torch.bfloat16, device=dev)), w))
eh.COMPACT = True
print("-> all passed" if not fails else f"-> {fails} FAILED")

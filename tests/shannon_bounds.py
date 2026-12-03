"""Shannon bounds for BF16 weights (bits / weight), whole checkpoint, vs. ZN4-RS and EH actual sizes."""
import json, sys, torch
from collections import defaultdict
from pathlib import Path
from safetensors import safe_open
from lzllm.kernels import eh, zn4
from lzllm.compress import _is_linear
src = Path(sys.argv[1]); man = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
d = "cuda:0"
def H(counts):            # total bits of an order-0 code with these counts
    c = counts[counts > 0].double(); n = c.sum()
    return float(-(c * torch.log2(c / n)).sum())
def Hrows(keys, nb):      # sum over rows of order-0 bits within each row; keys [N, K] int64 in [0, nb)
    N = keys.shape[0]; tot = 0.0
    for r in range(0, N, 1024):
        k = keys[r:r+1024]; n = k.shape[0]
        h = torch.zeros(n * nb, dtype=torch.int32, device=d)
        h.scatter_add_(0, (k.long() + torch.arange(n, device=d)[:, None] * nb).reshape(-1), torch.ones(k.numel(), dtype=torch.int32, device=d))
        h = h.view(n, nb).double(); s = h.sum(1, keepdim=True)
        tot += float(-(h * torch.log2(torch.where(h > 0, h / s, torch.ones_like(h)))).sum())
    return tot
def Hcond(a, b, nb):      # bits of b given context a (order-0 per context) = H(a,b) - H(a)
    j = torch.bincount((a.long() * nb + b).reshape(-1), minlength=nb * nb)
    return H(j) - H(torch.bincount(a.reshape(-1), minlength=nb))
acc = {g: defaultdict(float) for g in ("linear", "all")}
for p in sorted(src.glob("*.safetensors")):
    with safe_open(str(p), "pt") as f:
        for name in f.keys():
            t = f.get_tensor(name)
            if t.dtype != torch.bfloat16 or t.dim() != 2: 
                for g in ("all",): acc[g]["n"] += t.numel(); acc[g]["raw16"] += t.numel() * t.element_size() * 8
                for g in ("all",):
                    for kk in ("h_exp0", "h_u0", "h_rowexp", "h_ctx", "zn4", "eh", "best"): acc[g][kk] += t.numel() * t.element_size() * 8
                continue
            w = t.clone().to(d); n = w.numel()
            u = w.view(torch.int16).to(torch.int32) & 0xFFFF
            e, sm = (u >> 7) & 0xFF, ((u >> 8) & 0x80) | (u & 0x7F)
            r = {}
            r["h_exp0"] = H(torch.bincount(e.reshape(-1), minlength=256)) + 8 * n                   # exp order-0, sign+mantissa raw
            r["h_u0"] = H(torch.bincount(u.reshape(-1), minlength=65536))                           # whole 16-bit symbol, order-0
            r["h_sm0"] = H(torch.bincount(sm.reshape(-1), minlength=256))
            r["h_rowexp"] = Hrows(e, 256) + 8 * n                                                # exp per-row adaptive (tables free)
            r["h_ctx"] = Hcond(e[:, :-1], e[:, 1:], 256) + H(torch.bincount(e[:, 0], minlength=256)) + 8 * n   # exp | left neighbour
            r["h_ctx_up"] = Hcond(e[:-1], e[1:], 256) + H(torch.bincount(e[0], minlength=256)) + 8 * n            # exp | row above
            r["h_u_ctx"] = Hcond(e[:, :-1], u[:, 1:], 65536) if False else 0
            lin = _is_linear(name, tuple(t.shape), t.dtype)
            r["zn4"] = 8 * (man["tensors"][name]["nbytes"] if man and man["tensors"][name]["fmt"] == "zn4" else
                            (sum(v.numel() * v.element_size() for v in zn4.encode(w).values()) if zn4.supported(tuple(t.shape)) else 2 * n))
            r["eh"] = 8 * (eh.plan(w)[1] if eh.supported(tuple(t.shape)) else 2 * n)
            r["best"] = min(r["h_exp0"], r["h_u0"], r["h_rowexp"], r["h_ctx"], r["h_ctx_up"])
            for g in (["linear", "all"] if lin else ["all"]):
                acc[g]["n"] += n; acc[g]["raw16"] += 16 * n
                for kk, v in r.items(): acc[g][kk] += v
            del w, u, e, sm
for g, a in acc.items():
    n = a["n"]; print(f"--- {g}: {n/1e9:.2f} G weights")
    for kk, lab in [("raw16", "BF16"), ("h_exp0", "限界A: 指数 order-0 (テンソル単位) + 符号/仮数 8bit"),
                    ("h_rowexp", "限界B: 指数 order-0 (行単位, 表のコスト0) + 8bit"), ("h_ctx", "限界C: 指数 | 左隣の指数 + 8bit"),
                    ("h_ctx_up", "限界D: 指数 | 上の行の同じ列 + 8bit"), ("h_u0", "限界E: 16bit 全体 order-0 (仮数と指数の相関込み)"),
                    ("zn4", "実装: ZN4-RS"), ("eh", "実装: EH v2")]:
        print(f"  {lab:48s} {a[kk]/n:6.3f} bit/w  {a['raw16']/a[kk]:.4f}x")
    print(f"  sign+mantissa byte order-0 entropy: {a['h_sm0']/n:.4f} bit (of 8)")

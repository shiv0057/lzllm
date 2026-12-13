"""`lzllm selftest`: hardware check without any model files (synthetic weights), and `lzllm tune`.

selftest, per GPU:
  * ZN4-RS / EH: encode -> decode bit-exact (row-major, tiled, concatenated), fused matmul for 1 / 2 / 8 / 33
    tokens within BF16-GEMM error
  * fused elementwise kernels (RMSNorm+residual, RoPE+KV write, QK-norm+RoPE+KV write, SiLU*mul)
    matching eager PyTorch (bit-identical where no fp32 reduction is involved), SDPA with GQA
  * a short GEMV bandwidth figure
tune, per GPU: sweeps launch configurations of the fused kernels and stores the best per GPU model in
$LZLLM_HOME/tuning.json (see kernels/tuning.py).
"""
from __future__ import annotations

import itertools
import statistics
import time

import torch
import torch.nn.functional as F


def _weights(n: int, k: int, device, seed: int = 0) -> torch.Tensor:
    """Weight-like BF16 matrix: per-row scales, plus rare outliers / tiny values / zeros (ZN4 escapes)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.randn(n, k, generator=g) * (0.02 * torch.exp(0.3 * torch.randn(n, 1, generator=g)))
    m = torch.rand(n, k, generator=g)
    w = torch.where(m < 1e-4, w * 1e4, w)
    w = torch.where((m > 1e-4) & (m < 2e-4), w * 1e-12, w)
    w = torch.where((m > 2e-4) & (m < 3e-4), torch.zeros_like(w), w)
    return w.to(torch.bfloat16).to(device)


def _rel(a: torch.Tensor, ref: torch.Tensor) -> float:
    return float((a.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-30))


class _Report:
    def __init__(self):
        self.fails = 0

    def check(self, ok: bool, what: str, detail: str = "") -> None:
        self.fails += not ok
        print(f"  [{'OK' if ok else 'FAIL'}] {what}{('  ' + detail) if detail else ''}", flush=True)


def _formats(dev, r: _Report) -> None:
    from .kernels import eh, zn4
    for n, k in ((2048, 4096), (512, 12288), (1024, 1536)):
        w = _weights(n, k, dev, seed=n + k)
        x_all = torch.randn(33, k, device=dev).to(torch.bfloat16)
        variants = {}
        if zn4.supported((n, k)):
            p = zn4.encode(w)
            variants["zn4"] = p
            variants["zn4/tiled"] = zn4.tile(p, n, k)
        if eh.supported((n, k)):
            variants["eh"] = eh.encode(w)
        for name, p in variants.items():
            mod = eh if name == "eh" else zn4
            nb = sum(v.numel() * v.element_size() for kk, v in p.items() if not kk.startswith("_") and torch.is_tensor(v))
            dec = mod.decode(p, n, k, torch.empty(n * k, dtype=torch.bfloat16, device=dev))
            r.check(torch.equal(dec, w), f"{name:9s} {n}x{k} decode bit-exact", f"ratio {n * k * 2 / nb:.3f}x")
            for m in (1, 2, 8, 16, 33):
                x = x_all[:m]
                ref = x.float() @ w.float().T
                base = _rel(F.linear(x, w), ref)
                if m <= 16:
                    y = mod.matmul(x, p, n, k)
                else:
                    y = F.linear(x, mod.decode(p, n, k, torch.empty(n * k, dtype=torch.bfloat16, device=dev)))
                e = _rel(y, ref)
                r.check(e <= 2 * base + 1e-3, f"{name:9s} {n}x{k} matmul M={m:<2d}", f"rel err {e:.1e} (BF16 GEMM {base:.1e})")
        if zn4.supported((n, k)):
            w2 = _weights(n // 2, k, dev, seed=7)
            for tiled in (False, True):
                ps = [zn4.encode(w), zn4.encode(w2)]
                if tiled:
                    ps = [zn4.tile(ps[0], n, k), zn4.tile(ps[1], n // 2, k)]
                c = zn4.concat(ps)
                dec = zn4.decode(c, n + n // 2, k, torch.empty((n + n // 2) * k, dtype=torch.bfloat16, device=dev))
                r.check(torch.equal(dec, torch.cat([w, w2])), f"zn4 concat{' tiled' if tiled else ''} {n}+{n // 2}x{k} lossless")


def _ops(dev, r: _Report) -> None:
    from .kernels import ops
    from .model import Config, Rope, rms_norm
    cfg = Config("Qwen3ForCausalLM", 4096, 1, 32, 8, 128, 12288, 1e-6, 1e6, None, False, 1000, 4096, True)
    gen = torch.Generator(device="cpu").manual_seed(1234)      # fixed inputs: the verdict is reproducible
    bf = lambda *s, sc=1.0: (torch.randn(*s, generator=gen) * sc).to(torch.bfloat16).to(dev)
    # The fp32 sum(x^2) of the norms cannot follow PyTorch's internal reduction order: on ROCm it differs
    # in 25-37 % of the rows, which flips ~3e-6 of the BF16 outputs (measured over 200 seeds: 16 of
    # 5.7M elements of qk-norm+rope, rmsnorm 0). Exact equality would fail by chance, so require
    # >= 99.99 % bit-equal (<= 2 of 28672 q elements at T=7); a real regression like the FMA
    # contraction bug (~14 % of the elements) still fails.
    close = lambda a, ref: (a == ref).float().mean().item() >= 0.9999 and _rel(a, ref.float()) < 1e-2
    neq = lambda a, ref: f"{(a == ref).float().mean().item() * 100:.4f}% bit-equal ({int((a != ref).sum())} of {a.numel()} differ)"
    for T in (1, 7):
        x, res, w = bf(T, 4096), bf(T, 4096), bf(4096, sc=0.1) + 1
        h, xo = ops.rmsnorm(x, w, cfg.eps, residual=res)
        h_ref = rms_norm(x + res, w, cfg.eps)
        r.check(torch.equal(xo, x + res) and close(h, h_ref), f"rmsnorm+residual T={T}",
                neq(h, h_ref))
        qkv, qn, kn = bf(T, 48 * 128), bf(128, sc=0.1) + 1, bf(128, sc=0.1) + 1
        rope = Rope(cfg, 4096, dev)
        kc = torch.zeros(8, 4096, 128, dtype=torch.bfloat16, device=dev); vc = torch.zeros_like(kc)
        q_raw = qkv[:, :4096].view(T, 32, 128).transpose(0, 1)
        k_raw = qkv[:, 4096:5120].view(T, 8, 128).transpose(0, 1)
        v_ref = qkv[:, 5120:].view(T, 8, 128).transpose(0, 1)
        q_nr = ops.qkv_rope(qkv, cfg, None, None, rope.cos, rope.sin, 100, kc, vc)
        ok_nr = (torch.equal(q_nr, rope.apply(q_raw, 100))
                 and torch.equal(kc[:, 100:100 + T], rope.apply(k_raw, 100))
                 and torch.equal(vc[:, 100:100 + T], v_ref))
        r.check(ok_nr, f"rope+kv-write T={T} bit-identical")
        q = ops.qkv_rope(qkv, cfg, qn, kn, rope.cos, rope.sin, 100, kc, vc)
        q_ref = rope.apply(rms_norm(q_raw, qn, cfg.eps), 100)
        k_ref = rope.apply(rms_norm(k_raw, kn, cfg.eps), 100)
        ok = close(q, q_ref) and close(kc[:, 100:100 + T], k_ref) and torch.equal(vc[:, 100:100 + T], v_ref)
        r.check(ok, f"qk-norm+rope+kv-write T={T}", f"q {neq(q, q_ref)}, k {neq(kc[:, 100:100 + T], k_ref)}")
        gu = bf(T, 2 * 12288)
        r.check(torch.equal(ops.silu_mul(gu), F.silu(gu[:, :12288]) * gu[:, 12288:]), f"silu*mul T={T} bit-identical")
    q, k = bf(1, 32, 5, 128), bf(1, 8, 300, 128)
    o = F.scaled_dot_product_attention(q, k, k, is_causal=False, enable_gqa=True)
    ref = F.scaled_dot_product_attention(q, k.repeat_interleave(4, 1), k.repeat_interleave(4, 1))
    r.check(_rel(o, ref.float()) < 1e-2, "SDPA with GQA (enable_gqa)")


def _gemv_bw(dev) -> str:
    from .kernels import zn4
    n, k = 6144, 4096
    ws = [zn4.tile(zn4.encode(_weights(n, k, dev, seed=i)), n, k) for i in range(4)]
    x = torch.randn(1, k, device=dev).to(torch.bfloat16)
    nb = sum(v.numel() * v.element_size() for kk, v in ws[0].items() if not kk.startswith("_"))
    t = _time(lambda: [zn4.matmul(x, p, n, k) for p in ws], dev) / len(ws)
    return f"ZN4 GEMV {n}x{k}: {t * 1e6:.1f} us, {nb / t / 1e9:.0f} GB/s"


def _time(fn, dev, reps: int = 20, trials: int = 5) -> float:
    with torch.cuda.device(dev):
        fn(); torch.cuda.synchronize()
        out = []
        for _ in range(trials):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            for _ in range(reps): fn()
            e1.record(); torch.cuda.synchronize()
            out.append(e0.elapsed_time(e1) / 1e3 / reps)
    return statistics.median(out)


def _header(g) -> None:
    import triton
    from .gpu import backend
    print(f"== cuda:{g.index}  {g.name}  ({g.arch}, {backend()}, torch {torch.__version__}, triton {triton.__version__})")


def selftest(gpus) -> int:
    fails = 0
    for g in gpus:
        _header(g)
        if not g.supported:
            print(f"  [FAIL] unsupported: {g.note}"); fails += 1; continue
        dev = g.device
        r = _Report()
        for part in (_formats, _ops):
            try:
                with torch.cuda.device(dev):
                    part(dev, r)
            except Exception as e:      # compile / launch errors on an untested GPU
                r.check(False, f"{part.__name__[1:]} raised", f"{type(e).__name__}: {e}")
        try:
            print(f"  {_gemv_bw(dev)}")
        except Exception as e:
            r.check(False, "GEMV benchmark raised", f"{type(e).__name__}: {e}")
        fails += r.fails
        print(f"  -> {'all passed' if not r.fails else f'{r.fails} FAILED'}")
    return fails


CANDIDATES = {
    "zn4.m1": list(itertools.product((8, 16, 32), (512, 1024, 2048), (4, 8))),
    "zn4.dot": list(itertools.product((16, 32, 64), (256, 512, 1024), (4, 8))),
    "zn4.dec": list(itertools.product((8, 16, 32), (512, 1024), (4, 8))),
    "eh.m1": [(b, 0, w) for b in (8, 16, 32) for w in (4, 8)],
    "eh.dot": [(b, 0, w) for b in (16, 32) for w in (4, 8)],
    "eh.dec": [(b, 0, w) for b in (8, 16, 32) for w in (4, 8)],
}
TUNE_SHAPES = ((6144, 4096), (24576, 4096), (4096, 12288))


def tune(gpus, keys: list[str] | None = None) -> None:
    from .kernels import eh, tuning, zn4
    for g in gpus:
        _header(g)
        if not g.supported:
            print(f"  skipped: {g.note}"); continue
        dev, idx = g.device, g.index
        with torch.cuda.device(dev):
            data = []
            for n, k in TUNE_SHAPES:
                ws = [_weights(n, k, dev, seed=i) for i in range(3)]
                data.append((n, k, ws[0], [zn4.tile(zn4.encode(w), n, k) for w in ws], [eh.encode(w) for w in ws]))
                del ws
            best = {}
            for key in keys or list(CANDIDATES):
                fmt, path = key.split(".")
                mod = zn4 if fmt == "zn4" else eh
                m = 1 if path == "m1" else 4
                x = torch.randn(m, 12288, device=dev).to(torch.bfloat16)
                scratch = torch.empty(max(n * k for n, k, *_ in data), dtype=torch.bfloat16, device=dev)
                refs = []
                xs = []
                for n, k, w0, _, _ in data:
                    xk = x[:, :k].contiguous()
                    xs.append(xk)
                    if path != "dec":
                        ref = xk.float() @ w0.float().T
                        refs.append((ref, _rel(F.linear(xk, w0), ref)))
                res = []
                for cfg in CANDIDATES[key]:
                    tuning._cache[(idx, key)] = cfg
                    try:
                        tot = 0.0
                        ok = True
                        for si, (n, k, w0, zs, es) in enumerate(data):
                            ps = zs if fmt == "zn4" else es
                            if path == "dec":
                                if not torch.equal(mod.decode(ps[0], n, k, scratch), w0):
                                    ok = False; break
                                fn = lambda: [mod.decode(p, n, k, scratch) for p in ps]
                            else:
                                xk = xs[si]
                                ref, base = refs[si]
                                if _rel(mod.matmul(xk, ps[0], n, k), ref) > 2 * base + 1e-3:
                                    ok = False; break
                                fn = lambda: [mod.matmul(xk, p, n, k) for p in ps]
                            tot += _time(fn, dev, reps=5, trials=3)
                        if not ok:
                            print(f"  {key} {cfg}: skipped (incorrect)")
                            continue
                        res.append((tot, cfg))
                    except Exception as e:
                        print(f"  {key} {cfg}: skipped ({type(e).__name__})")
                tuning._cache.pop((idx, key), None)
                if not res:
                    continue
                res.sort()
                best[key] = res[0][1]
                d0 = tuning.default(key, dev)
                dflt = next((t for t, c in res if c == d0), None)
                gain = f"; default {d0} takes {dflt / res[0][0]:.2f}x the best time" if dflt else ""
                print(f"  {key:8s} best {res[0][1]}  ({res[0][0] * 1e6:.0f} us over {len(data)} shapes{gain})", flush=True)
            if best:
                print(f"  saved to {tuning.save(g.name, best)}")

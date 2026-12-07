"""Offloaded routed experts in host slots (spec/SPEC_40_host_expert_offload.md): the slotted grouped GEMV
(zerocopy and staged) and the per-expert slot copy (prefill) must be bit-identical to the VRAM-stacked grouped
GEMV and to the per-expert matmul. EH v2 and ZN4-RS, every GPU.

    .venv/bin/python tests/test_host_experts.py
"""
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F

from lzllm import gpu, hostexperts
from lzllm.kernels import eh, ops, zn4
from lzllm.qlinear import QLinear
from lzllm.qwen35 import _stack_experts

ENC = {"eh": lambda w: eh.encode(w), "zn4": lambda w: zn4.tile(zn4.encode(w), *w.shape)}


def experts(fmt: str, E: int, I: int, H: int, dev) -> list[tuple[QLinear, QLinear]]:
    out = []
    for e in range(E):
        pair = []
        for n, k in ((2 * I, H), (H, I)):
            w = torch.randn(n, k, device=dev) * (0.02 + 0.01 * (e % 3))
            if e % 4 == 1:
                w[: n // 8] *= 300           # rows with exponents outside the usual window (ZN4 escapes, EH rbase)
            p = ENC[fmt](w.bfloat16())
            p = {kk: (v.cpu() if isinstance(v, torch.Tensor) else v) for kk, v in p.items()}
            pair.append(QLinear(fmt, (n, k), p))
        out.append(tuple(pair))
    return out


def silu_mul(y):
    return ops.silu_mul(y)


def check(fmt: str, dev: torch.device, E: int, I: int, H: int) -> None:
    ex = experts(fmt, E, I, H, dev)
    assert hostexperts.eligible(ex)
    he = hostexperts.HostExperts(ex)
    assert he.buf.is_pinned()
    (mod, gu_st, dn_st), _ = _stack_experts([(g.to("cpu"), d.to("cpu")) for g, d in ex], str(dev))
    g = torch.Generator().manual_seed(2)
    for t in range(6):
        x = (torch.randn(1, H, device=dev) * 0.5).bfloat16()
        ids = torch.randperm(E, generator=g)[:min(8, E)].sort().values
        if t == 1:
            ids = torch.arange(min(8, E))                     # one run of consecutive ids: one transfer
        ids = ids.to(dev)
        ref = mod.grouped_gemv(silu_mul(mod.grouped_gemv(x, gu_st, ids, 2 * I, H)), dn_st, ids, H, I)
        loop = []
        for e in ids.tolist():
            gq, dq = (q.to(dev) for q in ex[e])
            loop.append(dq(silu_mul(gq(x))))
        assert torch.equal(ref, torch.cat(loop)), "VRAM grouped vs per-expert matmul"
        for m in ("zerocopy", "staged"):
            hostexperts._mode[dev] = m
            y = he.grouped(x, *he.prepare(ids, dev), silu_mul)
            assert torch.equal(y, ref), f"{fmt} {m} differs on {dev}"
        # prefill: slot copy of one expert, decode-to-scratch path (M > 8) and fused path (M <= 8)
        e = int(ids[0])
        gq, dq = he.expert(e, dev)
        rq, rd = (q.to(dev) for q in ex[e])
        for m_tok in (3, 17):
            xs = (torch.randn(m_tok, H, device=dev) * 0.5).bfloat16()
            assert torch.equal(gq(xs), rq(xs)) and torch.equal(dq(silu_mul(gq(xs))), rd(silu_mul(rq(xs)))), \
                f"{fmt} prefill slot copy differs (M={m_tok})"
    hostexperts._mode.pop(dev, None)
    print(f"  {fmt:3s} {dev} E={E} I={I} H={H}: slot {he.S / 2**20:.2f} MiB, zerocopy / staged / slot copy bit-equal")


def rss_mib() -> int:
    return int([l for l in open("/proc/self/status") if l.startswith("VmRSS")][0].split()[1]) // 1024


def check_pinned() -> None:
    gc.collect()
    r0 = rss_mib()
    n = int(1.14 * 2**30)
    b = gpu.pinned(n)
    assert b.is_pinned() and b.numel() == n
    grown = rss_mib() - r0
    assert grown < n / 2**20 * 1.05, f"pinned 1.14 GiB grew RSS by {grown} MiB"
    del b
    gc.collect()
    assert rss_mib() - r0 < 64, "pinned buffer not returned"
    print(f"  gpu.pinned: 1.14 GiB -> RSS +{grown} MiB, returned on free")


def main() -> None:
    torch.manual_seed(0)
    check_pinned()
    for i in range(torch.cuda.device_count()):
        dev = torch.device("cuda", i)
        print(torch.cuda.get_device_name(dev))
        for fmt in ("eh", "zn4"):
            check(fmt, dev, E=16, I=256, H=512)
            check(fmt, dev, E=12, I=512, H=2048)     # Qwen3.5 / Qwen4-35B-A3B expert shape
    print("OK")


if __name__ == "__main__":
    main()

"""Hardware profile rules (spec/SPEC_26_hardware_autotune.md) with a made-up profile of the GPUs present.

  python tests/test_hwprofile.py        (needs at least one supported GPU; writes only to a temp LZLLM_HOME)"""
import dataclasses
import json
import os
import sys
import tempfile
from pathlib import Path

from lzllm import gpu, hwprofile, placement, store
from lzllm.compress import _Sketch, choose, estimate, read_fraction

fails = 0


def ok(tag, cond):
    global fails
    fails += not cond
    print(f"{'ok  ' if cond else 'FAIL'} {tag}")


src = next(s for s in store.list_sources() if s.name == "Qwen--Qwen3-0.6B")     # before LZLLM_HOME moves
store.HOME = Path(tempfile.mkdtemp())
gs = [g for g in gpu.list_gpus() if g.supported]
if not gs:
    print("no supported GPU"); sys.exit(0)


def prof(speeds, h2d=14.0, h2d_all=None):
    return {"version": hwprofile.VERSION, "measured": "test",
            "gpus": [{"name": g.name, "pci": g.pci, "total": g.total, "arch": g.arch, "zn4_gbps": s,
                      "eh_gbps": s / 4, "bf16_gbps": s * 0.8, "h2d_gbps": h2d} for g, s in zip(gs, speeds)],
            "h2d_all_gbps": h2d_all if h2d_all is not None else h2d * len(gs), "host_total": 0, "host_available": 0}


ok("no hardware.json: index order, no profile", hwprofile.load() is None and hwprofile.default_gpus(gs) == gs)

speeds = [100.0 + 50 * i for i in range(len(gs))]            # the last GPU is the fastest
hwprofile.save(prof(speeds))
ok("profile of these GPUs is used", hwprofile.load() is not None)
ok("GPU order: fastest ZN4-RS GEMV first", [g.index for g in hwprofile.default_gpus(gs)]
   == [g.index for g in sorted(gs, key=lambda g: -speeds[gs.index(g)])])

os.environ["LZLLM_HWPROFILE"] = "0"
ok("LZLLM_HWPROFILE=0: ignored", hwprofile.load() is None and hwprofile.default_gpus(gs) == gs)
del os.environ["LZLLM_HWPROFILE"]

other = prof(speeds); other["gpus"][0]["pci"] = "ffff:ff:ff.0"
hwprofile.save(other)
ok("different GPUs (PCI address): ignored", hwprofile.load() is None)

if len(gs) > 1:
    ok("two links clearly faster together: two-GPU streaming", hwprofile.dual_from(prof(speeds, 14.0, 25.0)))
    ok("shared link (no gain): one GPU streams", not hwprofile.dual_from(prof(speeds, 14.0, 15.0)))
    hwprofile.save(prof(speeds, 14.0, 15.0))
    os.environ["LZLLM_OFFLOAD_DUAL"] = "1"
    ok("LZLLM_OFFLOAD_DUAL overrides the profile", hwprofile.offload_dual(hwprofile.load()))
    del os.environ["LZLLM_OFFLOAD_DUAL"]
    ok("profile turns two-GPU streaming off", not hwprofile.offload_dual(hwprofile.load()))

# predictions: Qwen3-0.6B on the GPUs present, with the usable VRAM shrunk so that speed needs offload
hwprofile.save(prof(speeds))
cfg = json.loads((src.path / "config.json").read_text())
est = estimate(src.path)
p = hwprofile.load()
order = hwprofile.default_gpus(gs)


def tps(policy, usable):
    fm = choose(est, policy) if policy != "balanced" else choose(est, "balanced", 0, read_fraction(cfg))
    sk = _Sketch(est, fm, cfg)
    g2 = [dataclasses.replace(g, usable=usable) for g in order]
    plan = placement.make_plan(sk, g2, 8192)
    return hwprofile.predict_tps(sk, plan, p), plan


big = 64 << 30
t_speed, _ = tps("speed", big)
t_cap, _ = tps("capacity", big)
ok(f"fits in VRAM: speed {t_speed:.0f} > capacity {t_cap:.0f} Tok/s (EH v2 measured 4x slower here)", t_speed > t_cap)

rows = hwprofile.recommend(est, cfg)
ok("recommend: three policies, one marked", [r["policy"] for r in rows] == ["speed", "balanced", "capacity"]
   and sum(r["best"] for r in rows) == 1)
print("\n".join("    " + x for x in hwprofile.recommend_lines(rows)))
print("-> all passed" if not fails else f"-> {fails} FAILED")
raise SystemExit(1 if fails else 0)

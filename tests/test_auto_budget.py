"""balanced without --budget (spec/SPEC_25_auto_budget.md): auto_budget picks the largest budget that fits the GPUs.

Real estimate of a small source, GPUs faked with chosen usable VRAM.

  python tests/test_auto_budget.py [source]      (default Qwen--Qwen3-0.6B)"""
import json
import sys

from lzllm import store
from lzllm.compress import AUTO_CTX, _Sketch, _balanced_steps, _saving, auto_budget, choose, estimate, read_fraction
from lzllm.gpu import GPUInfo
from lzllm.placement import make_plan

STEP = 64 << 20

fails = 0


def ok(tag, cond):
    global fails
    fails += not cond
    print(f"{'ok  ' if cond else 'FAIL'} {tag}")


key = sys.argv[1] if len(sys.argv) > 1 else "Qwen--Qwen3-0.6B"
src = next(s for s in store.list_sources() if s.name == key)
cfg = json.loads((src.path / "config.json").read_text())
est = estimate(src.path)
frac = read_fraction(cfg)


def gpus(u): return [GPUInfo(0, "fake", "gfx1201", u, u)]
def fits(b, u): return make_plan(_Sketch(est, choose(est, "balanced", b, frac), cfg), gpus(u), AUTO_CTX, False).fits
def min_usable(b):        # smallest usable VRAM (64 MiB steps) on which budget b fits
    lo, hi = 0, 1 << 40
    while hi - lo > STEP:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if fits(b, mid) else (mid, hi)
    return hi


speed = sum(e["zn4"] or e["eh"] or e["raw"] or 0 for k, e in est.items() if not k.startswith("_src/"))
u_speed, u_eh = min_usable(speed), min_usable(0)
print(f"    speed {speed / 2**30:.2f} GiB, needs {u_speed / 2**30:.2f} GiB; all EH needs {u_eh / 2**30:.2f} GiB")
ok("all EH needs less VRAM than speed", u_eh < u_speed)

b, f = auto_budget(est, cfg, gpus(u_speed + (1 << 30)))
ok("roomy GPU: speed (every tensor ZN4-RS)", f and b == speed
   and all(v != "eh" for k, v in choose(est, "balanced", b, frac).items() if not k.startswith("_src/")))

u = (u_speed + u_eh) // 2
b, f = auto_budget(est, cfg, gpus(u))
fm = choose(est, "balanced", b, frac)
n_eh = sum(v == "eh" for k, v in fm.items() if not k.startswith("_src/"))
ok(f"middle GPU: some EH ({n_eh} tensors, budget {b / 2**30:.2f} GiB)", f and 0 < n_eh and b < speed)
ok("middle GPU: chosen budget fits", fits(b, u))
total, units, larger = *_balanced_steps(est, choose(est, "speed"), frac), []
for ks in [[]] + units:
    total -= _saving(est, ks)
    if total <= b: break
    larger.append(total)
ok(f"middle GPU: none of the {len(larger)} larger steps fits", larger and not any(fits(t, u) for t in larger))

b, f = auto_budget(est, cfg, gpus(u_eh - 2 * STEP))
ok("tiny GPU: all EH, reported as not fitting", not f and b == 0)

try:
    auto_budget(est, cfg, [])
    ok("no GPU: error", False)
except ValueError:
    ok("no GPU: error", True)
print("-> all passed" if not fails else f"-> {fails} FAILED")
raise SystemExit(1 if fails else 0)

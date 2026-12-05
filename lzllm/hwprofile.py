"""Measured hardware profile and the settings derived from it (spec/SPEC_26_hardware_autotune.md).

`lzllm tune` measures every supported GPU (ZN4-RS / EH v2 / BF16 GEMV throughput, pinned host -> VRAM over
PCIe, alone and all GPUs at once) and the host memory, and saves $LZLLM_HOME/hardware.json. It is used only
while the GPUs present match the saved ones (name, PCI address, VRAM), and LZLLM_HWPROFILE=0 ignores it:
  * GPU order when --gpus is not given: fastest ZN4-RS GEMV first (layers fill the GPUs in order)
  * two-GPU offload streaming (SPEC_22) only when both PCIe links together are clearly faster
  * a decode Tok/s prediction per compression policy for /estimate
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import torch

from . import gpu
from . import store

VERSION = 1
SHAPE = (4096, 12288)            # GEMV shape for the throughput (an 8B-class MLP projection)
H2D_BYTES = 256 << 20
REPS = 4                         # matrices per GEMV measurement
DUAL_GAIN = 1.2                  # two-GPU streaming when all-GPU H2D >= 1.2 x the faster single link


def path() -> Path:
    return store.HOME / "hardware.json"


def _key(name: str, pci: str, total: int) -> tuple:
    return (name, pci, int(total))


def _host_mem() -> tuple[int, int]:
    m = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            m[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    return m.get("MemTotal", 0), m.get("MemAvailable", 0)


def _gbps(nbytes: int, seconds: float) -> float:
    return nbytes / seconds / 1e9


def _h2d(devs: list[torch.device]) -> float:
    """GB/s of pinned host -> VRAM copies to all `devs` at once: one stream per GPU, so the copies overlap;
    the best of 7 rounds (the link's capability; a slow round is interference, not the hardware)."""
    src = [torch.empty(H2D_BYTES, dtype=torch.uint8, pin_memory=True) for _ in devs]
    dst = [torch.empty(H2D_BYTES, dtype=torch.uint8, device=d) for d in devs]
    streams = [torch.cuda.Stream(d) for d in devs]
    def one(i):
        with torch.cuda.stream(streams[i]):
            dst[i].copy_(src[i], non_blocking=True)
        streams[i].synchronize()
    def run():          # a thread per GPU: on ROCm a pinned copy can hold the issuing thread until it is done
        ts = [threading.Thread(target=one, args=(i,)) for i in range(len(devs))]
        for t in ts: t.start()
        for t in ts: t.join()
    run(); run()
    ts = []
    for _ in range(7):
        t = time.perf_counter(); run(); ts.append(time.perf_counter() - t)
    del src, dst
    return _gbps(H2D_BYTES * len(devs), min(ts))


def measure_gpu(g, log=print) -> dict:
    import torch.nn.functional as F
    from .kernels import eh, zn4
    from .selftest import _time, _weights
    dev = g.device
    n, k = SHAPE
    with torch.cuda.device(dev):
        # several different matrices in turn, so the working set (~250 MB+) exceeds the GPU caches
        ws = [_weights(n, k, dev, seed=i) for i in range(REPS)]
        x = torch.randn(1, k, device=dev).to(torch.bfloat16)
        zs = [zn4.tile(zn4.encode(w), n, k) for w in ws]
        es = [eh.encode(w) for w in ws]
        nb = lambda ps: sum(t.numel() * t.element_size() for p in ps for t in p.values() if torch.is_tensor(t))
        out = {"name": g.name, "pci": g.pci, "total": int(g.total), "arch": g.arch,
               "zn4_gbps": _gbps(nb(zs), _time(lambda: [zn4.matmul(x, p, n, k) for p in zs], dev)),
               "eh_gbps": _gbps(nb(es), _time(lambda: [eh.matmul(x, p, n, k) for p in es], dev)),
               "bf16_gbps": _gbps(sum(w.numel() * 2 for w in ws), _time(lambda: [F.linear(x, w) for w in ws], dev)),
               "h2d_gbps": _h2d([dev])}
        del ws, zs, es
        torch.cuda.empty_cache()
    log(f"  cuda:{g.index} {g.name}: GEMV ZN4-RS {out['zn4_gbps']:.0f} GB/s, EH v2 {out['eh_gbps']:.0f} GB/s, "
        f"BF16 {out['bf16_gbps']:.0f} GB/s; PCIe {out['h2d_gbps']:.1f} GB/s")
    return out


def measure(gpus=None, log=print) -> dict:
    gpu.init()
    gpus = [g for g in (gpus if gpus is not None else gpu.list_gpus()) if g.supported]
    if not gpus:
        raise RuntimeError("no supported GPU to measure")
    rows = [measure_gpu(g, log) for g in gpus]
    allg = _h2d([g.device for g in gpus]) if len(gpus) > 1 else rows[0]["h2d_gbps"]
    torch.cuda.empty_cache()
    ht, ha = _host_mem()
    prof = {"version": VERSION, "measured": time.strftime("%Y-%m-%dT%H:%M:%S"), "gpus": rows,
            "h2d_all_gbps": allg, "host_total": ht, "host_available": ha}
    if len(gpus) > 1:
        log(f"  PCIe to all {len(gpus)} GPUs at once: {allg:.1f} GB/s"
            f" -> two-GPU offload streaming {'on' if dual_from(prof) else 'off'}")
    log(f"  host memory: {ht / 2**30:.1f} GiB ({ha / 2**30:.1f} GiB available)")
    return prof


def save(prof: dict) -> Path:
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(prof, indent=1))
    return p


def load(gpus=None) -> dict | None:
    """The saved profile, if enabled and it matches the supported GPUs of this machine (all of them, not a
    --gpus subset: the all-GPU PCIe number was measured on all of them)."""
    if os.environ.get("LZLLM_HWPROFILE", "1") == "0" or not path().exists():
        return None
    try:
        prof = json.loads(path().read_text())
    except (OSError, ValueError):
        return None
    if prof.get("version") != VERSION:
        return None
    if gpus is None:
        gpus = gpu.list_gpus()
    now = sorted(_key(g.name, g.pci, g.total) for g in gpus if g.supported)
    saved = sorted(_key(r["name"], r["pci"], r["total"]) for r in prof["gpus"])
    return prof if now == saved else None


def _row(prof: dict, g) -> dict | None:
    return next((r for r in prof["gpus"] if _key(r["name"], r["pci"], r["total"]) == _key(g.name, g.pci, g.total)), None)


def order(gpus: list, prof: dict | None) -> list:
    """GPUs sorted fastest ZN4-RS GEMV first (stable: index order on ties); unchanged without a profile."""
    if not prof:
        return list(gpus)
    speed = lambda g: (_row(prof, g) or {}).get("zn4_gbps", 0.0)
    return sorted(gpus, key=lambda g: -speed(g))


def dual_from(prof: dict) -> bool:
    best = max(r["h2d_gbps"] for r in prof["gpus"])
    return len(prof["gpus"]) > 1 and prof["h2d_all_gbps"] >= DUAL_GAIN * best


def offload_dual(prof: dict | None) -> bool:
    """Two-GPU offload streaming: LZLLM_OFFLOAD_DUAL if set, else the profile, else on (SPEC_22 default)."""
    env = os.environ.get("LZLLM_OFFLOAD_DUAL")
    if env is not None:
        return env != "0"
    return dual_from(prof) if prof else True


def default_gpus(gpus: list | None = None) -> list:
    """GPUs for /load, /plan, run and bench when --gpus is not given."""
    if gpus is None:
        gpus = gpu.list_gpus()
    return order(gpus, load())


def predict_tps(cm, plan, prof: dict) -> float | None:
    """Rough decode Tok/s of `plan`: bytes read per token / measured throughput, per GPU and format, plus
    PCIe for host-resident weights. Ignores attention, launch overhead and two-GPU overlap: for comparing policies, not a promise."""
    import re
    from .compress import read_fraction
    if not plan.fits:
        return None
    rows = _rows_by_dev(plan, prof)
    frac = read_fraction(cm.config)
    t = cm.manifest["tensors"]
    rate = {"zn4": "zn4_gbps", "eh": "eh_gbps", "raw": "bf16_gbps"}
    h2d = (prof["h2d_all_gbps"] if plan.compute_host2 else max(r["h2d_gbps"] for r in prof["gpus"])) * 1e9
    expert = re.compile(r"\.(mlp|block_sparse_moe)\.experts\.\d+\.")
    moe = any(expert.search(k) for k in t)
    layer_re = re.compile(r"^model\.layers\.(\d+)\.")
    secs = 0.0
    for name, m in t.items():
        if name == "model.embed_tokens.weight" and "lm_head.weight" in t:
            continue                                     # untied: the embedding is a lookup of one row
        mt = layer_re.match(name)
        i = int(mt[1]) if mt else None
        dev = plan.layers[i] if mt else plan.head
        b = m["nbytes"] * frac(name)
        if dev == "host":
            if moe and not expert.search(name):         # MoE: only the routed experts stay in host memory
                dev = plan.head
            else:
                secs += b / h2d
                dev = plan.host_dev(i) if not moe else plan.head
        r = rows.get(dev)
        if r is None:
            return None
        secs += b / (r[rate[m["fmt"]]] * 1e9)
    return 1.0 / secs if secs else None


def _rows_by_dev(plan, prof) -> dict:
    gs = {g.index: g for g in gpu.list_gpus()}
    out = {}
    for i in plan.gpus:
        g = gs.get(i)
        r = _row(prof, g) if g else None
        if r:
            out[f"cuda:{i}"] = r
    return out


MEASURED_ARCHS = ("gfx1201", "gfx1100")      # kernels/tuning.py defaults were measured on these


class _Lines:
    """stdout -> log(line), for the kernel search that prints (selftest.tune)."""
    def __init__(self, log):
        self.log, self.buf = log, ""

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.log(line)
        return len(s)

    def flush(self):
        pass


def tune(gpus=None, keys=None, kernels: bool = False, log=print) -> dict:
    """`lzllm tune`: measure and save the hardware profile (always all GPUs), then search kernel launch configs
    for the GPUs in `gpus` that need it: no measured defaults and nothing in tuning.json yet, or --kernels /
    --keys given. Returns the profile."""
    import contextlib
    from .kernels import tuning
    from .selftest import tune as kernel_tune
    log("measuring the hardware")
    prof = measure(log=log)
    log(f"saved to {save(prof)}")
    table = tuning._table()
    for g in gpus if gpus is not None else gpu.list_gpus():
        if not g.supported:
            continue
        if keys or kernels or (g.arch not in MEASURED_ARCHS and g.name not in table):
            log(f"searching kernel launch configs for cuda:{g.index} {g.name} (minutes)")
            with contextlib.redirect_stdout(_Lines(log)):
                kernel_tune([g], keys)
        else:
            why = "measured defaults" if g.arch in MEASURED_ARCHS else "tuning.json"
            log(f"kernel launch configs for cuda:{g.index} {g.name}: {why} (--kernels to search again)")
    return prof


def describe(prof: dict | None) -> list[str]:
    """Lines for /gpus and /tune: what the profile changes."""
    if not prof:
        return ["not measured (run `lzllm tune` / `/tune`): GPUs in index order, two-GPU offload streaming"]
    gs = {(r["name"], r["pci"]): r for r in prof["gpus"]}
    present = {(g.name, g.pci): g.index for g in gpu.list_gpus()}
    ordered = sorted(prof["gpus"], key=lambda r: -r["zn4_gbps"])
    out = [f"measured {prof['measured']}: default GPU order "
           + ",".join(str(present.get((r["name"], r["pci"]), "?")) for r in ordered)
           + f"; two-GPU offload streaming {'on' if offload_dual(prof) else 'off'}"]
    return out


def recommend(est: dict, config: dict, ctx: int = 8192) -> list[dict] | None:
    """Predicted decode Tok/s per policy on this machine for /estimate, best first marked; None unmeasured."""
    from .compress import AUTO_CTX, _Sketch, auto_budget, choose, planning_gpus, read_fraction
    from .placement import make_plan
    prof = load()
    if not prof:
        return None
    gpus = planning_gpus()
    frac = read_fraction(config)
    rows = []
    for policy in ("speed", "balanced", "capacity"):
        if policy == "balanced":
            b, _ = auto_budget(est, config, gpus, ctx or AUTO_CTX)
            fm = choose(est, "balanced", b, frac)
        else:
            fm = choose(est, policy)
        sk = _Sketch(est, fm, config)
        plan = make_plan(sk, gpus, ctx)
        size = sum(m["nbytes"] for m in sk.manifest["tensors"].values())
        rows.append({"policy": policy, "size": size, "tps": predict_tps(sk, plan, prof),
                     "offload": plan.fits and (plan.compute_host is not None), "fits": plan.fits})
    best = max((r for r in rows if r["tps"]), key=lambda r: r["tps"], default=None)
    for r in rows:
        r["best"] = r is best
    return rows


def recommend_lines(rows: list[dict] | None) -> list[str]:
    """Plain-text lines for /estimate (Python TUI; the Rust TUI formats the same rows itself)."""
    if rows is None:
        return ["predicted decode: run /tune (lzllm tune) to measure this machine"]
    top = max((r["tps"] for r in rows if r["tps"]), default=None)
    out = ["predicted decode speed on this machine, relative to the fastest (ctx 8192; weights read per token over"
           " the measured GEMV / PCIe speed, no attention or launch overhead, so only the ranking is meaningful):"]
    for r in rows:
        where = "does not fit" if not r["fits"] else "host offload" if r["offload"] else "VRAM"
        tps = f"{r['tps'] / top:.2f}x" if r["tps"] and top else "-"
        out.append(f"  {r['policy']:9s} {r['size'] / 2**30:6.1f} GiB  {tps:>11s}  {where}" + ("  <- recommended" if r["best"] else ""))
    return out

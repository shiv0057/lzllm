"""lzllm/gpustat.py: bars, one row per GPU (<= 4) or packed rows (more), nvidia-smi parsing (with a stand-in
script on PATH), and a live sample of the GPUs this machine has (AMD: sysfs).

  python tests/test_gpustat.py
"""
import os
import stat
import tempfile
from pathlib import Path

from lzllm import gpustat
from lzllm.gpu import GPUInfo, list_gpus

fails = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        fails.append(what)


check(gpustat.bar(0.0) == "▕          ▏" and gpustat.bar(1.0) == "▕██████████▏" and gpustat.bar(0.55) == "▕█████▌    ▏",
      f"bar: {gpustat.bar(0.55)!r}")
check(gpustat.bar(None).strip("▕▏ ") == "", "bar(None) is empty")
G = 2**30
loads = [gpustat.Load(i, f"AMD Radeon RX {i}", 10 * i, i * G, 24 * G) for i in range(6)]
r2 = [t.plain for t in gpustat.rows(loads[:2], {1})]
check(len(r2) == 2 and r2[1].startswith("cuda:1* RX 1") and "10%" in r2[1] and "1.0/24.0 GiB" in r2[1], f"2 GPUs: {r2}")
check(len({x.index("vram") for x in r2}) == 1,
      "2 GPUs: columns line up")
r6 = [t.plain for t in gpustat.rows(loads)]
check(len(r6) == gpustat.MAX_ROWS - 1 and all(len(x.split()) >= 6 for x in r6), f"6 GPUs packed: {r6}")
check(len(gpustat.rows([gpustat.Load(0, "x", None, None, None)])) == 1 and "n/a" in gpustat.rows(
    [gpustat.Load(0, "x", None, None, None)])[0].plain, "missing values -> n/a")

# nvidia-smi stand-in
d = Path(tempfile.mkdtemp())
f = d / "nvidia-smi"
f.write_text("#!/bin/sh\necho '00000000:3B:00.0, 42, 1024, 24576'\necho '00000000:5E:00.0, [N/A], 2048, 49152'\n")
f.chmod(f.stat().st_mode | stat.S_IEXEC)
os.environ["PATH"] = f"{d}:{os.environ['PATH']}"
nv = [GPUInfo(0, "NVIDIA GeForce RTX 4090", "sm_89", 24 * G, 0, pci="0000:3b:00.0"),
      GPUInfo(1, "NVIDIA RTX A6000", "sm_86", 48 * G, 0, pci="0000:5e:00.0")]
s = gpustat.sample(nv)
check(s[0].util == 42 and s[0].used == G and s[0].total == 24 * G and s[1].util is None and s[1].used == 2 * G,
      f"nvidia-smi parsed and matched by PCI address: {s}")
check(gpustat.rows(s)[0].plain.startswith("cuda:0  RTX 4090"), "NVIDIA name shortened")

real = list_gpus()
live = gpustat.sample(real)
for g, x in zip(real, live):
    print(f"    cuda:{g.index} {g.pci} util {x.util} used {x.used} total {x.total}")
check(all(g.pci for g in real), "torch gives a PCI address for every GPU")
check(all(x.used is not None and x.util is not None for x in live) if real and os.path.exists("/sys/class/drm") else True,
      "live sample of this machine's GPUs")
print("-> all passed" if not fails else f"-> FAILED: {fails}")
raise SystemExit(1 if fails else 0)

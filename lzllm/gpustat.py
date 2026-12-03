"""Live GPU load for the TUI's bottom rows: core utilisation and VRAM in use, per device.

Device-wide numbers (every process, the desktop included), as nvtop / amd-smi show them, not only lzllm's own
allocations. A torch device is matched to its card by PCI address (GPUInfo.pci), so CUDA_VISIBLE_DEVICES /
HIP_VISIBLE_DEVICES reordering does not matter.

  AMD     /sys/bus/pci/devices/<pci>/gpu_busy_percent, mem_info_vram_used, mem_info_vram_total (amdgpu)
  NVIDIA  one `nvidia-smi --query-gpu=...` call for all cards

Missing values are None (shown as "n/a"). rust/src/gpustat.rs reads the same sources.
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from rich.text import Text

SYS = Path("/sys/bus/pci/devices")


@dataclass
class Load:
    index: int
    name: str
    util: int | None        # percent
    used: int | None        # bytes
    total: int | None       # bytes


def _read_int(p: Path) -> int | None:
    try:
        return int(p.read_text().strip())
    except (OSError, ValueError):
        return None


def _nvidia() -> dict[str, tuple[int | None, int | None, int | None]]:
    if not shutil.which("nvidia-smi"):
        return {}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id,utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    res = {}
    for ln in out.splitlines():
        f = [x.strip() for x in ln.split(",")]
        if len(f) != 4:
            continue
        num = [int(x) if x.isdigit() else None for x in f[1:]]
        res[f[0].lower()[-12:]] = (num[0], None if num[1] is None else num[1] << 20,
                                   None if num[2] is None else num[2] << 20)
    return res


def sample(gpus) -> list[Load]:
    """gpus: GPUInfo list (index, name, pci, total)."""
    nv = None
    out = []
    for g in gpus:
        d = SYS / g.pci if g.pci else None
        if d is not None and (d / "gpu_busy_percent").exists():
            u, used, tot = (_read_int(d / "gpu_busy_percent"), _read_int(d / "mem_info_vram_used"),
                            _read_int(d / "mem_info_vram_total"))
        else:
            if nv is None:
                nv = _nvidia()
            u, used, tot = nv.get((g.pci or "")[-12:], (None, None, None))
        out.append(Load(g.index, g.name, u, used, tot if tot else g.total))
    return out


def short_name(name: str) -> str:
    for p in ("AMD Radeon ", "AMD Instinct ", "NVIDIA GeForce ", "NVIDIA "):
        if name.startswith(p):
            return name[len(p):]
    return name


def bar(frac: float | None, width: int = 10) -> str:
    """▕████▌     ▏ with eighth blocks."""
    if frac is None:
        return "▕" + " " * width + "▏"
    n = round(max(0.0, min(1.0, frac)) * width * 8)
    full, part = divmod(n, 8)
    s = "█" * full + (" ▏▎▍▌▋▊▉"[part] if part else "")
    return "▕" + s.ljust(width) + "▏"


def level(frac: float | None) -> str:
    return "bright_black" if frac is None else "red" if frac >= 0.9 else "yellow" if frac >= 0.7 else "green"


MAX_ROWS = 4


def rows(loads: list[Load], used_by_model: set[int] = frozenset()) -> list[Text]:
    """One row per GPU (up to MAX_ROWS); more GPUs are packed several per row in a short form.
    A GPU the loaded model uses is marked with '*'."""
    if not loads:
        return []
    if len(loads) <= MAX_ROWS:
        w = max(len(short_name(x.name)) for x in loads)
        out = []
        for x in loads:
            uf = None if x.util is None else x.util / 100
            mf = None if x.used is None or not x.total else x.used / x.total
            t = Text()
            t.append(f"cuda:{x.index}", style="bold" if x.index in used_by_model else "")
            t.append("* " if x.index in used_by_model else "  ", style="cyan")
            t.append(f"{short_name(x.name):<{w}}  ", style="bright_black")
            t.append("core ", style="bright_black")
            t.append(bar(uf), style=level(uf))
            t.append(f"{'n/a' if x.util is None else f'{x.util}%':>5}   ")
            t.append("vram ", style="bright_black")
            t.append(bar(mf), style=level(mf))
            if x.used is None:
                t.append("  n/a")
            else:
                t.append(f"{x.used / 2**30:6.1f}/{(x.total or 0) / 2**30:.1f} GiB {mf * 100 if mf is not None else 0:3.0f}%")
            out.append(t)
        return out
    per = -(-len(loads) // MAX_ROWS)
    out = []
    for r in range(0, len(loads), per):
        t = Text()
        for x in loads[r:r + per]:
            uf = None if x.util is None else x.util / 100
            mf = None if x.used is None or not x.total else x.used / x.total
            t.append(f"cuda:{x.index}{'*' if x.index in used_by_model else ' '}", style="bold")
            t.append(" core ", style="bright_black")
            t.append(f"{'n/a' if x.util is None else f'{x.util}%':>4}", style=level(uf))
            t.append("  vram ", style="bright_black")
            t.append(f"{'n/a' if mf is None else f'{mf * 100:.0f}%':>4}", style=level(mf))
            t.append(f" {'' if x.used is None else f'{x.used / 2**30:.0f}G':>4}    ")
        out.append(t)
    return out

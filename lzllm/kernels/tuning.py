"""Launch configurations of the fused kernels, per GPU model.

Defaults were measured on AMD RDNA3 / RDNA4 (RX 7900 XTX, Radeon AI PRO R9700). Other GPUs (NVIDIA)
can be tuned with `lzllm tune`, which writes $LZLLM_HOME/tuning.json:
    {"<torch device name>": {"zn4.m1": [BN, BK, warps], ...}}
A single entry can also be overridden for experiments, e.g. LZLLM_TUNE_ZN4_M1=16,1024,8.

keys
  zn4.m1   ZN4 fused GEMV, 1 token            [BN, BK, warps]
  zn4.dot  ZN4 fused tl.dot, 2..16 tokens     [BN, BK, warps]   (BN >= 16 for tl.dot)
  zn4.dec  ZN4 layer decode (prefill)         [BN, BK, warps]
  zn4.mm   ZN4 decode fused into tl.dot, prefill (M > 8)   [BM, BN, BK, warps, stages]
  eh.m1    EH fused GEMV, 1 token             [BN, 0, warps]
  eh.dot   EH fused tl.dot, 2..16 tokens      [BN, 0, warps]    (BN >= 16)
  eh.dec   EH layer decode (prefill)          [BN, 0, warps]
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch

DEFAULTS: dict[str, tuple[int, int, int]] = {
    "zn4.m1": (16, 1024, 8), "zn4.dot": (32, 512, 8), "zn4.dec": (16, 512, 8),
    "zn4.mm": (128, 128, 64, 8, 2),
    "eh.m1": (8, 0, 8), "eh.dot": (32, 0, 4), "eh.dec": (8, 0, 8),
}
# per GPU architecture where the generic default is far off (spec/SPEC_45_small_m_gemv.md, real Qwen3-8B weights)
# zn4.dot_max_m: the most tokens for the ZN4 tl.dot GEMV; above it the prefill kernel (zn4.mm), which is faster
# on gfx1100 from 9 tokens (Qwen3-8B forward of 16 tokens: 25.7 vs 27.5 ms) but not on gfx1201 (29.4 vs 24.6 ms)
ARCH_DEFAULTS: dict[str, dict] = {
    "gfx1100": {"zn4.dot": (16, 256, 4), "zn4.dot_max_m": 8},   # (32, 512, 8): M = 2..8 took ~2x the M = 1 time
    "gfx1201": {"zn4.dot": (32, 256, 4)},
}
_cache: dict[tuple[int, str], tuple[int, int, int]] = {}


def _arch(idx: int) -> str:
    return torch.cuda.get_device_properties(idx).gcnArchName.split(":")[0] if torch.version.hip else ""


def zn4_dot_max_m(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    hit = _cache.get((idx, "zn4.dot_max_m"))
    if hit is None:
        hit = _cache[(idx, "zn4.dot_max_m")] = ARCH_DEFAULTS.get(_arch(idx), {}).get("zn4.dot_max_m", 16)
    return hit


def default(key: str, device: torch.device) -> tuple[int, int, int]:
    """The built-in configuration of key on this GPU (before tuning.json and LZLLM_TUNE_*)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return ARCH_DEFAULTS.get(_arch(idx), {}).get(key, DEFAULTS[key])

# zn4.mm (prefill, M > FUSED_MAX_M): rows [max M, BM, BN, BK, warps, stages], first row with M <= max M wins;
# BM = 0 means decode the layer to BF16, then GEMM (the old path). Measured 2026-12-03 on Qwen3-8B shapes
# (tests/bench_zn4_mm.py); other GPUs keep decode + GEMM unless tuning.json has a "zn4.mm" list for them
# (same rows, written by hand from bench_zn4_mm.py). LZLLM_ZN4_MM=0 turns the fused path off.
MM_DEFAULTS: dict[str, list[list[int]]] = {
    "gfx1201": [[32, 32, 64, 64, 4, 2], [96, 64, 64, 64, 4, 2], [448, 128, 64, 64, 4, 2], [768, 256, 64, 64, 8, 2],
                [1 << 30, 0, 0, 0, 0, 0]],
    "gfx1100": [[48, 32, 64, 64, 4, 2], [192, 64, 64, 64, 4, 2], [1 << 30, 128, 64, 32, 4, 2]],
}
_mm_cache: dict[int, list[list[int]]] = {}


def mm_table(device: torch.device) -> list[list[int]]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    t = _mm_cache.get(idx)
    if t is None:
        if os.environ.get("LZLLM_ZN4_MM", "1") == "0":
            t = []
        else:
            arch = _arch(idx)
            t = _table().get(torch.cuda.get_device_name(idx), {}).get("zn4.mm") or MM_DEFAULTS.get(arch, [])
        _mm_cache[idx] = t
    return t


def get_mm(device: torch.device, m: int) -> tuple | None:
    """Launch config of the fused prefill kernel for M tokens, or None (decode + GEMM)."""
    for row in mm_table(device):
        if m <= row[0]:
            return tuple(row[1:]) if row[1] else None
    return None


def tuning_file() -> Path:
    from ..store import HOME
    return HOME / "tuning.json"


def _table() -> dict:
    f = tuning_file()
    try:
        return json.loads(f.read_text()) if f.exists() else {}
    except (OSError, json.JSONDecodeError):
        return {}


def get(key: str, device: torch.device) -> tuple[int, int, int]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    hit = _cache.get((idx, key))
    if hit is None:
        env = os.environ.get("LZLLM_TUNE_" + key.upper().replace(".", "_"))
        if env:
            hit = tuple(int(v) for v in env.split(","))
        else:
            hit = tuple(_table().get(torch.cuda.get_device_name(idx), {}).get(key) or default(key, torch.device("cuda", idx)))
        _cache[(idx, key)] = hit
    return hit


def save(device_name: str, entries: dict[str, tuple[int, int, int]]) -> Path:
    t = _table()
    t.setdefault(device_name, {}).update({k: (list(v) if k != "zn4.mm" else [list(r) for r in v])
                                          for k, v in entries.items()})
    f = tuning_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(t, indent=1))
    _cache.clear()
    return f

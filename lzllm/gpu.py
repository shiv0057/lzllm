"""GPU discovery and VRAM headroom (ROCm and CUDA builds of PyTorch).

GPUs that also drive monitors freeze the desktop when VRAM is full (the compositor cannot pin
framebuffers), so every process caps itself (default 85 %, env LZLLM_GPU_MEM_FRACTION; on headless
servers 0.95 is fine)."""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch

FRACTION = float(os.environ.get("LZLLM_GPU_MEM_FRACTION", "0.85"))
_done = False


@dataclass
class GPUInfo:
    index: int
    name: str
    arch: str
    total: int          # bytes
    usable: int         # bytes this process may use (cap), before our own allocations
    supported: bool = True
    note: str = ""
    pci: str = ""       # "0000:0a:00.0": matches the card in sysfs / nvidia-smi (gpustat)

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.index)


def init() -> None:
    global _done
    if _done or not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        torch.cuda.set_per_process_memory_fraction(FRACTION, i)
    _done = True


def release() -> None:
    """Hand the caching allocator's free blocks back to the driver.

    PyTorch keeps freed VRAM reserved for reuse, so after /estimate or /compress (or a failed one: OOM
    on Qwen3-4B's embedding left ~5 GiB) the idle daemon still showed most of the GPU in use. Call it
    once the op has returned and its exception, whose traceback pins the op's tensors, is gone."""
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


_peer: dict[tuple[int, int], bool] = {}


def move(t: torch.Tensor, device) -> torch.Tensor:
    """t.to(device), but a copy between two GPUs without peer access goes through host memory.

    ROCm 7.2 (torch 2.14.1+rocm7.2), gfx1201 + gfx1100 (no peer access between them): after a single
    direct device-to-device copy, the process segfaults at exit, in HIP's runtime teardown
    (hsa_shut_down -> AqlQueue destructor), exit code 139. The results are correct; only the exit is
    broken, which breaks `lzllm serve` shutdown and the Rust front-end's child-daemon cleanup. A copy
    through host memory never triggers it. The tensors that cross GPUs are activations (decode:
    1 x hidden), so the extra hop costs microseconds. Reproducer: tests/repro_rocm_d2d_exit_crash.py."""
    device = torch.device(device)
    src = t.device
    if src == device or src.type != "cuda" or device.type != "cuda":
        return t.to(device)
    dst = device.index if device.index is not None else torch.cuda.current_device()
    key = (src.index, dst)
    ok = _peer.get(key)
    if ok is None:
        ok = _peer[key] = bool(torch.cuda.can_device_access_peer(src.index, dst))
    if ok:
        return t.to(device)
    return t.to("cpu").to(device)


def backend() -> str:
    return "rocm" if torch.version.hip else "cuda"


def _arch(p) -> tuple[str, bool, str]:
    """(arch name, supported, note).  The kernels need BF16 arithmetic and BF16 tl.dot."""
    if torch.version.hip:
        return getattr(p, "gcnArchName", "").split(":")[0], True, ""
    arch = f"sm_{p.major}{p.minor}"
    if p.major < 8:
        return arch, False, "needs compute capability 8.0+ (Ampere or newer) for BF16"
    return arch, True, ""


def list_gpus() -> list[GPUInfo]:
    init()
    out = []
    for i in range(torch.cuda.device_count() if torch.cuda.is_available() else 0):
        p = torch.cuda.get_device_properties(i)
        free, total = torch.cuda.mem_get_info(i)
        cap = int(total * FRACTION)
        used_by_others = total - free - torch.cuda.memory_reserved(i)
        arch, ok, note = _arch(p)
        pci = (f"{getattr(p, 'pci_domain_id', 0):04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
               if hasattr(p, "pci_bus_id") else "")
        out.append(GPUInfo(i, p.name, arch, total, max(0, min(cap, total - used_by_others) - torch.cuda.memory_reserved(i)),
                           ok, note, pci))
    return out


class _PinnedMap(__import__("mmap").mmap):
    """Anonymous mapping registered with the GPU runtime (page-locked, mapped into the device address
    space); unregistered when the last tensor over it is gone (torch.frombuffer holds a reference)."""
    registered = False

    def __del__(self):
        if self.registered:
            import ctypes
            torch.cuda.cudart().cudaHostUnregister(ctypes.addressof(ctypes.c_char.from_buffer(self)))
            self.registered = False


def pinned(nbytes: int) -> torch.Tensor:
    """Page-locked host buffer of exactly `nbytes` (uint8, zero-filled) that GPU kernels can also read
    directly (zero-copy). torch's pin_memory() rounds every allocation up to a power of two (1.14 GiB ->
    2 GiB), which doubled the host memory of offloaded models (spec/SPEC_40_host_expert_offload.md §2).
    Falls back to pin_memory() if registration fails."""
    import ctypes
    import mmap
    n = max(int(nbytes), 1)
    try:
        m = _PinnedMap(-1, n, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        ptr = ctypes.addressof(ctypes.c_char.from_buffer(m))
        rt = torch.cuda.cudart()
        if rt.cudaHostRegister(ptr, n, 3) != rt.cudaError.success:        # portable | mapped
            raise RuntimeError("cudaHostRegister failed")
        m.registered = True
        return torch.frombuffer(m, dtype=torch.uint8, count=n)
    except Exception:
        return torch.zeros(n, dtype=torch.uint8).pin_memory()


def pin(t: torch.Tensor) -> torch.Tensor:
    """Copy of host tensor t in an exact-size page-locked buffer (see pinned)."""
    nb = t.numel() * t.element_size()
    out = pinned(nb).view(t.dtype)[: t.numel()].view(t.shape) if nb else t.pin_memory()
    out.copy_(t)
    return out

"""Cheap Triton launches for the decode loop (spec/SPEC_41_fast_launch.md).

`JITFunction[grid](*args)` spends ~30 us of CPU per launch, mostly in the binder that recomputes the argument
specialization; a decode step launches hundreds of kernels and is CPU-bound on every model that is not limited
by EH decoding (Qwen3-0.6B: 12.9 ms enqueue vs 0.7 ms GPU wait). `fast(kernel)` keeps, per kernel, the
compiled kernels keyed by everything Triton specializes on:

  tensors  dtype, data_ptr % 16 == 0, storage <= 2 GiB (AMD buffer ops, "S")
  ints     == 1, % 16 == 0, 32-bit range, >= 2**63
  others   bool value, float, None, constexpr values (keyword arguments), launch options

and launches a hit directly (CompiledKernel.run, ~6 us). A miss takes Triton's normal path (compile or its own
cache) and remembers the result. LZLLM_FAST_LAUNCH=0 restores plain launches; LZLLM_FAST_LAUNCH_CHECK=1 also
runs Triton's own lookup on every call and fails if it would pick a different compiled kernel (tests).
"""
from __future__ import annotations

import contextlib
import inspect
import os

import torch
from triton import knobs
from triton.runtime import driver

ENABLED = os.environ.get("LZLLM_FAST_LAUNCH", "1") != "0"
CHECK = os.environ.get("LZLLM_FAST_LAUNCH_CHECK", "0") == "1"
_MAX32 = 2**31 - 1
_OPTIONS = {"num_warps", "num_stages", "num_ctas", "waves_per_eu", "matrix_instr_nonkdim", "kpack"}
_Tensor = torch.Tensor


def _sig(a):
    if isinstance(a, _Tensor):
        # remembered on the tensor: weights are the same objects every step (a tensor's storage never moves;
        # nothing here resizes or set_()s a launched tensor, and LZLLM_FAST_LAUNCH_CHECK=1 would catch it)
        s = a.__dict__.get("_lz_sig")
        if s is None:
            s = a._lz_sig = (a.dtype, a.data_ptr() & 15 == 0, a.untyped_storage().nbytes() <= _MAX32)
        return s
    t = type(a)
    if t is int:
        return (a == 1, a & 15 == 0, -_MAX32 - 1 <= a <= _MAX32, a >= 2**63)
    if t is bool or a is None:
        return (t, a)
    if t is float:
        return float
    return (t, a)


class _Entry:
    __slots__ = ("kernel", "layout")

    def __init__(self, kernel, layout):
        self.kernel, self.layout = kernel, layout


class Fast:
    """Wraps a launched @triton.jit kernel; `fast_kernel[grid](*args, **kw)` as before."""

    def __init__(self, fn):
        self.fn = fn
        self.params = list(inspect.signature(fn.fn).parameters.values())
        self.cache: dict = {}

    def __getattr__(self, name):
        return getattr(self.fn, name)

    def __getitem__(self, grid):
        if not ENABLED:
            return self.fn[grid]
        return lambda *args, **kw: self._launch(grid, args, kw)

    def _layout(self, nargs: int, kw: dict) -> tuple:
        """Where every kernel parameter's value comes from: positional index, keyword or default."""
        out = []
        for i, p in enumerate(self.params):
            if i < nargs:
                out.append((0, i))
            elif p.name in kw:
                out.append((1, p.name))
            else:
                out.append((2, p.default))
        return tuple(out)

    def _launch(self, grid, args, kw):
        dev = driver.active.get_current_device()
        key = (dev, tuple(kw.items()), tuple(map(_sig, args)))     # keyword order: per call site
        ent = self.cache.get(key)
        if ent is None or CHECK:
            k = self.fn.run(*args, grid=grid, warmup=False, **kw)
            if ent is not None and k is not ent.kernel:
                raise RuntimeError(f"fast launch: {self.fn.__name__} key maps to two compiled kernels")
            if ent is None:
                self.cache[key] = _Entry(k, self._layout(len(args), {n: v for n, v in kw.items() if n not in _OPTIONS}))
            return
        k = ent.kernel
        vals = [args[s] if src == 0 else kw[s] if src == 1 else s for src, s in ent.layout]
        stream = driver.active.get_current_stream(dev)
        n = len(grid)
        k.run(grid[0], grid[1] if n > 1 else 1, grid[2] if n > 2 else 1, stream, k.function, k.packed_metadata,
              k.launch_metadata(grid, stream, *vals), knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook,
              *vals)


def fast(fn) -> Fast:
    return Fast(fn)


_NULL = contextlib.nullcontext()
_cur = torch.cuda.current_device


def on(device: torch.device):
    """torch.cuda.device(device), or nothing when it is already current (most launches: ~1.5 us saved)."""
    i = device.index
    if i is None or i == _cur():
        return _NULL
    return torch.cuda.device(device)

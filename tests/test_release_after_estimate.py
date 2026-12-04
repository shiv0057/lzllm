"""Regression: the idle daemon kept most of the VRAM after /estimate or /compress.

1. _hist_rows in row chunks equals the one-shot histogram (and its peak no longer scales 16 B / weight).
2. After estimate() + gpu.release(), the process holds no reserved VRAM beyond a small slack.

Usage: .venv/bin/python tests/test_release_after_estimate.py [source dir, default: smallest in ~/.lzllm/hf]
"""
import sys

import torch

from lzllm import gpu, store
from lzllm.compress import _hist_rows, estimate


def ref_hist(w):
    e = (w.view(torch.int16).to(torch.int32) >> 7) & 0xFF
    h = torch.zeros(w.shape[0], 256, dtype=torch.int32, device=w.device)
    h.scatter_add_(1, e.long(), torch.ones_like(e))
    return h


def main():
    gpu.init()
    torch.manual_seed(0)
    for shape in [(1, 7), (1000, 2560), (4097, 1024)]:
        w = (torch.randn(shape, device="cuda") * 10 ** torch.randn(shape, device="cuda")).to(torch.bfloat16)
        for chunk in (1 << 24, 4096, 1):
            assert torch.equal(_hist_rows(w, chunk), ref_hist(w)), (shape, chunk)
    w = torch.randn(32768, 2560, device="cuda").to(torch.bfloat16)      # 160 MiB
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    _hist_rows(w)
    peak = torch.cuda.max_memory_allocated() - base
    assert peak < 1.2 * 2**30, f"histogram peak {peak / 2**20:.0f} MiB"
    print(f"ok  _hist_rows chunked == one-shot, peak {peak / 2**20:.0f} MiB for 84M weights")
    del w

    if len(sys.argv) > 1:
        src = sys.argv[1]
    else:
        srcs = sorted(store.list_sources(), key=lambda s: s.size)
        if not srcs:
            print("skip  no source model for the estimate check"); return
        src = srcs[0].path
    estimate(src)
    held = torch.cuda.memory_reserved()
    gpu.release()
    after = torch.cuda.memory_reserved()
    print(f"estimate({src}): reserved {held / 2**20:.0f} MiB -> {after / 2**20:.0f} MiB after release()")
    assert after < 64 * 2**20, "VRAM still reserved after release()"
    print("ok")


if __name__ == "__main__":
    main()

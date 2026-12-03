"""ROCm: trsm on two GPUs of different architectures leaves a spurious hipErrorNoBinaryForGpu (209).

usage: repro_rocm_trsm_mixed_arch.py [dev_a] [dev_b]     (default cuda:0 cuda:1, e.g. gfx1201 + gfx1100)

Seen with torch 2.14.1+rocm7.2: solve_triangular on dev_a, on dev_b, then on dev_a again -> HIP's last error is
209 although the result is bit-identical; the next PyTorch op raises "no kernel image is available".
lzllm.qwen35._solve_unit_lower clears exactly that code. This script checks both the raw bug and the workaround.
"""
import ctypes
import sys
from pathlib import Path

import torch

a_dev, b_dev = (sys.argv[1:] + ["cuda:0", "cuda:1"][len(sys.argv[1:]):])[:2]
hip = ctypes.CDLL(str(Path(torch.__file__).parent / "lib" / "libamdhip64.so"))
torch.manual_seed(0)
A = torch.tril(torch.randn(32, 1, 64, 64)) * 0.1
B = torch.randn(32, 1, 64, 128)


def raw(d):
    r = torch.linalg.solve_triangular(A.to(d), B.to(d), upper=False, unitriangular=True)
    torch.cuda.synchronize(d)
    return r.cpu()


ref = raw(a_dev)
raw(b_dev)
again = raw(a_dev)
err = hip.hipGetLastError()
print(f"raw solve_triangular {a_dev} -> {b_dev} -> {a_dev}: last error {err}"
      + (" (the ROCm bug)" if err == 209 else " (bug not present)") + f", result identical: {torch.equal(ref, again)}")

from lzllm.qwen35 import _solve_unit_lower
for _ in range(5):
    for d in (a_dev, b_dev):
        r = _solve_unit_lower(A.to(d), B.to(d))
        y = (r * 2).sum().item()          # an ordinary op afterwards: raises if a stale error is left
ok = torch.equal(_solve_unit_lower(A.to(a_dev), B.to(a_dev)).cpu(), ref)
print(f"_solve_unit_lower alternating 5x: no error, result identical: {ok}")
raise SystemExit(0 if ok else 1)

"""ROCm: one device-to-device copy between GPUs without peer access -> segfault at process exit (139).

usage: repro_rocm_d2d_exit_crash.py [raw|move]      (needs two GPUs; seen on gfx1201 + gfx1100)

Seen with torch 2.14.1+rocm7.2: `x.to("cuda:1")` for x on cuda:0 gives the right values, but at exit
libc's atexit handlers run HIP's teardown (amd::Runtime::tearDown -> hsa_shut_down -> AqlQueue
destructor -> hsa_signal_store_screlease) and that segfaults. synchronize / empty_cache before exit
do not help; a copy through host memory does. lzllm.gpu.move uses that route between GPUs that
cannot access each other (torch.cuda.can_device_access_peer False).

  raw  : direct copy -> exit code 139 while the ROCm bug is present
  move : lzllm.gpu.move -> exit code 0

Run it as a subprocess and look at the exit code (the crash happens after the script's last line):
  .venv/bin/python tests/repro_rocm_d2d_exit_crash.py raw;  echo $?
"""
import sys

import torch

mode = sys.argv[1] if len(sys.argv) > 1 else "raw"
print("peer access 0->1:", torch.cuda.can_device_access_peer(0, 1))
x = torch.randn(1, 2048, dtype=torch.bfloat16, device="cuda:0")
if mode == "move":
    from lzllm.gpu import move
    y = move(x, "cuda:1")
else:
    y = x.to("cuda:1")
print("values equal:", torch.equal(x.cpu(), y.cpu()), "- now exiting; exit code 139 = the ROCm bug", flush=True)

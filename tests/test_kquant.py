"""GGUF k-quant kernels (lzllm/kernels/kquant.py) and repacking (lzllm/gguf.parts_from_raw) against llama.cpp's
reference dequantization (the `gguf` Python package, gguf.quants.dequantize), on random blocks.

  PYTHONPATH=<dir with the gguf package> python tests/test_kquant.py [--gpu 0]

Random block bytes are valid blocks (the f16 scales are set to small finite values). Checked per type
(Q4_K, Q5_K, Q6_K, Q8_0, Q2_K, Q3_K, IQ4_XS): decode (whole matrix -> BF16) equals the reference rounded to BF16, rows (gather)
equals the same rows, the GEMV and the fused GEMM match x @ W_ref^T (fp32) to BF16-output tolerance, and
permuted Q / K rows (as llama.cpp's converter stores them) come out in HF row order.
"""
import argparse

import numpy as np
import torch

ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0)
a = ap.parse_args()
dev = torch.device("cuda", a.gpu)

import gguf.quants as gq                                  # noqa: E402
from gguf.constants import GGMLQuantizationType as QT     # noqa: E402

from lzllm.gguf import TYPES, _unpermute_rows, parts_from_raw   # noqa: E402
from lzllm.kernels.kquant import FORMATS                  # noqa: E402

fails = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        fails.append(what)


rng = np.random.default_rng(0)
QTYPE = {"q4_k": QT.Q4_K, "q5_k": QT.Q5_K, "q6_k": QT.Q6_K, "q8_0": QT.Q8_0, "q2_k": QT.Q2_K, "q3_k": QT.Q3_K,
         "iq4_xs": QT.IQ4_XS}
F16_FIELDS = {"q4_k": [0, 2], "q5_k": [0, 2], "q6_k": [208], "q8_0": [0], "q2_k": [80, 82], "q3_k": [108],
              "iq4_xs": [0]}       # byte offsets of f16 scales


def random_blocks(tn, n, k):
    _, bs, bb = next(v for v in TYPES.values() if v[0] == tn)
    raw = rng.integers(0, 256, size=(n, k // bs, bb), dtype=np.uint8)
    for off in F16_FIELDS[tn]:
        raw[:, :, off:off + 2] = rng.uniform(-0.02, 0.02, size=(n, k // bs)).astype(np.float16)[..., None].view(np.uint8)
    return raw.reshape(-1)


for tn in ("q4_k", "q5_k", "q6_k", "q8_0", "q2_k", "q3_k", "iq4_xs"):
    n, k = 96, 1024
    raw = random_blocks(tn, n, k)
    ref = torch.from_numpy(gq.dequantize(raw, QTYPE[tn]).reshape(n, k).astype(np.float32))
    parts = {kk: (v.to(dev) if isinstance(v, torch.Tensor) else v) for kk, v in parts_from_raw(tn, raw, (n, k)).items()}
    fm = FORMATS[tn]
    out = torch.empty(n * k, dtype=torch.bfloat16, device=dev)
    w = fm.decode(parts, n, k, out).float().cpu()
    check(torch.equal(w, ref.to(torch.bfloat16).float()), f"{tn}: decode == reference (BF16)")
    ids = torch.tensor([5, 0, 95, 5, 17], device=dev)
    rows = fm.rows(parts, ids, n, k).float().cpu()
    check(torch.equal(rows, w[ids.cpu()]), f"{tn}: rows (gather)")
    for m in (1, 3):
        x = torch.randn(m, k, device=dev).to(torch.bfloat16)
        y = fm.matmul(x, parts, n, k).float().cpu()
        yr = x.float().cpu() @ ref.T
        err = ((y - yr).abs().max() / yr.abs().max()).item()
        check(err < 1e-2, f"{tn}: matmul M={m} vs fp32 reference (rel max err {err:.1e})")
    for m, cfg in ((5, (16, 16, 4)), (40, (32, 32, 4)), (70, (64, 64, 8))):
        if tn == "q8_0" and cfg[0] > 32:      # not in kquant.ROUTES (shared memory: 80 KiB > 64 KiB)
            continue
        x = torch.randn(m, k, device=dev).to(torch.bfloat16)
        y = fm.matmul_large(x, parts, n, k, cfg).float().cpu()
        yr = x.float().cpu() @ ref.to(torch.bfloat16).float().T
        err = ((y - yr).abs().max() / yr.abs().max()).item()
        check(err < 1e-2, f"{tn}: matmul_large M={m} {cfg} vs reference (rel max err {err:.1e})")

# Q / K rows: llama.cpp's converter (convert_hf_to_gguf.LlamaModel.permute) stored HF rows permuted; with
# permute=heads the kernels must give the rows back in HF order (decode, rows, GEMV)
heads, hd, k = 4, 16, 512
n = heads * hd
for tn in ("q4_k", "q6_k"):
    raw = random_blocks(tn, n, k)                  # the file's (permuted) rows
    ref_file = torch.from_numpy(gq.dequantize(raw, QTYPE[tn]).reshape(n, k).astype(np.float32))
    # llama.cpp: file = hf.reshape(heads, 2, hd/2, k).swapaxes(1, 2): file row f holds HF row held[f]
    held = torch.arange(n).reshape(heads, 2, hd // 2).transpose(1, 2).reshape(n)
    ref_hf = ref_file[torch.argsort(held)]                 # HF row R = file row argsort(held)[R]
    perm = np.arange(n, dtype=np.float32)[:, None].repeat(2, 1)
    check(np.array_equal(_unpermute_rows(perm.reshape(heads, 2, hd // 2, 2).swapaxes(1, 2).reshape(n, 2), heads)[:, 0],
                         np.arange(n)), "un-permutation inverts llama.cpp's permute")
    p = {kk: (v.to(dev) if isinstance(v, torch.Tensor) else v) for kk, v in parts_from_raw(tn, raw, (n, k), permute=heads).items()}
    out = torch.empty(n * k, dtype=torch.bfloat16, device=dev)
    w = FORMATS[tn].decode(p, n, k, out).float().cpu()
    check(torch.equal(w, ref_hf.to(torch.bfloat16).float()), f"{tn}: permuted Q / K decoded in HF row order")
    x = torch.randn(1, k, device=dev).to(torch.bfloat16)
    y = FORMATS[tn].matmul(x, p, n, k).float().cpu()
    yr = x.float().cpu() @ ref_hf.T
    check(((y - yr).abs().max() / yr.abs().max()).item() < 1e-2, f"{tn}: permuted Q / K GEMV in HF row order")
print("-> all passed" if not fails else f"-> FAILED: {fails}")
raise SystemExit(1 if fails else 0)

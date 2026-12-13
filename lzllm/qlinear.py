"""Linear layer over a (possibly compressed) BF16 weight.

fmt "raw" : plain BF16 weight, torch matmul
fmt "zn4" : speed pillar   (fused decode for M <= FUSED_MAX_M = 16 tokens, else decode to scratch + GEMM)
fmt "eh"  : capacity pillar (same dispatch)
Weights may live on a GPU or in pinned host memory (offload): then `stage()` copies the parts into
a device staging slot before use.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .kernels import FORMATS, kquant, tuning

# up to this many tokens the fused GEMV (ZN4 / EH; tl.dot pads to 16 rows, spec/SPEC_45_small_m_gemv.md);
# 0 = always decode + GEMM (debug, bit-exact vs HF)
FUSED_MAX_M = int(__import__("os").environ.get("LZLLM_FUSED_MAX_M", "16"))
KQ_MAX_M = min(FUSED_MAX_M, 8)      # GGUF k-quants keep their threshold (maintenance only, SPEC_32 §0)


class Scratch:
    """Per-device BF16 buffer for decode-then-GEMM (prefill).

    The engine reserves it for the largest decoder-layer linear. A larger weight (lm_head with
    LZLLM_FUSED_MAX_M=0, e.g. 248k x 2048 = 970 MiB on Qwen3.5) gets a transient buffer that is freed
    after its GEMM instead of growing the reserved one for the rest of the run; the planner reserves
    room for it on the head GPU only in that mode (placement.head_decode_bytes)."""
    _bufs: dict[torch.device, torch.Tensor] = {}

    @classmethod
    def get(cls, device: torch.device, numel: int) -> torch.Tensor:
        b = cls._bufs.get(device)
        if b is None:
            b = cls._bufs[device] = torch.empty(numel, dtype=torch.bfloat16, device=device)
        elif b.numel() < numel:
            b = torch.empty(numel, dtype=torch.bfloat16, device=device)
        return b

    @classmethod
    def reserve(cls, device: torch.device, numel: int) -> None:
        b = cls._bufs.get(device)
        if b is None or b.numel() < numel:
            cls._bufs[device] = None                  # free the smaller one first
            cls._bufs[device] = torch.empty(numel, dtype=torch.bfloat16, device=device)


class QLinear:
    def __init__(self, fmt: str, shape: tuple[int, int], parts: dict[str, torch.Tensor], bias: torch.Tensor | None = None):
        self.fmt = fmt
        self.n, self.k = shape
        self.parts = parts          # fmt raw: {"w": tensor}
        self.bias = bias
        if fmt == "eh" and "_rowbase" not in parts:     # host-side flag, avoids a device sync per call
            parts["_rowbase"] = bool(parts["rbase"].any())

    @property
    def device(self) -> torch.device:
        return next(iter(self.parts.values())).device

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for name, t in self.parts.items() if not name.startswith("_")) + \
            (self.bias.numel() * self.bias.element_size() if self.bias is not None else 0)

    def to(self, device, non_blocking: bool = False, pin: bool = False) -> "QLinear":
        def mv(t):
            t = t.to(device, non_blocking=non_blocking)
            return t.pin_memory() if pin and t.device.type == "cpu" else t
        parts = {k: (mv(v) if not k.startswith("_") else v) for k, v in self.parts.items()}
        return QLinear(self.fmt, (self.n, self.k), parts, mv(self.bias) if self.bias is not None else None)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        x2 = x.reshape(-1, self.k)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        m = x2.shape[0]
        if self.fmt == "raw":
            y = F.linear(x2, self.parts["w"], self.bias)
        elif self.fmt in kquant.FMT_ID:          # GGUF k-quants: GEMV / fused GEMM / decode + GEMM by M
            mod = FORMATS[self.fmt]
            r = kquant.route(x2.device, self.fmt, m, KQ_MAX_M)
            if r == "gemv":
                y = mod.matmul(x2, self.parts, self.n, self.k)
            elif r is not None:
                y = mod.matmul_large(x2, self.parts, self.n, self.k, cfg=r)
            else:
                y = F.linear(x2, mod.decode(self.parts, self.n, self.k, Scratch.get(x2.device, self.n * self.k)))
            if self.bias is not None:
                y = y + self.bias
        else:
            mod = FORMATS[self.fmt]
            if m <= FUSED_MAX_M and (m <= 8 or self.fmt != "zn4" or m <= tuning.zn4_dot_max_m(x2.device)):
                y = mod.matmul(x2, self.parts, self.n, self.k)
                if self.bias is not None:
                    y = y + self.bias
            else:
                # prefill: ZN4 decode fused into tl.dot where it is faster on this GPU for this M
                # (kernels.tuning.MM_DEFAULTS); FUSED_MAX_M=0 keeps decode + BF16 GEMM (bit-exact vs HF)
                cfg = tuning.get_mm(x2.device, m) if self.fmt == "zn4" and FUSED_MAX_M > 0 and self.n % 16 == 0 \
                    else None
                if cfg is not None:
                    y = mod.matmul_large(x2, self.parts, self.n, self.k, cfg=cfg)
                    if self.bias is not None:
                        y = y + self.bias
                else:
                    w = mod.decode(self.parts, self.n, self.k, Scratch.get(x2.device, self.n * self.k))
                    y = F.linear(x2, w, self.bias)
        return y.view(*shp[:-1], self.n)

    @staticmethod
    def merge(qs: list["QLinear"]) -> "QLinear | None":
        """Stack linears sharing the input (q|k|v, gate|up) into one along N; None if not mergeable."""
        fmt, k = qs[0].fmt, qs[0].k
        if any(q.fmt != fmt or q.k != k for q in qs) or fmt not in ("raw", "zn4"):
            return None
        n = sum(q.n for q in qs)
        if fmt == "raw":
            parts = {"w": torch.cat([q.parts["w"] for q in qs]).contiguous()}
        else:
            parts = FORMATS["zn4"].concat([q.parts for q in qs])
        bias = None
        if any(q.bias is not None for q in qs):
            bias = torch.cat([q.bias if q.bias is not None else torch.zeros(q.n, dtype=torch.bfloat16, device=q.device)
                              for q in qs]).contiguous()
        return QLinear(fmt, (n, k), parts, bias)

    def dense(self) -> torch.Tensor:
        """Decoded BF16 weight (fresh tensor)."""
        if self.fmt == "raw":
            return self.parts["w"]
        out = torch.empty(self.n * self.k, dtype=torch.bfloat16, device=self.device)
        return FORMATS[self.fmt].decode(self.parts, self.n, self.k, out)


class QEmbedding:
    """Embedding table, raw BF16, ZN4 or a GGUF k-quant (only the looked-up rows are decoded, on the GPU)."""

    def __init__(self, fmt: str, shape: tuple[int, int], parts: dict[str, torch.Tensor]):
        if parts.get("w") is None and fmt == "raw":
            raise ValueError("raw embedding without weight")
        self.fmt, (self.n, self.k), self.parts = fmt, shape, parts
        if fmt != "raw" and not hasattr(FORMATS.get(fmt), "rows"):
            raise ValueError(f"embedding format {fmt} not supported")
        if fmt != "raw" and next(iter(parts.values())).device.type == "cpu":
            # host-resident embedding (offload): keep it decoded, the CPU has no ZN4 / k-quant kernel
            self.fmt, self.parts = "raw", {"w": _dense_cpu(fmt, shape, parts)}

    @property
    def device(self) -> torch.device:
        return next(v for v in self.parts.values() if isinstance(v, torch.Tensor)).device

    def __call__(self, idx: torch.Tensor) -> torch.Tensor:
        if self.fmt == "raw":
            return F.embedding(idx, self.parts["w"])
        return FORMATS[self.fmt].rows(self.parts, idx, self.n, self.k).view(*idx.shape, self.k)

    def as_linear(self) -> QLinear:
        """The same table as an output layer (tied embeddings): ZN4 runs the fused GEMV."""
        return QLinear(self.fmt, (self.n, self.k), self.parts)

    def to(self, dev) -> "QEmbedding":
        from . import gpu
        e = QEmbedding.__new__(QEmbedding)
        e.fmt, e.n, e.k = self.fmt, self.n, self.k
        e.parts = {kk: (gpu.move(v, dev) if isinstance(v, torch.Tensor) else v) for kk, v in self.parts.items()}
        return e

    @property
    def nbytes(self) -> int:
        return sum(v.numel() * v.element_size() for v in self.parts.values() if isinstance(v, torch.Tensor))


def _dense_cpu(fmt: str, shape: tuple[int, int], parts: dict[str, torch.Tensor]) -> torch.Tensor:
    """Decode a ZN4 / k-quant table on GPU 0 in row blocks and return it on the host."""
    n, k = shape
    dev = torch.device("cuda", 0)
    gp = {kk: (v.to(dev) if isinstance(v, torch.Tensor) else v) for kk, v in parts.items()}
    out = torch.empty(n, k, dtype=torch.bfloat16)
    step = 4096
    for a in range(0, n, step):
        ids = torch.arange(a, min(n, a + step), device=dev)
        out[a:a + len(ids)] = FORMATS[fmt].rows(gp, ids, n, k).cpu()
    return out



def load_embedding(meta: dict, parts: dict, dev) -> QEmbedding:
    """QEmbedding from a manifest entry and its loaded parts; dev "host"/"cpu" keeps it (decoded) in host memory."""
    host = str(dev) in ("host", "cpu")
    shape = tuple(meta["shape"])
    if meta["fmt"] == "raw":
        w = parts["w"]
        w = w if w.dtype == torch.bfloat16 else w.to(torch.bfloat16)
        return QEmbedding("raw", shape, {"w": w if host else w.to(dev)})
    if host:
        return QEmbedding(meta["fmt"], shape, {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in parts.items()})
    return QEmbedding(meta["fmt"], shape, {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in parts.items()})

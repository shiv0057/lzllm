"""Routed experts of one offloaded MoE layer in page-locked host memory, in expert slots
(spec/SPEC_40_host_expert_offload.md).

Every expert's gate_up and down parts sit in one slot of S bytes, at the same offsets in every slot (each
part 256-byte aligned; variable-length parts reserve the layer's longest), encoded on their own as in the
checkpoint. The slotted grouped GEMV (eh / zn4 grouped_gemv(slot=S)) then runs the k picked experts in one
launch per projection, either
  * zerocopy: reading the host buffer directly over PCIe (no copy, no host sync), or
  * staged:   after copying the k picked slots (one transfer each) into a GPU buffer,
both bit-identical to the per-expert matmul. Prefill copies the slot of every hit expert in one transfer.

LZLLM_HOST_EXPERTS: auto (default: time both on each compute GPU at load), zerocopy, staged, loop (the
previous per-part copy loop, for A/B).
"""
from __future__ import annotations

import os
import time

import torch

from . import gpu
from .kernels import eh, zn4
from .qlinear import QLinear

MODE = os.environ.get("LZLLM_HOST_EXPERTS", "auto")
ALIGN = 256
_MOD = {"eh": eh, "zn4": zn4}
_staging: dict[torch.device, torch.Tensor] = {}
_mode: dict[torch.device, str] = {}       # auto: chosen mode per compute GPU


def _tensors(p: dict) -> list[str]:
    return [k for k, v in p.items() if isinstance(v, torch.Tensor)]


def eligible(ex: list[tuple[QLinear, QLinear]]) -> bool:
    """One ZN4-RS / EH v2 format per projection, identical part sets (EH lane-length layout, ZN4 tiling)."""
    if MODE == "loop" or not ex:
        return False
    for which in (0, 1):
        qs = [pair[which] for pair in ex]
        if qs[0].fmt not in _MOD or any(q.fmt != qs[0].fmt or (q.n, q.k) != (qs[0].n, qs[0].k) for q in qs):
            return False
        keys = sorted(_tensors(qs[0].parts))
        if any(sorted(_tensors(q.parts)) != keys or bool(q.parts.get("_tiled")) != bool(qs[0].parts.get("_tiled"))
               for q in qs):
            return False
        if any(q.bias is not None for q in qs):
            return False
    return True


class HostExperts:
    def __init__(self, ex: list[tuple[QLinear, QLinear]]):
        self.E = len(ex)
        self.fmt = (ex[0][0].fmt, ex[0][1].fmt)
        self.n = (ex[0][0].n, ex[0][1].n)
        self.k = (ex[0][0].k, ex[0][1].k)
        self.flags = []          # per projection: non-tensor parts (_tiled, _rowbase)
        self.off: list[dict[str, tuple[int, torch.dtype]]] = []
        self.shapes: list[list[dict[str, torch.Size]]] = []
        s = 0
        for which in (0, 1):
            qs = [pair[which] for pair in ex]
            off = {}
            for key in sorted(_tensors(qs[0].parts)):
                nb = max(q.parts[key].numel() * q.parts[key].element_size() for q in qs)
                off[key] = (s, qs[0].parts[key].dtype)
                s += (nb + 3 * 4 + ALIGN - 1) // ALIGN * ALIGN      # + 3 words: EH reads up to 2 past a lane
            fl = {}
            if qs[0].parts.get("_tiled"):
                fl["_tiled"] = True
            if self.fmt[which] == "eh":
                fl["_rowbase"] = any(eh._rowbase(q.parts) for q in qs)
            self.off.append(off)
            self.flags.append(fl)
            self.shapes.append([{key: q.parts[key].shape for key in off} for q in qs])
        self.S = s
        self.buf = gpu.pinned(self.E * s)
        for e, pair in enumerate(ex):
            for which in (0, 1):
                for key, (o, dt) in self.off[which].items():
                    t = pair[which].parts[key].contiguous().view(-1)
                    self.buf[e * s + o: e * s + o + t.numel() * t.element_size()].copy_(t.view(torch.uint8))
        self._host_parts = [self._parts(self.buf, which) for which in (0, 1)]

    @property
    def nbytes(self) -> int:
        return self.E * self.S

    def _parts(self, base: torch.Tensor, which: int) -> dict:
        """Parts of projection `which` over a uint8 buffer of slots: slot 0's regions (kernel base pointers of
        the slotted launch, which moves them by gi[j] * S)."""
        out = dict(self.flags[which])
        for key, (o, dt) in self.off[which].items():
            out[key] = base[o: self.S].view(dt)
        return out

    # ---- decode: the k picked experts, one launch per projection
    def prepare(self, ids: torch.Tensor, device: torch.device):
        """ids: sorted expert ids [k] on `device`. Returns (gate_up parts, down parts, gi, slot) for
        grouped_gemv(..., gi, ..., slot=slot)."""
        mode = MODE if MODE in ("zerocopy", "staged") else _mode.get(device, "zerocopy")
        if mode == "zerocopy":
            return self._host_parts[0], self._host_parts[1], ids, self.S
        k = ids.numel()
        st = _staging.get(device)
        if st is None or st.numel() < k * self.S:
            st = _staging[device] = torch.empty(k * self.S, dtype=torch.uint8, device=device)
        src, dst = self.buf.view(self.E, self.S), st[: k * self.S].view(k, self.S)
        lst = ids.tolist()
        j = 0
        while j < k:                     # one transfer per run of consecutive ids
            r = 1
            while j + r < k and lst[j + r] == lst[j] + r:
                r += 1
            dst[j: j + r].copy_(src[lst[j]: lst[j] + r], non_blocking=True)
            j += r
        gi = torch.arange(k, dtype=ids.dtype, device=device)
        return self._parts(st, 0), self._parts(st, 1), gi, self.S

    def grouped(self, x: torch.Tensor, gu_parts, dn_parts, gi, slot: int, act) -> torch.Tensor:
        """[k, hidden]: down(act(gate_up(x))) of the prepared experts."""
        gu = _MOD[self.fmt[0]].grouped_gemv(x, gu_parts, gi, self.n[0], self.k[0], slot=slot)
        return _MOD[self.fmt[1]].grouped_gemv(act(gu), dn_parts, gi, self.n[1], self.k[1], slot=slot)

    # ---- prefill: one expert at a time
    def expert(self, e: int, device: torch.device) -> tuple[QLinear, QLinear]:
        """Expert e on `device` (its slot copied in one transfer; QLinears over views of the copy)."""
        g = self.buf[e * self.S: (e + 1) * self.S].to(device, non_blocking=True)
        return tuple(QLinear(self.fmt[w], (self.n[w], self.k[w]), self._slot_parts(g, w, e)) for w in (0, 1))

    def _slot_parts(self, g: torch.Tensor, which: int, e: int) -> dict:
        out = dict(self.flags[which])
        for key, (o, dt) in self.off[which].items():
            shp = self.shapes[which][e][key]
            out[key] = g[o: o + shp.numel() * dt.itemsize].view(dt).view(shp)
        return out


def choose(layers: list, act, iters: int = 5) -> dict[torch.device, str]:
    """auto: time zerocopy and staged decode on one offloaded layer per compute GPU and keep the faster."""
    if MODE != "auto":
        return {}
    seen = {}
    for layer in layers:
        h = getattr(layer, "host", None)
        if h is None or layer.device in seen:
            continue
        dev = layer.device
        x = torch.randn(1, h.k[0], device=dev).to(torch.bfloat16) * 0.1
        g = torch.Generator().manual_seed(0)
        sets = [torch.randperm(h.E, generator=g)[:8].sort().values.to(dev) for _ in range(iters + 2)]
        t = {}
        for m in ("zerocopy", "staged"):
            _mode[dev] = m
            for i, ids in enumerate(sets):
                if i == 2:
                    torch.cuda.synchronize(dev)
                    t0 = time.perf_counter()
                h.grouped(x, *h.prepare(ids, dev), act)
            torch.cuda.synchronize(dev)
            t[m] = time.perf_counter() - t0
        _mode[dev] = min(t, key=t.get)
        seen[dev] = f"{_mode[dev]} (zerocopy {t['zerocopy'] / iters * 1e3:.2f} ms, staged {t['staged'] / iters * 1e3:.2f} ms)"
    return seen

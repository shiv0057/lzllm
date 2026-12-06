"""`lzllm export`: rebuild the original checkpoint from a compressed model, byte for byte.

compress records, for every source safetensors file, its header (verbatim), size and SHA-256, and for every
source tensor where it went (`manifest["source_map"]`): a whole lzllm tensor, rows a:b of one (expert gate /
up merged into gate_up), or a stack of per-expert tensors (Qwen3.5 [E, N, K]). Tensors the engine does not
use (vision tower, MTP head) are stored as `_src/<name>`. The other files of the source directory are in
`<model>/source/`.

export writes each file as: 8-byte header length, the recorded header, then every tensor's bytes at its
recorded offset (ZN4 / EH decoded on the GPU: exact), hashing as it goes, and compares size and SHA-256 with
the source. `check=True` only hashes (nothing written): proof that the source can be deleted.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Callable

import torch
from safetensors import safe_open

from . import gpu
from .qlinear import QLinear
from .store import CompressedModel

_DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
       "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
       "BOOL": torch.bool, "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2}


def restorable(cm: CompressedModel) -> bool:
    return "source_files" in cm.manifest and "source_map" in cm.manifest


class _Reader:
    def __init__(self, cm: CompressedModel, device: str):
        self.cm, self.device, self.h = cm, device, {}

    def tensor(self, name: str) -> torch.Tensor:
        meta = self.cm.manifest["tensors"][name]
        if "ref" in meta:              # referenced in the source checkpoint (LZLLM_NGRAM_REF=1)
            with safe_open(meta["ref"]["file"], framework="pt") as rf:
                return rf.get_tensor(meta["ref"]["key"])
        f = self.h.get(meta["file"])
        if f is None:
            f = self.h[meta["file"]] = safe_open(str(self.cm.path / meta["file"]), framework="pt")
        dev = "cpu" if meta["fmt"] == "raw" else self.device
        parts = {p: f.get_tensor(f"{name}::{p}").to(dev) for p in meta["parts"]}
        if meta["fmt"] == "raw":
            return parts["w"]
        if meta.get("layout") == "t16":
            parts["_tiled"] = True
        return QLinear(meta["fmt"], tuple(meta["shape"]), parts).dense().view(*meta["shape"]).cpu()

    def close(self):
        self.h.clear()


def _source_tensor(rd: _Reader, pieces: list, dtype: str, shape: list) -> torch.Tensor:
    if len(pieces) == 1 and pieces[0][1] == "all":
        t = rd.tensor(pieces[0][0])
    elif all(isinstance(p[1], list) and p[1][0] == "rows" for p in pieces):
        name, (_, a, b) = pieces[0]
        t = rd.tensor(name)[a:b]
    elif all(isinstance(p[1], list) and p[1][0] == "expert" for p in pieces):
        t = torch.stack([rd.tensor(n) for n, _ in sorted(pieces, key=lambda p: p[1][1])])
    else:
        raise ValueError(f"unknown source map entry {pieces}")
    t = t.contiguous()
    if t.dtype != _DT.get(dtype, t.dtype) or list(t.shape) != list(shape):
        raise ValueError(f"rebuilt tensor {t.dtype} {list(t.shape)} != source {dtype} {shape}")
    return t


def export(cm: CompressedModel, out: Path | None, device: str = "cuda:0", check: bool = False,
           cb: Callable[[str, int, int], None] | None = None) -> dict:
    """Rebuild the source checkpoint into `out` (or only verify, check=True). Returns
    {"ok": bool, "files": {name: {"ok", "sha256", ...}}}; on success the manifest is marked `source_verified`
    (what `lzllm rm` of the source requires)."""
    if not restorable(cm):
        raise ValueError(f"{cm.name}: compressed before export support (no source map); compress it again "
                         f"from the source to make it restorable")
    gpu.init()
    sf, smap = cm.manifest["source_files"], cm.manifest["source_map"]
    if any(isinstance(pc, list) and pc[0] in ("mxfp4", "expert_deint")
           for keys in smap.values() for ents in keys.values() for _, pc in ents):
        raise ValueError("export of MXFP4 models (gpt-oss) is not supported yet: the expert rows were reordered "
                         "(spec/SPEC_38_gpt_oss.md)")
    rd = _Reader(cm, device)
    if out is not None and not check:
        out.mkdir(parents=True, exist_ok=True)
    total = sum(len(json.loads(m["header"])) - ("__metadata__" in json.loads(m["header"])) for m in sf.values())
    done, result = 0, {"ok": True, "files": {}}
    for fn, meta in sf.items():
        hdr = meta["header"].encode("utf-8")
        assert len(hdr) == meta["header_len"]
        info = {k: v for k, v in json.loads(meta["header"]).items() if k != "__metadata__"}
        base = 8 + len(hdr)
        h = hashlib.sha256()
        fh = None if check else open(out / fn, "wb")
        head = len(hdr).to_bytes(8, "little") + hdr
        h.update(head)
        if fh: fh.write(head)
        pos = base
        for key, ti in sorted(info.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            a, b = ti["data_offsets"]
            if base + a < pos:
                raise ValueError(f"{fn}: overlapping tensors at {key}")
            if base + a > pos:            # padding between tensors (not written by safetensors, but allowed)
                pad = bytes(base + a - pos)
                h.update(pad)
                if fh: fh.write(pad)
            t = _source_tensor(rd, smap[fn][key], ti["dtype"], ti["shape"])
            buf = t.view(torch.uint8).reshape(-1).numpy().tobytes() if t.numel() else b""
            if len(buf) != b - a:
                raise ValueError(f"{fn}: {key}: {len(buf)} bytes, header says {b - a}")
            h.update(buf)
            if fh: fh.write(buf)
            pos = base + b
            done += 1
            if cb: cb(fn, done, total)
        if fh: fh.close()
        rd.close()
        ok = h.hexdigest() == meta["sha256"] and pos == meta["size"]
        result["files"][fn] = {"ok": ok, "sha256": h.hexdigest(), "expected": meta["sha256"], "size": pos}
        result["ok"] &= ok
    if out is not None and not check:
        for name in cm.manifest.get("source_other_files", []):
            shutil.copy2(cm.path / "source" / name, out / name)
    if result["ok"]:
        cm.manifest["source_verified"] = time.strftime("%Y-%m-%d %H:%M:%S")
    else:                       # a stale mark must not let `lzllm rm` delete the source
        cm.manifest.pop("source_verified", None)
    (cm.path / "manifest.json").write_text(json.dumps(cm.manifest, indent=1))
    return result

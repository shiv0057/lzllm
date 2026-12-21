"""Lossless compression of a Hugging Face BF16 checkpoint into a lzllm model directory.

Policies (design doc §7.6):
  speed    : every linear weight as ZN4-RS (1.33x, fused kernels faster than BF16 at batch 1..8)
  capacity : every linear weight as EH (~1.48x, slower)
  balanced : ZN4-RS, switching tensors to EH until the loaded weights fit `budget_bytes`, largest
             saving per byte read per token first: a routed MoE expert is read by top_k / E of the tokens,
             so its EH decode costs that much less than a dense tensor's (spec/SPEC_20_moe_compression.md)
The token embedding is ZN4 in every policy (the engine decodes only the looked-up rows). Norms, biases and
non-BF16 tensors are stored raw. Encoding runs on a GPU.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from . import gpu
from .kernels import eh, zn4
from .store import FORMAT_VERSION, META_FILES, meta_dir

LINEAR_KEYS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head",
               "in_proj_qkv", "in_proj_z", "out_proj")      # last three: Qwen3.5 Gated DeltaNet
SHARD_BYTES = 2 << 30


@dataclass
class Progress:
    phase: str          # "scan" | "encode" | "done"
    done: int
    total: int
    tensor: str = ""
    message: str = ""


EMBED = "model.embed_tokens.weight"


def _is_embed(name: str, t_shape, dtype) -> bool:
    return name == EMBED and dtype in (torch.bfloat16, "BF16") and zn4.supported(tuple(t_shape))


def _is_linear(name: str, t_shape, dtype) -> bool:
    return name.endswith(".weight") and len(t_shape) == 2 and any(k in name for k in LINEAR_KEYS)


_HANDLES: dict[str, object] = {}
_FILE_OF: dict[int, str] = {}        # id(handle) -> source file name
DROPPED = "_src/"                    # prefix of source tensors the engine does not use (vision tower, MTP head):
                                     # stored anyway, so `lzllm export` can rebuild the whole checkpoint


class _Src:
    """One output tensor: a checkpoint tensor, or one expert of a stacked [E, N, K] expert tensor."""
    _last: tuple = (None, None)       # (key, tensor) of the stacked tensor being split

    def __init__(self, f, key: str, expert: int | None = None):
        self.f, self.key, self.expert = f, key, expert

    def origin(self) -> list[tuple[str, str, object]]:
        """[(source file, source key, piece)] this tensor is made of; piece: "all", ("rows", a, b) = rows a:b
        of this tensor are the whole source tensor, ("expert", e) = this tensor is [e] of the source tensor."""
        if isinstance(self.key, tuple):
            out, r = [], 0
            for f, k in self.key:
                n = f.get_slice(k).get_shape()[0]
                out.append((_FILE_OF[id(f)], k, ("rows", r, r + n)))
                r += n
            return out
        if self.expert is not None:
            return [(_FILE_OF[id(self.f)], self.key, ("expert", self.expert))]
        return [(_FILE_OF[id(self.f)], self.key, "all")]

    def get_slice(self, _name=None):
        return self

    def get_shape(self):
        if isinstance(self.key, tuple):        # rows of several tensors concatenated (expert gate | up)
            shp = [list(f.get_slice(k).get_shape()) for f, k in self.key]
            return [sum(s[0] for s in shp), *shp[0][1:]]
        shp = list(self.f.get_slice(self.key).get_shape())
        return shp[1:] if self.expert is not None else shp

    def get_dtype(self):
        if isinstance(self.key, tuple):
            return self.key[0][0].get_slice(self.key[0][1]).get_dtype()
        return self.f.get_slice(self.key).get_dtype()

    def get_tensor(self, _name=None) -> torch.Tensor:
        if isinstance(self.key, tuple):
            return torch.cat([f.get_tensor(k) for f, k in self.key])
        if self.expert is None:
            return self.f.get_tensor(self.key)
        if _Src._last[0] != (id(self.f), self.key):
            _Src._last = (None, None)                    # free the previous stack first
            _Src._last = ((id(self.f), self.key), self.f.get_tensor(self.key))
        return _Src._last[1][self.expert]


class _MxSrc:
    """One expert of a gpt-oss MXFP4 expert stack (`..._blocks` [E, N, K/32, 16] + `..._scales` [E, N, K/32]):
    the `mxfp4` rows of kquant ([scale, qs[16]] per 32 elements, bits unchanged). gate_up rows are interleaved
    gate / up in the checkpoint and come out gate first (spec/SPEC_38_gpt_oss.md)."""

    def __init__(self, f, blocks: str, scales: str, expert: int, deinterleave: bool):
        self.f, self.blocks, self.scales, self.expert, self.deint = f, blocks, scales, expert, deinterleave

    def origin(self):
        return [(_FILE_OF[id(self.f)], self.blocks, ("mxfp4", self.expert)),
                (_FILE_OF[id(self.f)], self.scales, ("mxfp4", self.expert))]

    def get_slice(self, _name=None):
        return self

    def get_shape(self):
        _, n, g, _ = self.f.get_slice(self.blocks).get_shape()
        return [n, g * 32]

    def get_dtype(self):
        return "MXFP4"

    def packed_bytes(self) -> int:
        n, k = self.get_shape()
        return n * -(-k // 256) * 136          # rows padded to whole 256-element steps (kquant.mxfp4_pack)

    def get_tensor(self, _name=None) -> torch.Tensor:
        from .kernels.kquant import mxfp4_pack
        b = self.f.get_slice(self.blocks)[self.expert]
        sc = self.f.get_slice(self.scales)[self.expert]
        if self.deint:
            perm = torch.cat([torch.arange(0, b.shape[0], 2), torch.arange(1, b.shape[0], 2)])
            b, sc = b[perm], sc[perm]
        return mxfp4_pack(b, sc)


class _BiasSrc(_Src):
    """One expert's row of a stacked [E, N] expert bias; gate_up rows gate first, as _MxSrc."""

    def __init__(self, f, key: str, expert: int, deinterleave: bool):
        super().__init__(f, key, expert)
        self.deint = deinterleave

    def origin(self):
        return [(_FILE_OF[id(self.f)], self.key, ("expert_deint" if self.deint else "expert", self.expert))]

    def get_tensor(self, _name=None) -> torch.Tensor:
        t = super().get_tensor()
        return torch.cat([t[0::2], t[1::2]]) if self.deint else t


GEMMA_DROP = ("vision_tower.", "multi_modal_projector.", "model.vision_tower.", "model.multi_modal_projector.",
              "model.vision_adapter.", "model.vision_projection.")     # + Muse-Glimmer's (spec/SPEC_52)
GEMMA_RENAME = (("language_model.model.", "model."), ("model.language_model.", "model."), ("language_model.lm_head.", "lm_head."))


def _iter_tensors(src: Path):
    """(name, tensor source, path) for every tensor the model uses; handles stay open (cached).

    Qwen3.5-MoE checkpoints: the vision tower and MTP head are dropped, `model.language_model.` becomes
    `model.`, and each stacked expert tensor `...mlp.experts.gate_up_proj` [E, 2I, H] / `down_proj` [E, H, I]
    becomes one 2-D weight per expert (`...mlp.experts.<e>.gate_up_proj.weight`), so every expert is its own
    compressed matrix that can be computed (or staged from host memory) on its own.

    Tensors the text model does not use are kept as `_src/<checkpoint name>` (never loaded by the engine).

    Qwen3-MoE / Mixtral checkpoints: `block_sparse_moe` becomes `mlp`, and each expert's gate_proj / up_proj
    (w1 / w3) become one `...mlp.experts.<e>.gate_up_proj.weight` (rows concatenated, gate first), down_proj
    (w2) `...down_proj.weight`: the layout of the Qwen3.5 experts, so the same grouped kernels apply."""
    import json
    import re
    from . import moe
    from .qwen35 import is_qwen35, source_rename
    cfg = json.loads((src / "config.json").read_text()) if (src / "config.json").exists() else {}
    q35 = is_qwen35(cfg)
    is_moe = moe.is_moe(cfg)
    from .model import TEXT_OF_MM
    gemma_mm = (cfg.get("architectures") or ["?"])[0] in TEXT_OF_MM       # Gemma 3 / Muse-Glimmer multimodal
    ex_re = re.compile(r"(.*\.mlp\.experts)\.(\d+)\.(\w+)\.weight$")
    mtp_re = re.compile(r"model\.layers\.(\d+)\.")
    n_main = cfg.get("num_hidden_layers", 1 << 30) if cfg.get("num_nextn_predict_layers") else 1 << 30
    pending: dict = {}
    out = []
    for p in sorted(src.glob("*.safetensors")):
        f = _HANDLES.get(str(p))
        if f is None:
            f = _HANDLES[str(p)] = safe_open(str(p), framework="pt")
        _FILE_OF[id(f)] = p.name
        for k in f.keys():
            if is_moe:
                name = moe.source_rename(k)
                lm = mtp_re.match(name)
                if lm and int(lm.group(1)) >= n_main:       # GLM-4-MoE MTP layer (not run): kept for export only
                    out.append((DROPPED + k, _Src(f, k), p)); continue
                m = ex_re.match(name)
                role = m and moe.EXPERT_ROLE.get(m.group(3))
                if role == "down":
                    out.append((f"{m.group(1)}.{m.group(2)}.down_proj.weight", _Src(f, k), p))
                elif role:
                    got = pending.setdefault((m.group(1), m.group(2)), {})
                    got[role] = (f, k)
                    if len(got) == 2:
                        out.append((f"{m.group(1)}.{m.group(2)}.gate_up_proj.weight",
                                    _Src(None, (got["gate"], got["up"])), p))
                elif name.endswith(("_proj_blocks", "_proj_scales", "_proj_bias")) and ".mlp.experts." in name:
                    base, which = name.rsplit(".", 1)              # gpt-oss: MXFP4 stacks + bias [E, N]
                    which, part = which.rsplit("_", 1)
                    deint = which == "gate_up_proj"
                    E = f.get_slice(k).get_shape()[0]
                    for e in range(E):
                        if part == "blocks":
                            out.append((f"{base}.{e}.{which}.weight",
                                        _MxSrc(f, k, k[:-len("blocks")] + "scales", e, deint), p))
                        elif part == "bias":
                            out.append((f"{base}.{e}.{which}.bias", _BiasSrc(f, k, e, deint), p))
                elif name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):     # stacked [E, N, K]
                    base, which = name.rsplit(".", 1)
                    for e in range(f.get_slice(k).get_shape()[0]):
                        out.append((f"{base}.{e}.{which}.weight", _Src(f, k, e), p))
                else:
                    out.append((name, _Src(f, k), p))
                continue
            if gemma_mm:        # Gemma 3 / Muse-Glimmer multimodal checkpoint: the text model only
                if k.startswith(GEMMA_DROP):
                    out.append((DROPPED + k, _Src(f, k), p)); continue
                name = k
                for a_, b_ in GEMMA_RENAME:
                    if name.startswith(a_):
                        name = b_ + name[len(a_):]
                        break
                out.append((name, _Src(f, k), p)); continue
            if not q35:
                out.append((k, _Src(f, k), p)); continue
            name = source_rename(k)
            if name is None:
                out.append((DROPPED + k, _Src(f, k), p)); continue
            if name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
                base, which = name.rsplit(".", 1)
                for e in range(f.get_slice(k).get_shape()[0]):
                    out.append((f"{base}.{e}.{which}.weight", _Src(f, k, e), p))
            else:
                out.append((name, _Src(f, k), p))
    return out


def safetensors_header(p: Path) -> tuple[int, str]:
    with open(p, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        return n, fh.read(n).decode("utf-8")


def source_files(src: Path) -> dict:
    """{file name: {size, sha256, header}} of every safetensors file: what `lzllm export` rebuilds and checks."""
    import hashlib
    out = {}
    for p in sorted(src.glob("*.safetensors")):
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            while chunk := fh.read(64 << 20):
                h.update(chunk)
        n, header = safetensors_header(p)
        out[p.name] = {"size": p.stat().st_size, "sha256": h.hexdigest(), "header_len": n, "header": header}
    return out


def _to_gpu(t: torch.Tensor, device) -> torch.Tensor:
    """Copy an mmap-backed safetensors tensor to the GPU without leaking host memory.

    On ROCm, H2D copies straight from the (MAP_PRIVATE) mmap leave an anonymous copy of the pages
    alive for as long as the file stays open (the handles are cached), so compressing a model larger
    than host RAM ran into swap. Staging through an ordinary host buffer avoids it."""
    return t.clone().to(device)


def _hist_rows(w: torch.Tensor, chunk_elems: int = 1 << 24) -> torch.Tensor:
    """Per-row histogram of the BF16 exponents, in row chunks: done in one go, the int64 index and
    int32 temporaries take 16 B per weight (Qwen3-4B embedding: ~6 GiB, OOM on an 8 GiB GPU)."""
    h = torch.zeros(w.shape[0], 256, dtype=torch.int32, device=w.device)
    step = max(1, chunk_elems // max(1, w.shape[1]))
    for r in range(0, w.shape[0], step):
        e = ((w[r:r + step].view(torch.int16).to(torch.int32) >> 7) & 0xFF).long()
        h[r:r + step].scatter_add_(1, e, torch.ones_like(e, dtype=torch.int32))
    return h


def estimate(src: Path, device="cuda:0", cb: Callable[[Progress], None] | None = None) -> dict:
    """Per-tensor size estimates {name: {"raw", "zn4", "eh"}} (bytes) without encoding."""
    gpu.init()
    names = [k for k, _, _ in _iter_tensors(src)]
    out = {}
    for i, (k, f, _) in enumerate(_iter_tensors(src)):
        sl = f.get_slice(k)
        shape, dt = tuple(sl.get_shape()), sl.get_dtype()
        nbytes = 2 * int(torch.tensor(shape).prod()) if dt == "BF16" else None
        e = {"raw": nbytes, "zn4": None, "eh": None, "shape": list(shape),
             "bytes": f.packed_bytes() if isinstance(f, _MxSrc) else int(torch.tensor(shape).prod()) * _DTYPE_BYTES.get(dt, 2)}
        if nbytes is not None and (_is_linear(k, shape, dt) or _is_embed(k, shape, dt)):
            w = _to_gpu(f.get_tensor(k), device)
            if zn4.supported(shape):
                e["zn4"] = zn4.estimate_nbytes(_hist_rows(w), shape[1])
            if eh.supported(shape):
                e["eh"] = eh.plan(w)[1]
            del w
        out[k] = e
        if cb: cb(Progress("scan", i + 1, len(names), k))
    return out


def read_fraction(config: dict) -> Callable[[str], float]:
    """Share of the tokens that read tensor `name` at decode: top_k / E for a routed MoE expert, else 1."""
    import re
    t = config.get("text_config", config)
    e, k = t.get("num_experts") or t.get("num_local_experts"), t.get("num_experts_per_tok")
    if not e or not k:
        return lambda name: 1.0
    pat = re.compile(r"\.(mlp|block_sparse_moe)\.experts\.\d+\.")
    return lambda name: k / e if pat.search(name) else 1.0


def choose(est: dict, policy: str, budget_bytes: int | None = None,
           frac: Callable[[str], float] | None = None) -> dict[str, str]:
    def nb(e, fmt):
        return e[fmt] if e[fmt] is not None else None
    fmts = {}
    for k, e in est.items():
        if k == EMBED and e["zn4"] is not None:
            fmts[k] = "zn4"
        elif e["zn4"] is None and e["eh"] is None:
            fmts[k] = "raw"
        elif policy == "capacity":
            fmts[k] = "eh" if e["eh"] is not None else "zn4"
        else:
            fmts[k] = "zn4" if e["zn4"] is not None else "eh"
    if policy == "balanced":
        if budget_bytes is None:
            raise ValueError("balanced policy needs a budget")
        total, units = _balanced_steps(est, fmts, frac)
        for ks in units:
            if total <= budget_bytes: break
            total -= _saving(est, ks)
            for k in ks:
                fmts[k] = "eh"
    return fmts


_DTYPE_BYTES = {"F64": 8, "I64": 8, "F32": 4, "I32": 4, "BF16": 2, "F16": 2, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
AUTO_CTX = 8192          # /load default


class _Sketch:
    """Stand-in for a CompressedModel that placement can plan from: manifest tensors + config only."""
    def __init__(self, est: dict, fmts: dict, config: dict):
        self.config, self.path = config, None
        self.manifest = {"tensors": {
            k: {"fmt": fmts[k], "shape": e["shape"],
                "nbytes": e[fmts[k]] if fmts[k] != "raw" and e[fmts[k]] is not None else e["bytes"]}
            for k, e in est.items() if not k.startswith(DROPPED)}}


def planning_gpus() -> list:
    """GPUs as /load would use them, with the VRAM this process holds right now (a loaded model, the estimate's
    cache) counted as free: default order (SPEC_26), usable + torch.cuda.memory_reserved."""
    import dataclasses
    from .hwprofile import default_gpus
    return default_gpus([dataclasses.replace(g, usable=g.usable + torch.cuda.memory_reserved(g.index))
                         for g in gpu.list_gpus()])


def auto_budget(est: dict, config: dict, gpus=None, ctx: int = AUTO_CTX) -> tuple[int, bool]:
    """Largest balanced budget whose loaded weights fit the GPUs without offload (spec/SPEC_25_auto_budget.md).

    Returns (budget_bytes, fits); fits is False when even all-EH needs host offload (budget 0 = all EH)."""
    from .placement import make_plan
    if gpus is None:
        gpus = planning_gpus()
    gpus = [g for g in gpus if g.supported]
    if not gpus:
        raise ValueError("no supported GPU to size the budget for; pass --budget <GiB>")
    frac = read_fraction(config)

    def fits(b):
        return make_plan(_Sketch(est, choose(est, "balanced", b, frac), config), gpus, ctx, False).fits
    # the VRAM a plan needs is not monotone in the budget (a mixed q|k|v group is not merged and needs a
    # smaller prefill scratch), so try every step of `choose`, from all ZN4-RS down to all EH
    total, units = _balanced_steps(est, choose(est, "speed"), frac)
    for ks in [[]] + units:
        total -= _saving(est, ks)
        if fits(total):
            return total, True
    return 0, False


_EXPERT_LAYER = re.compile(r"^(.*\.(?:mlp|block_sparse_moe)\.experts)\.\d+\.")


def _saving(est, ks): return sum(est[k]["zn4"] - est[k]["eh"] for k in ks)


def _balanced_steps(est: dict, fmts: dict, frac=None) -> tuple[int, list[list[str]]]:
    """Speed-policy loaded total and the units (tensor groups) balanced switches to EH, in order."""
    # tensors the engine never loads (DROPPED: vision tower, MTP head; kept for `lzllm export`) cost no VRAM
    # and no decode time: always the smaller EH, and not counted against the budget (= loaded weights)
    for k in fmts:
        if k.startswith(DROPPED) and fmts[k] == "zn4" and est[k]["eh"] is not None:
            fmts[k] = "eh"
    def size_of(k): return est[k][fmts[k]] if fmts[k] != "raw" else (est[k]["raw"] or 0)
    total = sum(size_of(k) for k in fmts if not k.startswith(DROPPED))
    f = frac or (lambda name: 1.0)
    # a layer's routed experts switch together: the grouped expert GEMV (moe.py / qwen35.py) needs every
    # expert of the layer in one format, a mixed layer falls back to a per-expert loop (half the decode speed)
    units: dict[str, list[str]] = {}
    for k in fmts:
        if fmts[k] == "zn4" and est[k]["eh"] is not None and k != EMBED:
            m = _EXPERT_LAYER.search(k)
            units.setdefault(m[1] if m else k, []).append(k)
    return total, sorted(units.values(), key=lambda ks: _saving(est, ks) / f(ks[0]), reverse=True)


def compress(src: Path, out: Path, policy: str = "speed", budget_bytes: int | None = None, device: str = "cuda:0",
             cb: Callable[[Progress], None] | None = None, source_name: str | None = None) -> Path:
    gpu.init()
    t0 = time.time()
    if policy == "balanced":
        est = estimate(src, device, cb)
        cfg = json.loads((src / "config.json").read_text()) if (src / "config.json").exists() else {}
        budget_auto = budget_bytes is None
        if budget_auto:
            budget_bytes, ok = auto_budget(est, cfg)
            if cb: cb(Progress("scan", 1, 1, "", f"budget {budget_bytes / 2**30:.1f} GiB (auto)"
                               + ("" if ok else ": does not fit in VRAM even as all EH, needs host offload")))
        fmts = choose(est, policy, budget_bytes, read_fraction(cfg))
    else:
        fmts, budget_auto = None, False
    out.mkdir(parents=True, exist_ok=True)
    extra = meta_dir(source_name or src.name)
    for fn in META_FILES:
        if (src / fn).exists():
            shutil.copy2(src / fn, out / fn)
        elif (extra / fn).exists():
            shutil.copy2(extra / fn, out / fn)
    compat = src / "tokenizer-compat"       # Qwen4: tiktoken tokenizer (remote code) at the root, the same BPE as
    if not (out / "tokenizer.json").exists() and (compat / "tokenizer.json").exists():   # tokenizer.json + Jinja here
        for fn in META_FILES:
            if (compat / fn).exists():
                shutil.copy2(compat / fn, out / fn)
    if not (out / "tokenizer.json").exists() and not (out / "tokenizer.model").exists():
        raise ValueError(f"{src}: no tokenizer files (import the directory with --repo <org/name> to fetch them)")
    entries = list(_iter_tensors(src))
    manifest = {"format_version": FORMAT_VERSION, "source": source_name or str(src), "policy": policy,
                "budget_bytes": budget_bytes, "tensors": {}, "stats": {}}
    if budget_auto:
        manifest["budget_auto"] = True
    if cb: cb(Progress("scan", 0, 1, "", "hashing the source files"))
    manifest["source_files"] = source_files(src)
    smap: dict = {}
    for k, f, _ in entries:
        for fn, key, piece in f.origin():
            smap.setdefault(fn, {}).setdefault(key, []).append([k, piece])
    manifest["source_map"] = smap
    (out / "source").mkdir(exist_ok=True)
    others = []
    for q in sorted(src.iterdir()):
        if q.is_file() and q.suffix != ".safetensors":
            shutil.copy2(q, out / "source" / q.name)
            others.append(q.name)
    manifest["source_other_files"] = others
    shard, shard_bytes, shard_idx = {}, 0, 1
    stats = {"raw_bytes": 0, "stored_bytes": 0, "count": {"zn4": 0, "eh": 0, "raw": 0}}

    def flush():
        nonlocal shard, shard_bytes, shard_idx
        if shard:
            save_file(shard, str(out / f"weights-{shard_idx:05d}.safetensors"))
            shard, shard_bytes, shard_idx = {}, 0, shard_idx + 1

    ngram_ref = os.environ.get("LZLLM_NGRAM_REF", "0") == "1"
    for i, (k, f, _) in enumerate(entries):
        org = f.origin()
        if ngram_ref and ".ngram_embedding.shard_" in k and len(org) == 1 and org[0][2] == "all":
            # Qwen4 n-gram table (raw, ~41 GB): referenced in the source file instead of copied (the source
            # checkpoint must stay; spec/SPEC_30_qwen4_moe.md §5)
            sl = f.f.get_slice(f.key)
            shape, dt = list(sl.get_shape()), sl.get_dtype()
            nb = math.prod(shape) * 2
            manifest["tensors"][k] = {"fmt": "raw", "shape": shape, "dtype": {"BF16": "bfloat16"}.get(dt, dt),
                                      "ref": {"file": str((src / org[0][0]).resolve()), "key": org[0][1]},
                                      "parts": ["w"], "nbytes": nb}
            stats["raw_bytes"] += nb; stats["count"]["raw"] += 1
            if cb: cb(Progress("encode", i + 1, len(entries), k, "raw (referenced)"))
            continue
        t = f.get_tensor(k)
        if isinstance(f, _MxSrc):             # gpt-oss experts: MXFP4 blocks as they are
            parts = {"blk": t}
            fname = f"weights-{shard_idx:05d}.safetensors"
            shard[f"{k}::blk"] = t
            manifest["tensors"][k] = {"fmt": "mxfp4", "shape": f.get_shape(), "dtype": "mxfp4", "file": fname,
                                      "parts": ["blk"], "nbytes": t.numel()}
            stats["raw_bytes"] += t.numel(); stats["stored_bytes"] += t.numel()
            stats["count"]["mxfp4"] = stats["count"].get("mxfp4", 0) + 1
            shard_bytes += t.numel()
            if shard_bytes >= SHARD_BYTES:
                flush()
            if cb: cb(Progress("encode", i + 1, len(entries), k, "mxfp4"))
            continue
        if fmts is not None:
            fmt = fmts[k]
        elif policy == "none":
            fmt = "raw"
        elif _is_embed(k, tuple(t.shape), t.dtype):
            fmt = "zn4"
        elif t.dtype == torch.bfloat16 and _is_linear(k, tuple(t.shape), t.dtype):
            order = ("eh", "zn4") if policy == "capacity" else ("zn4", "eh")
            fmt = next((m for m in order if {"zn4": zn4, "eh": eh}[m].supported(tuple(t.shape))), "raw")
        else:
            fmt = "raw"
        if fmt == "raw":
            parts = {"w": t.contiguous()}
        else:
            w = _to_gpu(t, device)
            enc = {"zn4": zn4, "eh": eh}[fmt].encode(w)
            if fmt == "zn4":
                enc = zn4.tile(enc, *t.shape)
            parts = {p: v.cpu() for p, v in enc.items() if not p.startswith("_")}
            del w, enc
        stored = sum(v.numel() * v.element_size() for v in parts.values())
        fname = f"weights-{shard_idx:05d}.safetensors"
        for p, v in parts.items():
            shard[f"{k}::{p}"] = v
        manifest["tensors"][k] = {"fmt": fmt, "shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""),
                                  "file": fname, "parts": list(parts), "nbytes": stored}
        if fmt == "zn4":
            manifest["tensors"][k]["layout"] = zn4.LAYOUT_TILED
        stats["raw_bytes"] += t.numel() * t.element_size(); stats["stored_bytes"] += stored; stats["count"][fmt] += 1
        shard_bytes += stored
        if shard_bytes >= SHARD_BYTES:
            flush()
        if cb: cb(Progress("encode", i + 1, len(entries), k, f"{fmt} {t.numel()*t.element_size()/max(stored,1):.3f}x"))
    flush()
    stats["ratio"] = stats["raw_bytes"] / max(stats["stored_bytes"], 1)
    stats["seconds"] = time.time() - t0
    manifest["stats"] = stats
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    if cb: cb(Progress("done", len(entries), len(entries), "", f"{stats['ratio']:.3f}x in {stats['seconds']:.0f}s"))
    return out

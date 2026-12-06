"""GGUF files (llama.cpp's format): read the header, map tensors to HF names, and hand out the raw blocks.

lzllm runs a GGUF model as it is (its weights are already quantized, lossy: lzllm's lossless compression does
not apply). `lzllm import-gguf` writes a model directory (~/.lzllm/models/<name>/) whose manifest points into
the .gguf file, plus config.json and the tokenizer from the matching HF repository; the engine then loads it
like a compressed model, with QLinear formats "q4_k" / "q5_k" / "q6_k" / "q8_0" (kernels/kquant.py).

Supported here: architecture "llama" (Llama 2 / 3.x, Mistral-style), tensor types F32, F16, BF16, Q8_0, Q4_K,
Q5_K, Q6_K (what the Q4_K_M / Q5_K_M / Q6_K / Q8_0 files use). Quantized tensors are loaded zero-copy: the
blocks go to the GPU as they are in the file and the kernels unpack them. Q / K projection rows are stored
permuted by llama.cpp's converter (RoPE on adjacent pairs); the kernels read them in HF order (manifest
"permute": heads), so the engine's HF-style RoPE applies. Spec: spec/SPEC_19_gguf_kquant.md.

GGUF layout (v2 / v3): magic "GGUF", version u32, n_tensors u64, n_kv u64, metadata KV pairs, tensor infos
(name, n_dims, dims (innermost first), ggml type u32, offset u64), then the data, aligned to
general.alignment (32).
"""
from __future__ import annotations

import json
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# ggml types: (name, block size in elements, bytes per block)
TYPES = {0: ("f32", 1, 4), 1: ("f16", 1, 2), 8: ("q8_0", 32, 34), 12: ("q4_k", 256, 144), 13: ("q5_k", 256, 176),
         14: ("q6_k", 256, 210), 10: ("q2_k", 256, 84), 11: ("q3_k", 256, 110), 23: ("iq4_xs", 256, 136),
         30: ("bf16", 1, 2), 20: ("iq4_nl", 32, 18), 7: ("q5_1", 32, 24)}
TYPE_NAMES = {2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1", 9: "q8_1", 10: "q2_k", 11: "q3_k", 15: "q8_k",
              16: "iq2_xxs", 17: "iq2_xs", 18: "iq3_xxs", 19: "iq1_s", 20: "iq4_nl", 21: "iq3_s", 22: "iq2_s",
              23: "iq4_xs", 29: "iq1_m"}

KQUANT = ("q8_0", "q4_k", "q5_k", "q6_k", "q2_k", "q3_k", "iq4_xs", "iq4_nl", "q5_1")
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


@dataclass
class TensorInfo:
    name: str
    shape: tuple[int, ...]        # torch order (outermost first): a linear weight is (out, in)
    type: int
    offset: int                   # absolute file offset
    nbytes: int

    @property
    def type_name(self) -> str:
        return TYPES[self.type][0] if self.type in TYPES else TYPE_NAMES.get(self.type, f"type{self.type}")


class GGUF:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._f = open(self.path, "rb")
        self.mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.pos = 0
        if self._read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        self.version = self._u("<I")
        if self.version < 2:
            raise ValueError(f"{path}: GGUF version {self.version} not supported")
        nt, nkv = self._u("<Q"), self._u("<Q")
        self.meta: dict = {}
        for _ in range(nkv):
            k = self._str()
            self.meta[k] = self._value(self._u("<I"))
        infos = []
        for _ in range(nt):
            name = self._str()
            nd = self._u("<I")
            dims = [self._u("<Q") for _ in range(nd)]
            t = self._u("<I")
            off = self._u("<Q")
            infos.append((name, tuple(reversed(dims)), t, off))
        align = int(self.meta.get("general.alignment", 32))
        base = (self.pos + align - 1) // align * align
        self.tensors: dict[str, TensorInfo] = {}
        for name, shape, t, off in infos:
            n = int(np.prod(shape)) if shape else 1
            nb = n // TYPES[t][1] * TYPES[t][2] if t in TYPES else 0
            self.tensors[name] = TensorInfo(name, shape, t, base + off, nb)

    # ------------------------------------------------------------------ header parsing
    def _read(self, n: int) -> bytes:
        b = self.mm[self.pos:self.pos + n]
        self.pos += n
        return b

    def _u(self, fmt: str):
        v = struct.unpack_from(fmt, self.mm, self.pos)[0]
        self.pos += struct.calcsize(fmt)
        return v

    def _str(self) -> str:
        return self._read(self._u("<Q")).decode("utf-8", errors="replace")

    def _value(self, t: int):
        if t in _SCALAR:
            return self._u(_SCALAR[t])
        if t == 8:
            return self._str()
        if t == 9:
            et, n = self._u("<I"), self._u("<Q")
            if et in _SCALAR and et != 7:          # numeric arrays (token scores / types): skip quickly
                size = struct.calcsize(_SCALAR[et])
                if n > 4096:
                    self.pos += size * n
                    return f"<array of {n}>"
                return [self._u(_SCALAR[et]) for _ in range(n)]
            vals = [self._value(et) for _ in range(n)]
            return vals if n <= 4096 else f"<array of {n}>"
        raise ValueError(f"GGUF metadata type {t}")

    # ------------------------------------------------------------------ data
    def raw(self, name: str) -> np.ndarray:
        ti = self.tensors[name]
        return np.frombuffer(self.mm, dtype=np.uint8, count=ti.nbytes, offset=ti.offset)

    def close(self) -> None:
        self.mm.close()
        self._f.close()


# ---------------------------------------------------------------------- names
_LAYER = {"attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
          "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
          "ffn_down": "mlp.down_proj", "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm"}
_TOP = {"token_embd": "model.embed_tokens", "output_norm": "model.norm", "output": "lm_head"}


# Gemma 3: four norms per layer (llama.cpp's ffn_norm is the pre-feed-forward norm there)
_LAYER_ARCH = {"gemma3": {**_LAYER, "ffn_norm": "pre_feedforward_layernorm",
                          "post_attention_norm": "post_attention_layernorm",
                          "post_ffw_norm": "post_feedforward_layernorm"}}
# llama.cpp's converter stored these norms as 1 + w (Gemma3RMSNorm scales by 1 + w); the import subtracts it
NORM_SHIFT = {"gemma3": 1.0}


def hf_name(name: str, arch: str = "llama") -> str | None:
    """GGUF tensor name -> HF name (None: not used, e.g. rope_freqs, which config.json's rope_scaling covers)."""
    stem, _, suffix = name.rpartition(".")
    if stem in _TOP:
        return f"{_TOP[stem]}.{suffix}"
    p = stem.split(".")
    layer = _LAYER_ARCH.get(arch, _LAYER)
    if len(p) == 3 and p[0] == "blk" and p[2] in layer:
        return f"model.layers.{p[1]}.{layer[p[2]]}.{suffix}"
    return None


# ---------------------------------------------------------------------- repacking for the kernels
def _unpermute_rows(a: np.ndarray, heads: int) -> np.ndarray:
    """Rows of a Q / K projection back to HF order. llama.cpp's converter did
    w.reshape(heads, 2, d/2, k).swapaxes(1, 2): row (h, j, t) <- HF row (h, t, j)."""
    n = a.shape[0]
    d = n // heads
    return np.ascontiguousarray(a.reshape(heads, d // 2, 2, -1).swapaxes(1, 2).reshape(n, -1))


def parts_of(g: GGUF, name: str, permute: int = 0) -> dict[str, torch.Tensor]:
    """Parts of a tensor (CPU tensors). permute: number of heads of a Q / K projection stored permuted by
    llama.cpp's converter (0 = not permuted).

      q4_k / q5_k / q6_k / q8_0  {"blk": u8 [n, row bytes]: the file's blocks, a view of the mmap (zero-copy),
                                  "_perm": head_dim if permuted else 0 (the kernels read rows in HF order)}
      f32 / f16 / bf16           {"w": tensor} (norms; F16 / BF16 linears are cast to BF16 by the engine,
                                  a permuted one is un-permuted here)
    """
    ti = g.tensors[name]
    return parts_from_raw(ti.type_name, g.raw(name), ti.shape, permute)


def parts_from_raw(tn: str, raw: np.ndarray, shape: tuple, permute: int = 0) -> dict[str, torch.Tensor]:
    """parts_of() on the raw bytes of one tensor (type name tn, torch-order shape)."""
    import warnings
    if tn in ("f32", "f16", "bf16"):
        dt = {"f32": np.float32, "f16": np.float16, "bf16": np.uint16}[tn]
        a = raw.view(dt).reshape(shape)
        if permute:
            a = _unpermute_rows(a, permute)
        t = torch.from_numpy(np.array(a))
        return {"w": t.view(torch.bfloat16) if tn == "bf16" else t}
    if tn not in KQUANT:
        raise ValueError(f"GGUF type {tn} not supported (supported: F32, F16, BF16, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS)")
    n, k = shape
    _, bs, bb = next(v for v in TYPES.values() if v[0] == tn)
    if k % 256:
        raise ValueError(f"GGUF {tn} tensor with {k} columns: the kernels need a multiple of 256")
    with warnings.catch_warnings():            # the mmap is read-only; the tensor is only copied from
        warnings.simplefilter("ignore", UserWarning)
        blk = torch.from_numpy(raw.reshape(n, k // bs * bb))
    return {"blk": blk, "_perm": n // permute if permute else 0}


def part_bytes(ti: TensorInfo) -> int:
    """Bytes of parts_of() for this tensor once loaded (the planner's size)."""
    if ti.type_name in ("f32", "f16"):          # loaded as BF16
        return int(np.prod(ti.shape)) * 2
    return ti.nbytes


# ---------------------------------------------------------------------- import
def _check_config(g: GGUF, cfg: dict) -> list[str]:
    cfg = cfg.get("text_config", cfg)
    arch = g.meta.get("general.architecture")
    m = lambda k: g.meta.get(f"{arch}.{k}")       # noqa: E731
    want = {"block_count": cfg.get("num_hidden_layers"), "embedding_length": cfg.get("hidden_size"),
            "attention.head_count": cfg.get("num_attention_heads"),
            "attention.head_count_kv": cfg.get("num_key_value_heads", cfg.get("num_attention_heads")),
            "feed_forward_length": cfg.get("intermediate_size")}
    return [f"{k}: gguf {m(k)} vs config.json {v}" for k, v in want.items() if m(k) is not None and v is not None and m(k) != v]


def _hf_files(hf: str | Path, files: list[str]) -> Path:
    """A directory with `files` of the HF model `hf` (a directory, or a repo id: downloaded to a temp dir)."""
    src = Path(hf).expanduser()
    if src.is_dir():
        return src
    from huggingface_hub import hf_hub_download
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    for f in files:
        try:
            hf_hub_download(str(hf), f, local_dir=tmp)
        except Exception:
            if f == "config.json":
                raise
    return tmp


QWEN_LINEAR = {"qwen4exp": ("Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM"),
               "qwen35moe": ("Qwen3_5MoeForConditionalGeneration", "Qwen3_5MoeForCausalLM")}


def _import_qwen4(file: Path, hf: str | Path, name: str | None, cb=None, arch: str = "qwen4exp") -> Path:
    """Qwen4-MoE (llama.cpp "qwen4exp", SPEC_31) and Qwen3.5-MoE ("qwen35moe", SPEC_36): weights re-laid out to
    HF order (gguf_qwen4.py)."""
    import shutil
    from .gguf_qwen4 import import_qwen4
    from .store import META_FILES, models_dir
    compat = [f"tokenizer-compat/{f}" for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")]
    src = _hf_files(hf, ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                         "chat_template.jinja", *compat])
    cfg = json.loads((src / "config.json").read_text())
    if (cfg.get("architectures") or [""])[0] not in QWEN_LINEAR[arch]:
        raise ValueError(f"config.json architecture {cfg.get('architectures')} does not match a {arch} GGUF")
    name = name or file.name.split("-0000")[0].removesuffix(".gguf")
    out = models_dir() / name
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} exists (lzllm rm {name} first)")
    out.mkdir(parents=True, exist_ok=True)
    try:
        man = import_qwen4(file, cfg, out, cb)
        if man.pop("out_proj_vtiled"):
            cfg.get("text_config", cfg)["lzllm_out_proj_vtiled"] = True
        for d in (src, src / "tokenizer-compat"):        # the root tokenizer of Qwen4 is tiktoken (remote code)
            for f in META_FILES:
                if (d / f).exists() and f != "config.json":
                    shutil.copy2(d / f, out / f)
        if not (out / "tokenizer.json").exists():
            raise ValueError(f"{hf}: no tokenizer.json (tokenizer-compat/)")
        (out / "config.json").write_text(json.dumps(cfg, indent=1))
        count: dict = {}
        for t in man["tensors"].values():
            count[t["fmt"]] = count.get(t["fmt"], 0) + 1
        size = sum(Path(f).stat().st_size for f in man["gguf_files"])
        stored = sum(t["nbytes"] for t in man["tensors"].values())
        man.update({"format_version": 1, "source": str(hf), "policy": "gguf", "gguf_arch": arch,
                    "stats": {"count": count, "ratio": 0, "gguf_bytes": size, "stored_bytes": stored}})
        (out / "manifest.json").write_text(json.dumps(man, indent=1))
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    return out


HF_ARCH = {"llama": ("LlamaForCausalLM", "MistralForCausalLM"), "qwen2": ("Qwen2ForCausalLM",),
           "qwen3": ("Qwen3ForCausalLM",), "qwen3moe": ("Qwen3MoeForCausalLM",), "glm4moe": ("Glm4MoeForCausalLM",),
           "gemma3": ("Gemma3ForCausalLM", "Gemma3ForConditionalGeneration")}


def _import_moe(file: Path, hf: str | Path, name: str | None, cb=None, arch: str = "qwen3moe") -> Path:
    """Qwen3-MoE / GLM-4-MoE: weights re-laid out to HF names (gguf_qwen4.import_moe, SPEC_34 / SPEC_39)."""
    import shutil
    from .gguf_qwen4 import import_moe
    from .store import META_FILES, models_dir
    src = _hf_files(hf, ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
                         "special_tokens_map.json"])
    cfg = json.loads((src / "config.json").read_text())
    if (cfg.get("architectures") or [""])[0] not in HF_ARCH[arch]:
        raise ValueError(f"config.json architecture {cfg.get('architectures')} does not match a {arch} GGUF")
    g = GGUF(file)
    nl = cfg["num_hidden_layers"] + (cfg.get("num_nextn_predict_layers") or 0 if arch == "glm4moe" else 0)
    bad = _check_config(g, {k: v for k, v in cfg.items() if k not in ("intermediate_size", "num_hidden_layers")})
    if g.meta.get(f"{arch}.block_count") not in (None, nl, cfg["num_hidden_layers"]):
        bad.append(f"block_count: gguf {g.meta.get(f'{arch}.block_count')} vs config.json {nl}")
    ne = cfg.get("num_experts") or cfg.get("num_local_experts") or cfg.get("n_routed_experts")
    if g.meta.get(f"{arch}.expert_count") not in (None, ne):
        bad.append(f"expert_count: gguf {g.meta.get(f'{arch}.expert_count')} vs config.json {ne}")
    g.close()
    if bad:
        raise ValueError("config.json does not match the GGUF file: " + "; ".join(bad))
    name = name or file.name.split("-0000")[0].removesuffix(".gguf")
    out = models_dir() / name
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} exists (lzllm rm {name} first)")
    out.mkdir(parents=True, exist_ok=True)
    try:
        man = import_moe(file, cfg, out, cb, arch)
        for f in META_FILES:
            if (src / f).exists() and f != "config.json":
                shutil.copy2(src / f, out / f)
        if "lm_head.weight" in man["tensors"]:
            cfg["tie_word_embeddings"] = False
        (out / "config.json").write_text(json.dumps(cfg, indent=1))
        count: dict = {}
        for t in man["tensors"].values():
            count[t["fmt"]] = count.get(t["fmt"], 0) + 1
        man.update({"format_version": 1, "source": str(hf), "policy": "gguf", "gguf_arch": arch,
                    "stats": {"count": count, "ratio": 0,
                              "gguf_bytes": sum(Path(f).stat().st_size for f in man["gguf_files"]),
                              "stored_bytes": sum(t["nbytes"] for t in man["tensors"].values())}})
        (out / "manifest.json").write_text(json.dumps(man, indent=1))
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    return out


def import_gguf(file: str | Path, hf: str | Path, name: str | None = None, cb=None) -> Path:
    """Write ~/.lzllm/models/<name>/ for a GGUF file. hf: a directory or an HF repo id with config.json and the
    tokenizer of the same model (GGUF's own tokenizer metadata is not used)."""
    import shutil
    from .store import models_dir
    file = Path(file).resolve()
    g = GGUF(file)
    arch = g.meta.get("general.architecture")
    if arch in QWEN_LINEAR:
        g.close()
        return _import_qwen4(file, hf, name, cb, arch)
    if arch in ("qwen3moe", "glm4moe"):
        g.close()
        return _import_moe(file, hf, name, cb, arch)
    if arch not in HF_ARCH:
        raise ValueError(f"GGUF architecture {arch!r} not supported ({', '.join([*HF_ARCH, *QWEN_LINEAR])})")
    files = ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
             "special_tokens_map.json", "tokenizer.model", "chat_template.jinja"]
    src = Path(hf).expanduser()
    if not src.is_dir():
        from huggingface_hub import hf_hub_download
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        for f in files:
            try:
                hf_hub_download(str(hf), f, local_dir=tmp)
            except Exception:
                if f in ("config.json", "tokenizer.json"):
                    raise
        src = tmp
    cfg = json.loads((src / "config.json").read_text())
    if cfg.get("architectures", [""])[0] not in HF_ARCH[arch]:
        raise ValueError(f"config.json architecture {cfg.get('architectures')} does not match a {arch} GGUF")
    bad = _check_config(g, cfg)
    if bad:
        raise ValueError("config.json does not match the GGUF file: " + "; ".join(bad))
    tc = cfg.get("text_config", cfg)
    heads, kvh = tc["num_attention_heads"], tc.get("num_key_value_heads", tc["num_attention_heads"])
    tensors, count, skipped = {}, {}, []
    for gn, ti in g.tensors.items():
        hn = hf_name(gn, arch)
        if hn is None:
            skipped.append(gn); continue
        tn = ti.type_name
        if tn not in ("f32", "f16", "bf16") and tn not in KQUANT:
            raise ValueError(f"{gn}: GGUF type {tn} not supported")
        fmt = {"f32": "raw", "f16": "raw", "bf16": "raw"}.get(tn, tn)
        perm = 0 if arch != "llama" else heads if hn.endswith("q_proj.weight") else kvh if hn.endswith("k_proj.weight") else 0
        tensors[hn] = {"fmt": fmt, "shape": list(ti.shape), "gguf": gn, "gguf_type": tn, "permute": perm,
                       "nbytes": part_bytes(ti)}
        if arch in NORM_SHIFT and hn.endswith("norm.weight"):
            tensors[hn]["shift"] = -NORM_SHIFT[arch]
        count[tn] = count.get(tn, 0) + 1
    if "lm_head.weight" in tensors:
        cfg["tie_word_embeddings"] = False
    if tensors["model.embed_tokens.weight"]["shape"][0] != tc["vocab_size"]:   # Gemma 3: the converter drops
        tc["vocab_size"] = tensors["model.embed_tokens.weight"]["shape"][0]   # the unused (OOV) rows
    name = name or file.stem
    out = models_dir() / name
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        if (src / f).exists():
            shutil.copy2(src / f, out / f)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    raw_bytes = sum(int(np.prod(t["shape"])) * 2 for t in tensors.values())
    man = {"format_version": 1, "source": cfg.get("_name_or_path", name), "policy": "gguf", "gguf": str(file),
           "tensors": tensors, "skipped": skipped,
           "stats": {"count": count, "ratio": raw_bytes / file.stat().st_size, "file_type": g.meta.get("general.file_type")}}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    g.close()
    return out


_open: dict[str, GGUF] = {}


def load_src(meta: dict) -> dict[str, torch.Tensor]:
    """Parts of a manifest entry that references GGUF bytes (gguf_qwen4._Writer.ref; CPU tensors, copies):
    the rows of each [file, tensor, expert] concatenated; block rows padded with zero blocks to whole
    256-element steps when K is not a multiple of 256 (they decode to 0, kquant._rb)."""
    k = meta["shape"][-1]
    arrs = []
    for f, tname, e in meta["src"]:
        g = _open.get(f) or _open.setdefault(f, GGUF(f))
        ti = g.tensors[tname]
        tn = ti.type_name
        raw = g.raw(tname)
        if tn in KQUANT:
            _, bs, bb = next(v for v in TYPES.values() if v[0] == tn)
            a = raw.reshape(-1, ti.shape[-1] // bs * bb)
            if e is not None:
                rows = ti.shape[-2]
                a = a[e * rows:(e + 1) * rows]
        else:
            dt = {"f32": np.float32, "f16": np.float16, "bf16": np.uint16}[tn]
            a = raw.view(dt).reshape(ti.shape)
            if e is not None:
                a = a[e]
        arrs.append(a)
    tn = meta["gguf_type"]
    if tn in KQUANT:
        blk = np.concatenate(arrs) if len(arrs) > 1 else np.array(arrs[0], copy=True)
        if k % 256:
            _, bs, bb = next(v for v in TYPES.values() if v[0] == tn)
            full = -(-k // 256) * 256 // bs * bb
            blk = np.concatenate([blk, np.zeros((blk.shape[0], full - blk.shape[1]), np.uint8)], 1)
        return {"blk": torch.from_numpy(blk), "_perm": 0}
    a = np.concatenate(arrs) if len(arrs) > 1 else np.array(arrs[0], copy=True)
    t = torch.from_numpy(a).view(torch.bfloat16) if tn == "bf16" else torch.from_numpy(a)
    t = t.reshape(meta["shape"])
    return {"w": t.to(torch.float32 if meta["dtype"] == "float32" else torch.bfloat16)}


def load_parts(manifest: dict, name: str) -> dict[str, torch.Tensor]:
    """CompressedModel.load_parts for a GGUF-backed model (CPU tensors)."""
    f = manifest["gguf"]
    g = _open.get(f) or _open.setdefault(f, GGUF(f))
    meta = manifest["tensors"][name]
    parts = parts_of(g, meta["gguf"], meta.get("permute", 0))
    if meta.get("shift"):
        parts["w"] = (parts["w"].float() + meta["shift"]).to(parts["w"].dtype)
    return parts

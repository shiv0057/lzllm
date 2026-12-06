"""On-disk layout.

$LZLLM_HOME (default ~/.lzllm)
  hf/<org>--<name>/            downloaded Hugging Face snapshots (or any registered local dir)
  models/<name>/               compressed models
    manifest.json              {"format_version", "source", "policy", "tensors": {name: {fmt, shape, dtype, file}}, "stats"}
    config.json, tokenizer files, generation_config.json   (copied from the source)
    weights-00001.safetensors  parts, keyed "<tensor name>::<part>"  (raw tensors: "<name>::w")
The on-disk parts are exactly the in-VRAM representation (no transcoding at load time).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open

FORMAT_VERSION = 1
HOME = Path(os.environ.get("LZLLM_HOME", Path.home() / ".lzllm"))
META_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
              "special_tokens_map.json", "vocab.json", "merges.txt", "tokenizer.model", "chat_template.jinja",
              "chat_template.json", "added_tokens.json")


def hf_dir() -> Path:
    return HOME / "hf"


def models_dir() -> Path:
    return HOME / "models"


def registry_file() -> Path:
    return HOME / "sources.json"


@dataclass
class SourceModel:
    name: str
    path: Path
    size: int
    arch: str

    @staticmethod
    def scan(path: Path) -> "SourceModel | None":
        cfg = path / "config.json"
        if not cfg.exists() or not any(path.glob("*.safetensors")):
            return None
        c = json.loads(cfg.read_text())
        size = sum(p.stat().st_size for p in path.glob("*.safetensors"))
        return SourceModel(path.name, path, size, (c.get("architectures") or [c.get("model_type", "?")])[0])


def list_sources() -> list[SourceModel]:
    paths = [p for p in hf_dir().glob("*") if p.is_dir()] if hf_dir().exists() else []
    if registry_file().exists():
        paths += [Path(p) for p in json.loads(registry_file().read_text())]
    out, seen = [], set()
    for p in paths:
        if p.resolve() in seen: continue
        seen.add(p.resolve())
        s = SourceModel.scan(p)
        if s: out.append(s)
    return sorted(out, key=lambda s: s.name)


def meta_dir(name: str) -> Path:
    return HOME / "meta" / name


def register_source(path: Path, repo_id: str | None = None) -> SourceModel:
    s = SourceModel.scan(path)
    if s is None:
        raise ValueError(f"{path}: no config.json / *.safetensors")
    reg = json.loads(registry_file().read_text()) if registry_file().exists() else []
    if str(path.resolve()) not in reg:
        reg.append(str(path.resolve()))
        HOME.mkdir(parents=True, exist_ok=True)
        registry_file().write_text(json.dumps(reg, indent=1))
    if repo_id and not (path / "tokenizer.json").exists() and not (path / "tokenizer.model").exists():
        from .hub import fetch_meta
        fetch_meta(repo_id, meta_dir(s.name))
    return s


@dataclass
class CompressedModel:
    name: str
    path: Path
    manifest: dict = field(repr=False)

    @property
    def config(self) -> dict:
        return json.loads((self.path / "config.json").read_text())

    @property
    def size(self) -> int:
        if self.manifest.get("gguf"):            # GGUF-backed (lzllm import-gguf): the .gguf file holds the weights
            f = Path(self.manifest["gguf"])
            return f.stat().st_size if f.exists() else 0
        own = sum(p.stat().st_size for p in self.path.glob("weights-*.safetensors"))
        if any("src" in t for t in self.manifest["tensors"].values()):     # references into the .gguf files
            own += sum(Path(f).stat().st_size for f in self.manifest.get("gguf_files", []) if Path(f).exists())
        return own

    @staticmethod
    def open(path: Path) -> "CompressedModel":
        return CompressedModel(path.name, path, json.loads((path / "manifest.json").read_text()))

    def tensor_meta(self, name: str) -> dict:
        return self.manifest["tensors"][name]

    def load_parts(self, name: str, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
        meta = self.manifest["tensors"][name]
        if "ref" in meta:              # referenced in the source checkpoint (LZLLM_NGRAM_REF=1)
            with safe_open(meta["ref"]["file"], framework="pt", device=str(device)) as f:
                return {"w": f.get_tensor(meta["ref"]["key"])}
        if "src" in meta:              # GGUF bytes referenced by the manifest (gguf_qwen4._Writer.ref)
            from .gguf import load_src
            return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in load_src(meta).items()}
        if self.manifest.get("gguf"):
            from .gguf import load_parts
            # .clone() first: the blocks are views of the .gguf mmap, and a direct .to(cuda) makes ROCm pin
            # the file pages (resident memory grows to the file size, see AGENTS.md "Host memory leaks")
            return {k: (v.clone().to(device) if isinstance(v, torch.Tensor) else v)
                    for k, v in load_parts(self.manifest, name).items()}
        out = {}
        with safe_open(str(self.path / meta["file"]), framework="pt", device=str(device)) as f:
            for part in meta["parts"]:
                out[part] = f.get_tensor(f"{name}::{part}")
        if meta.get("layout") == "t16":       # ZN4 sm / nib stored 16x256-tiled (see kernels/zn4.tile)
            out["_tiled"] = True
        return out


def list_compressed() -> list[CompressedModel]:
    if not models_dir().exists():
        return []
    return sorted((CompressedModel.open(p) for p in models_dir().glob("*") if (p / "manifest.json").exists()),
                  key=lambda m: m.name)

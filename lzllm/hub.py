"""Download open-weight models from the Hugging Face Hub into $LZLLM_HOME/hf/."""
from __future__ import annotations

import fnmatch
import threading
import time
from pathlib import Path
from typing import Callable

from huggingface_hub import HfApi, snapshot_download

from .store import hf_dir

PATTERNS = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "tokenizer*"]


def local_name(repo_id: str) -> str:
    return repo_id.replace("/", "--")


def remote_size(repo_id: str, token: str | None = None) -> tuple[int, list[str]]:
    info = HfApi().model_info(repo_id, files_metadata=True, token=token)
    files = [s for s in info.siblings if any(fnmatch.fnmatch(s.rfilename, p) for p in PATTERNS)]
    if not any(s.rfilename.endswith(".safetensors") for s in files):
        raise ValueError(f"{repo_id}: no safetensors weights")
    return sum(s.size or 0 for s in files), [s.rfilename for s in files]


def _dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def download(repo_id: str, cb: Callable[[int, int], None] | None = None, token: str | None = None) -> Path:
    """Blocking download; cb(done_bytes, total_bytes) is called about twice a second."""
    total, _ = remote_size(repo_id, token)
    dest = hf_dir() / local_name(repo_id)
    dest.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            if cb: cb(min(_dir_bytes(dest), total), total)
            time.sleep(0.5)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    try:
        snapshot_download(repo_id, local_dir=dest, allow_patterns=PATTERNS, token=token)
    finally:
        stop.set(); th.join()
    if cb: cb(total, total)
    return dest


META_PATTERNS = ["*.json", "*.txt", "*.jinja", "tokenizer*", "*.model"]


def fetch_meta(repo_id: str, dest: Path, token: str | None = None) -> Path:
    """Tokenizer / chat template / generation config only (for local dirs that have just weights)."""
    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id, local_dir=dest, allow_patterns=META_PATTERNS,
                      ignore_patterns=["*.safetensors", "*.index.json"], token=token)
    return dest

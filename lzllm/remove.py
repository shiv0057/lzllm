"""`lzllm rm` / TUI `/rm`: delete compressed models and source models.

A source model is deleted only when a compressed model can rebuild it byte for byte and that was checked
(`lzllm export --check` or a full export marks the manifest `source_verified`); --force overrides. A source
registered with `lzllm import` (outside ~/.lzllm/hf) is only unregistered: its files are left alone.
Deleting a compressed model that is the last verified copy of a source that is already gone needs --force.

plan_removal() decides (nothing is touched), execute() deletes one planned item: the CLI asks per item,
the TUI shows the whole plan and asks once.
"""
from __future__ import annotations

import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from .store import hf_dir, list_compressed, list_sources, registry_file


@dataclass
class Removal:
    name: str
    kind: str              # "compressed" | "source" | "unregister" | "" (refused / not found)
    path: Path | None
    size: int
    ok: bool               # allowed
    reason: str = ""       # why refused
    note: str = ""         # shown with an allowed item (how to restore it)

    def describe(self) -> str:
        if not self.ok:
            return f"{self.name}: not deleted, {self.reason}"
        what = {"compressed": "compressed model", "source": "source model",
                "unregister": "unregister source (files are kept)"}[self.kind]
        sz = f", {self.size / 2**30:.1f} GiB" if self.kind != "unregister" else ""
        return f"{what} {self.name} ({self.path}{sz})" + (f"; {self.note}" if self.note else "")


def _size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def plan_removal(names: list[str], force: bool = False, keep: set[str] = frozenset()) -> list[Removal]:
    """What deleting `names` (in this order) would do. `keep`: names that must not be deleted (the model
    loaded in the TUI)."""
    comp, srcs = list_compressed(), list_sources()
    gone: set[str] = set()                 # deleted by earlier items of this plan
    out = []
    for name in names:
        cs = [c for c in comp if c.name not in gone]
        ss = [s for s in srcs if s.name not in gone]
        m = next((c for c in cs if c.name == name), None)
        s = next((x for x in ss if x.name in (name, name.replace("/", "--"))), None)
        if name in keep:
            out.append(Removal(name, "", None, 0, False, "it is loaded (/unload first)")); continue
        if m is None and s is None:
            out.append(Removal(name, "", None, 0, False, "not found (list)")); continue
        if m is not None and s is not None:
            out.append(Removal(name, "", None, 0, False, "both a compressed model and a source have this name")); continue
        if m is not None:
            src = m.manifest.get("source")
            others = [c for c in cs if c is not m and c.manifest.get("source") == src and c.manifest.get("source_verified")]
            if (m.manifest.get("source_verified") and not any(x.name == src for x in ss) and not others
                    and not force):
                out.append(Removal(name, "", m.path, 0, False,
                                   f"it is the only verified copy of {src}, whose source files are gone "
                                   f"(export it first, or --force)"))
                continue
            out.append(Removal(name, "compressed", m.path, _size(m.path), True))
            gone.add(m.name)
            continue
        ok = [c.name for c in cs if c.manifest.get("source") == s.name and c.manifest.get("source_verified")]
        if not ok and not force:
            pend = [c.name for c in cs if c.manifest.get("source") == s.name and "source_map" in c.manifest]
            hint = (f"verify first: export {pend[0]} --check" if pend else
                    f"no compressed model can rebuild it: compress {s.name} capacity, then export <model> --check")
            out.append(Removal(s.name, "", s.path, 0, False, f"no verified way to restore it ({hint}; or --force)"))
            continue
        inside = hf_dir().resolve() in s.path.resolve().parents
        if not inside:
            out.append(Removal(s.name, "unregister", s.path, 0, True, note=f"outside {hf_dir()}"))
        else:
            out.append(Removal(s.name, "source", s.path, _size(s.path), True,
                               note=f"restore with: export {ok[0]}" if ok else "NOT restorable (--force)"))
        gone.add(s.name)
    return out


def execute(r: Removal) -> str:
    if not r.ok:
        raise ValueError(r.describe())
    if r.kind == "unregister":
        reg = json.loads(registry_file().read_text()) if registry_file().exists() else []
        reg = [p for p in reg if Path(p).resolve() != r.path.resolve()]
        registry_file().write_text(json.dumps(reg, indent=1))
        return f"unregistered {r.path} (files kept)"
    shutil.rmtree(r.path)
    return f"deleted {r.path} ({r.size / 2**30:.1f} GiB)" + (f"; {r.note}" if r.note else "")


def remove(names: list[str], yes: bool = False, force: bool = False) -> int:
    """CLI: plan, then ask for each allowed item (or -y). Exit status 1 if anything was refused / declined."""
    status = 0
    for r in plan_removal(names, force):
        if not r.ok:
            print(r.describe()); status = 1; continue
        if not yes:
            if not sys.stdin.isatty():
                print(f"{r.name}: not a terminal, pass -y to delete"); status = 1; continue
            if input(f"delete {r.describe()}? [y/N] ").strip().lower() not in ("y", "yes"):
                status = 1; continue
        print(execute(r))
    return status

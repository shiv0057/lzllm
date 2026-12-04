"""lzllm command line.  `lzllm` alone starts the TUI.

  lzllm pull <org/name>                 download from the Hugging Face Hub
  lzllm import <dir> [--repo org/name]  register a local HF model directory (fetch missing tokenizer)
  lzllm list                            sources and compressed models (sizes, free disk space)
  lzllm export <model> [--out DIR] [--check]   rebuild the original checkpoint byte for byte (--check: verify only)
  lzllm rm <name>... [-y] [--force]     delete compressed models / source models (a source only if restorable)
  lzllm compress <source> [--policy speed|balanced|capacity] [--budget-gb X (balanced; default: fit the GPUs here)] [--name N]
  lzllm plan <model> [--gpus 0,1] [--ctx 8192] [--no-offload]
  lzllm run <model> [--prompt ...]      interactive chat (or one prompt) in the terminal
  lzllm bench <model> [--gpus 0]        prefill / decode speed
  lzllm selftest [--gpus 0,1]           kernel correctness on this hardware (no model files needed)
  lzllm tune [--gpus 0] [--keys ...]    tune kernel launch configs for this GPU model (-> tuning.json)
  lzllm serve [--socket PATH]           engine daemon for the Rust front end (protocol: lzllm/serve.py)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _find_source(key: str):
    from .store import SourceModel, list_sources
    p = Path(key)
    if p.exists():
        return SourceModel.scan(p)
    for s in list_sources():
        if s.name == key or s.name == key.replace("/", "--"):
            return s
    raise SystemExit(f"source model not found: {key} (lzllm list / lzllm pull / lzllm import)")


def _find_model(key: str):
    from .store import CompressedModel, list_compressed
    p = Path(key)
    if (p / "manifest.json").exists():
        return CompressedModel.open(p)
    for m in list_compressed():
        if m.name == key:
            return m
    raise SystemExit(f"compressed model not found: {key}")


def _gpus(spec: str | None):
    from .gpu import list_gpus
    g = list_gpus()
    if spec:
        idx = [int(x) for x in spec.split(",")]
        g = [next(x for x in g if x.index == i) for i in idx]
    return g


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="lzllm")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("pull"); p.add_argument("repo")
    p = sub.add_parser("import"); p.add_argument("dir"); p.add_argument("--repo", help="HF repo to fetch missing tokenizer files from")
    sub.add_parser("list")
    p = sub.add_parser("import-gguf", help="register a GGUF file (llama architecture) as a model")
    p.add_argument("file"); p.add_argument("--hf", required=True,
                                           help="HF repo id or directory with config.json + tokenizer of the same model")
    p.add_argument("--name", help="default: the file name without .gguf")
    p = sub.add_parser("export"); p.add_argument("model"); p.add_argument("--out", help="default: ~/.lzllm/hf/<source>")
    p.add_argument("--check", action="store_true", help="rebuild and verify SHA-256 without writing")
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("rm"); p.add_argument("names", nargs="+")
    p.add_argument("-y", "--yes", action="store_true", help="do not ask")
    p.add_argument("--force", action="store_true", help="also delete what cannot be restored")
    p = sub.add_parser("compress"); p.add_argument("source"); p.add_argument("--policy", default="speed",
                                                                              choices=["speed", "balanced", "capacity", "none"])
    p.add_argument("--budget-gb", type=float, help="balanced; default: fit the GPUs here"); p.add_argument("--name"); p.add_argument("--device", default="cuda:0")
    for name in ("plan", "run", "bench"):
        p = sub.add_parser(name); p.add_argument("model"); p.add_argument("--gpus"); p.add_argument("--ctx", type=int, default=8192)
        p.add_argument("--no-offload", action="store_true")
        if name == "run":
            p.add_argument("--prompt"); p.add_argument("--max-tokens", type=int, default=512)
            p.add_argument("--temperature", type=float, default=0.7)
    p = sub.add_parser("selftest"); p.add_argument("--gpus")
    p = sub.add_parser("tune"); p.add_argument("--gpus"); p.add_argument("--keys", nargs="*", help="e.g. zn4.m1 eh.m1")
    sub.add_parser("tui")
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["serve"]:            # own argument parser (lzllm/serve.py)
        from .serve import main as serve_main
        serve_main(argv[1:])
        return
    a = ap.parse_args(argv)

    if a.cmd in (None, "tui"):
        from .tui import run_tui
        run_tui()
        return
    if a.cmd == "selftest":
        from .selftest import selftest
        sys.exit(1 if selftest(_gpus(a.gpus)) else 0)
    if a.cmd == "tune":
        from .selftest import tune
        tune(_gpus(a.gpus), a.keys)
        return
    if a.cmd == "pull":
        from .hub import download
        def cb(d, t): print(f"\r{d/2**30:6.2f} / {t/2**30:.2f} GiB", end="", flush=True)
        print(f"\n-> {download(a.repo, cb)}")
    elif a.cmd == "import":
        from .store import register_source
        print(register_source(Path(a.dir), a.repo))
    elif a.cmd == "import-gguf":
        from .gguf import import_gguf
        print(f"-> {import_gguf(a.file, a.hf, a.name)}")
    elif a.cmd == "list":
        from .listing import model_tables, print_tables
        print_tables(model_tables())
    elif a.cmd == "export":
        from .export import export
        from .store import hf_dir
        m = _find_model(a.model)
        out = None
        if not a.check:
            out = Path(a.out) if a.out else hf_dir() / m.manifest.get("source", m.name)
            if out.exists() and any(out.glob("*.safetensors")):
                raise SystemExit(f"{out} already has safetensors files (use --out, or --check to only verify)")
        def ecb(fn, d, t): print(f"\r[{d}/{t}] {fn:40s}", end="", flush=True)
        try:
            r = export(m, out, a.device, a.check, ecb)
        except ValueError as e:
            raise SystemExit(str(e))
        print()
        for fn, fr in r["files"].items():
            print(f"  {'ok  ' if fr['ok'] else 'FAIL'} {fn}  sha256 {fr['sha256'][:16]}.."
                  + ("" if fr["ok"] else f" expected {fr['expected'][:16]}.."))
        print(("-> identical to the source" + ("" if a.check else f": {out}")) if r["ok"] else "-> MISMATCH")
        sys.exit(0 if r["ok"] else 1)
    elif a.cmd == "rm":
        from .remove import remove
        sys.exit(remove(a.names, a.yes, a.force))
    elif a.cmd == "compress":
        from .compress import compress
        from .store import models_dir
        s = _find_source(a.source)
        name = a.name or f"{s.name}-{a.policy}"
        def cb(pr): print(f"\r[{pr.phase}] {pr.done}/{pr.total} {pr.tensor[:60]:60s} {pr.message}", end="", flush=True)
        out = compress(s.path, models_dir() / name, a.policy, int(a.budget_gb * 2**30) if a.budget_gb else None, a.device, cb,
                       source_name=s.name)
        print(f"\n-> {out}")
    elif a.cmd == "bench":
        from .placement import make_plan
        from .listing import plan_table, print_tables
        from .engine import Engine
        m = _find_model(a.model)
        plan = make_plan(m, _gpus(a.gpus), a.ctx, not a.no_offload)
        print_tables([plan_table(plan)])
        if not plan.fits: return
        if plan.ctx < 512 + 256:
            raise SystemExit(f"bench needs --ctx >= {512 + 256} (prompt up to 512 + 256 decode steps); got {plan.ctx}")
        from .engine import bench
        eng = Engine(m, plan)
        ids = eng.tok.encode("The quick brown fox jumps over the lazy dog. " * 40)[:512]
        try:
            r = bench(eng, ids, 256)
        except ValueError as e:
            raise SystemExit(str(e))
        print(f"  prefill {r['prompt_tokens']} tok: {r['prefill_tps']:.0f} tok/s | decode: {r['decode_tps']:.1f} tok/s "
              f"({r['decode_ms']:.1f} ms/token)")
    elif a.cmd in ("plan", "run"):
        from .placement import make_plan
        from .listing import plan_table, print_tables
        m = _find_model(a.model)
        plan = make_plan(m, _gpus(a.gpus), a.ctx, not a.no_offload)
        print_tables([plan_table(plan)])
        if a.cmd == "plan" or not plan.fits:
            return
        from .engine import Engine, GenParams, GenStats
        eng = Engine(m, plan, lambda i, n, msg: print(f"\rloading {i}/{n} {msg:30s}", end="", flush=True))
        print()
        params = GenParams(max_new_tokens=a.max_tokens, temperature=a.temperature)
        msgs: list[dict] = []
        prompts = [a.prompt] if a.prompt else None
        while True:
            q = prompts.pop(0) if prompts else (None if a.prompt else input("\n>>> "))
            if q is None: break
            if q.strip() in ("/bye", "/exit"): break
            if q.strip() == "/reset": msgs = []; eng.reset(); continue
            msgs.append({"role": "user", "content": q})
            st = GenStats(); text = ""
            for piece in eng.generate(eng.chat_ids(msgs), params, st):
                text += piece; print(piece, end="", flush=True)
            msgs.append({"role": "assistant", "content": text})
            print(f"\n[prefill {st.prompt_tokens} tok {st.prefill_tps:.0f} tok/s | decode {st.new_tokens} tok {st.decode_tps:.1f} tok/s]")
            if a.prompt: break


if __name__ == "__main__":
    main(sys.argv[1:])

"""Headless TUI test of /export, /rm and /list (restore info, disk line) on a tiny model in a temporary LZLLM_HOME.

  python tests/test_tui_export.py [--gpu 0]

/compress a tiny Llama source -> /list shows "export: restorable" -> /export --check marks it verified ->
/rm of the source: answering "n" cancels, "y" deletes -> /rm of the last copy is refused -> /export restores
the source byte for byte -> /rm with -y of the compressed model -> a source with nothing to restore it is
refused; completion offers /export and model names.
"""
import argparse
import asyncio
import filecmp
import os
import shutil
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0)
a = ap.parse_args()
home = Path(tempfile.mkdtemp())
os.environ["LZLLM_HOME"] = str(home)
os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)

import torch                                  # noqa: E402
import transformers as tf                     # noqa: E402
from lzllm.tui import LzllmApp, Prompt        # noqa: E402

REAL_HF = Path.home() / ".lzllm" / "hf"
tok_src = next(p for p in sorted(REAL_HF.glob("*")) if (p / "tokenizer.json").exists())
torch.manual_seed(0)
src = home / "hf" / "tiny"
tf.LlamaForCausalLM(tf.LlamaConfig(vocab_size=1024, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2)).to(torch.bfloat16).save_pretrained(src)
for fn in ("tokenizer.json", "tokenizer_config.json"):
    shutil.copy2(tok_src / fn, src / fn)
orig = Path(tempfile.mkdtemp()) / "tiny"
shutil.copytree(src, orig)
fails = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        fails.append(what)


async def main():
    app = LzllmApp()
    async with app.run_test(size=(160, 50)) as pilot:
        inp = app.query_one(Prompt)
        log = app.query_one("#log")

        def text():
            return "\n".join(str(w.render()) for w in log.children)

        def row(*words):          # a /list row containing all the words (columns, not the old "key: value")
            return any(all(x in ln.split() for x in words) for ln in text().splitlines())

        async def type_(line, enter=True):
            inp.value = line; inp.cursor_position = len(line)
            await pilot.pause(0.2)
            if enter: await pilot.press("enter"); await pilot.pause(0.3)

        async def wait_gpu():
            for _ in range(600):
                await pilot.pause(0.2)
                if "gpu" not in app.busy: return

        for _ in range(60):
            await pilot.pause(0.5)
            if app.gpus is not None: break
        await type_("/compress tiny capacity"); await wait_gpu()
        await type_("/list")
        check(row("tiny-capacity", "restorable") and "RESTORABLE FROM" in text() and "GiB free of" in text(),
              "/list: table headers, restorable model, disk line")
        await type_("/exp", enter=False); await pilot.press("tab")
        check(inp.value == "/export", f"completion '/exp' -> {inp.value!r}")
        await type_("/export tiny-c", enter=False); await pilot.press("tab")
        check(inp.value == "/export tiny-capacity", f"completion model -> {inp.value!r}")
        await type_("/export tiny-capacity --check"); await wait_gpu()
        check("identical to the source" in text(), "/export --check: identical")
        await type_("/list")
        check(row("tiny-capacity", "verified") and row("tiny", "tiny-capacity"), "/list: verified, source restorable")
        await type_("/rm tiny")
        check("delete 1 item" in text() and app.pending_rm, "/rm source asks for confirmation")
        await type_("n")
        check(src.exists() and "cancelled" in text(), "answer n: nothing deleted")
        await type_("/rm tiny"); await type_("y")
        check(not src.exists(), "answer y: source deleted")
        await type_("/rm tiny-capacity")
        check((home / "models" / "tiny-capacity").exists() and "only verified copy" in text() and not app.pending_rm,
              "/rm of the last copy of a deleted source is refused")
        await type_("/export tiny-capacity"); await wait_gpu()
        same = all(filecmp.cmp(p, src / p.name, shallow=False) for p in orig.iterdir() if p.is_file())
        check(same, "/export restores the source byte for byte into hf/")
        await type_("/rm tiny-capacity -y")
        check(not (home / "models" / "tiny-capacity").exists(), "/rm -y deletes the compressed model")
        await type_("/rm tiny")
        check(src.exists() and "no verified way to restore it" in text(), "/rm of an unrestorable source is refused")
        await type_("/rm nothing-here")
        check("not found" in text(), "/rm of an unknown name")


asyncio.run(main())
shutil.rmtree(home, ignore_errors=True)
shutil.rmtree(orig.parent, ignore_errors=True)
print("-> all passed" if not fails else f"-> FAILED: {fails}")
raise SystemExit(1 if fails else 0)

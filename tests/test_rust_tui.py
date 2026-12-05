"""Rust TUI driven in a pseudo-terminal (spec/SPEC_27_rust_only_frontend.md): logo, /rm (n cancels, y deletes,
an unrestorable source is refused) and /list, on a temporary LZLLM_HOME with a copy of a small compressed model.

  python tests/test_rust_tui.py [model]        (default Qwen2.5-0.5B-Instruct-capacity; needs rust/target/release/lzllm)"""
import fcntl
import json
import os
import pty
import re
import select
import shutil
import struct
import sys
import tempfile
import termios
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "rust" / "target" / "release" / "lzllm"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen2.5-0.5B-Instruct-capacity"
fails = 0


def ok(tag, cond):
    global fails
    fails += not cond
    print(f"{'ok  ' if cond else 'FAIL'} {tag}")


def drive(home: Path, steps: list[tuple[str, float]]) -> str:
    pid, fd = pty.fork()
    if pid == 0:
        os.environ.update(TERM="xterm-256color", LZLLM_HOME=str(home))
        os.execv(str(EXE), [str(EXE)])
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 200, 0, 0))
    buf = b""

    def pump(t):
        nonlocal buf
        end = time.time() + t
        while time.time() < end:
            if select.select([fd], [], [], 0.1)[0]:
                try:
                    d = os.read(fd, 65536)
                except OSError:
                    return
                buf += d
                if b"\x1b[6n" in d:                  # cursor position query of the inline viewport
                    os.write(fd, b"\x1b[1;1R")
    pump(5)
    for line, wait in steps:
        for ch in line:
            os.write(fd, ch.encode()); time.sleep(0.005)
        os.write(fd, b"\r")
        pump(wait)
    os.write(fd, b"\x04"); pump(2)
    os.waitpid(pid, 0)
    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07|\x1b[=>()][0-9A-B]?", "\n",
                  buf.decode(errors="replace"))


if not EXE.exists():
    raise SystemExit(f"build the Rust front end first: cd rust && cargo build --release ({EXE})")
home = Path(tempfile.mkdtemp(prefix="lz"))          # short: the engine socket lives here (AF_UNIX path limit)
real = Path(os.environ.get("LZLLM_HOME", Path.home() / ".lzllm"))
(home / "models").mkdir()
shutil.copytree(real / "models" / MODEL, home / "models" / MODEL)
src = home / "hf" / "fake--src"
src.mkdir(parents=True)
(src / "config.json").write_text(json.dumps(json.loads((real / "models" / MODEL / "config.json").read_text())))
(src / "model.safetensors").write_text("x")

out = drive(home, [(f"/rm {MODEL} fake--src", 8), ("n", 2), (f"/rm {MODEL}", 3), ("y", 3), ("/list", 3)])
ok("logo and counts", out.count("●") >= 9 and "╭───────╮" in out and "1 sources, 1 compressed models" in out)
ok("/rm shows the plan and asks once", "delete 1 item(s)? [y/N]" in out)
ok("unrestorable source is refused", "fake--src: not deleted, no verified way to restore it" in out)
ok("'n' deletes nothing", "cancelled, nothing deleted" in out)
ok("'y' deletes the model", f"deleted {home}/models/{MODEL}" in out and not (home / "models" / MODEL).exists())
ok("source still there", src.exists() and "Compressed models (0)" in out)
shutil.rmtree(home, ignore_errors=True)
print("-> all passed" if not fails else f"-> {fails} FAILED")
raise SystemExit(1 if fails else 0)

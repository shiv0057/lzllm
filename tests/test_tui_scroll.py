"""TUI on the alternate screen (spec/SPEC_rust_frontend.md): the mouse wheel and PageUp / PageDown scroll the
transcript, ↑ recalls the input history (the wheel used to arrive as ↑↓ there and walk the history).

  uv run --with pyte python tests/test_tui_scroll.py      (needs rust/target/release/lzllm; no model loaded)

Runs `lzllm` in a pty (100 x 30), rebuilds the screen with pyte, prints /help a few times so the transcript is
taller than the screen, then sends SGR mouse-wheel reports, ↑, PageUp and Enter and checks the screen."""
import os
import pty
import select
import struct
import sys
import time
import fcntl
import termios
from pathlib import Path

import pyte

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "rust" / "target" / "release" / "lzllm"
W, H = 100, 30
fails = 0


def ok(tag, cond, info=""):
    global fails
    fails += not cond
    print(f"{'ok  ' if cond else 'FAIL'} {tag}" + (f"  ({info})" if info else ""), flush=True)


screen = pyte.Screen(W, H)
stream = pyte.ByteStream(screen)
env = dict(os.environ, LZLLM_TUI_API="0")
env.pop("LZLLM_TUI_ALTSCREEN", None)
env.pop("LZLLM_TUI_MOUSE", None)
pid, fd = pty.fork()
if pid == 0:
    os.execve(str(EXE), ["lzllm"], env)
fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", H, W, 0, 0))
raw = bytearray()


def pump(secs):
    t = time.time() + secs
    while time.time() < t:
        r, _, _ = select.select([fd], [], [], 0.05)
        if r:
            try:
                d = os.read(fd, 65536)
            except OSError:
                return
            if not d:
                return
            raw.extend(d)
            for _ in range(d.count(b"\x1b[6n")):
                os.write(fd, f"\x1b[{H};1R".encode())
            stream.feed(d)


def send(b, wait=0.6):
    os.write(fd, b)
    pump(wait)


def rows():
    return [l.rstrip() for l in screen.display]


def text():
    return "\n".join(rows())


def input_line():
    return next((r for r in rows() if r.lstrip("│ ").startswith(">")), "")


WHEEL_UP, WHEEL_DOWN = b"\x1b[<64;10;5M", b"\x1b[<65;10;5M"   # SGR mouse reports
try:
    pump(4)
    ok("mouse capture on (SGR)", b"\x1b[?1000h" in raw and b"\x1b[?1006h" in raw)
    for _ in range(3):
        send(b"/help\r", 1.0)
    bottom = text()
    ok("transcript taller than the screen", raw.count(b"/help") >= 3 and "more rows" not in bottom)
    first_top = rows()[0]

    send(WHEEL_UP * 3)
    up = text()
    if os.environ.get("SHOW"):
        print(bottom, "\n=========\n", up)
    ok("wheel up scrolls the transcript", rows()[0] != first_top and "more rows ·" in up,
       f"top row now {rows()[0]!r}")
    ok("wheel up leaves the input alone", "> /help" not in input_line(), repr(input_line()))

    send(WHEEL_DOWN * 3)
    ok("wheel down back to the end", "more rows ·" not in text() and rows()[0] == first_top)

    send(b"\x1b[A")
    ok("↑ recalls the input history", "> /help" in input_line(), repr(input_line()))
    send(b"\x15")      # Ctrl+U: clear the input
    send(b"\x1b[5~")
    ok("PageUp scrolls a page", "more rows ·" in text())
    send(b"\r")
    ok("Enter goes back to the end", "more rows ·" not in text())
    send(b"\x04", 3)   # Ctrl+D
finally:
    try:
        _, st = os.waitpid(pid, 0)
    except ChildProcessError:
        st = 0
ok("exit 0, mouse capture off, alternate screen left", st >> 8 == 0 and raw.rfind(b"\x1b[?1000l") > raw.rfind(b"\x1b[?1000h")
   and raw.rfind(b"\x1b[?1049l") > 0)
print("-> all passed" if fails == 0 else f"-> {fails} FAILED")
sys.exit(fails > 0)

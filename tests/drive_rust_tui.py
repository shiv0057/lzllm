"""Drive the Rust TUI in a pty: /load <model>, one chat turn, Ctrl+D; check that nothing is left behind.

usage: python drive_rust_tui.py <rust/target/release/lzllm> <model> [message] [--ctx 4096]
needs pyte (pip install pyte; any venv, torch is not needed here)

Checks: the load finishes, a reply with the "tok/s" stats line appears, Ctrl+D exits with code 0, no
`lzllm.serve` process and no engine-*.sock / engine-*.log under $LZLLM_HOME/run remain. Prints the final
screen. Exit code 0 when all checks pass.
"""
import argparse
import fcntl
import os
import pty
import select
import struct
import subprocess
import termios
import time

import pyte

ap = argparse.ArgumentParser()
ap.add_argument("bin"); ap.add_argument("model"); ap.add_argument("message", nargs="?", default="富士山の高さは？")
ap.add_argument("--ctx", type=int, default=4096)
a = ap.parse_args()
COLS, ROWS = 120, 40
home = os.environ.get("LZLLM_HOME", os.path.expanduser("~/.lzllm"))
run_dir = os.path.join(home, "run")
before = set(os.listdir(run_dir)) if os.path.isdir(run_dir) else set()
scr = pyte.Screen(COLS, ROWS)
st = pyte.ByteStream(scr)
pid, fd = pty.fork()
if pid == 0:
    os.environ["TERM"] = "xterm-256color"
    os.execv(a.bin, [a.bin])
fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLS, 0, 0))


def pump(t):
    end = time.time() + t
    while time.time() < end:
        r, _, _ = select.select([fd], [], [], 0.1)
        if r:
            try:
                b = os.read(fd, 65536)
            except OSError:
                return False
            if not b:
                return False
            st.feed(b)
            for _ in range(b.count(b"\x1b[6n")):     # cursor position request (crossterm): answer like a terminal
                os.write(fd, f"\x1b[{scr.cursor.y + 1};{scr.cursor.x + 1}R".encode())
    return True


def text():
    return "\n".join(l.rstrip() for l in scr.display)


def wait(pred, t):
    end = time.time() + t
    while time.time() < end:
        if not pump(0.5):
            return False
        if pred(text()):
            return True
    return False


def type_(s):
    os.write(fd, s.encode())
    pump(0.3)


checks = {}
checks["started"] = wait(lambda s: "compressed models" in s.lower(), 60)
checks["engine ready"] = wait(lambda s: "USABLE" in s, 120)     # the GPU table is printed once the engine is up
for line in ("/set temperature 0", "/set max_tokens 48", "/set template.enable_thinking false"):
    type_(line + "\r")
t0 = time.time()
type_(f"/load {a.model} --ctx {a.ctx}\r")
checks["loaded"] = wait(lambda s: f"loaded {a.model}" in s, 900)
print(f"load: {time.time() - t0:.0f} s", checks, flush=True)
type_(a.message + "\r")
pump(2)
checks["reply"] = wait(lambda s: " tok @ " in s and "tok/s" in s, 300)
pump(2)
type_("/list\r")
pump(2)
checks["list table"] = wait(lambda s: "Compressed models (" in s and "* = loaded" in s, 30)
print("---- screen ----")
print(text())
print("----------------")
type_("\x04")          # Ctrl+D on the empty prompt
_, status = os.waitpid(pid, 0)
code = os.waitstatus_to_exitcode(status)
checks["exit 0"] = code == 0
time.sleep(2)
left = sorted(set(os.listdir(run_dir)) - before) if os.path.isdir(run_dir) else []
procs = subprocess.run(["pgrep", "-af", "lzllm.serve"], capture_output=True, text=True).stdout.strip()
checks["no leftover files"] = not left
checks["no leftover daemon"] = not procs
print(f"exit code {code}; new files in {run_dir}: {left or 'none'}; serve processes: {procs or 'none'}")
for k, v in checks.items():
    print(f"  {'OK ' if v else 'NG '} {k}")
raise SystemExit(0 if all(checks.values()) else 1)

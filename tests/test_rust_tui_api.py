"""TUI with the embedded OpenAI-compatible API (spec/SPEC_29_tui_api.md), driven in a pseudo-terminal.

  python tests/test_rust_tui_api.py [model] [other-model]   (needs rust/target/release/lzllm)"""
import fcntl
import json
import os
import pty
import re
import select
import socket
import struct
import sys
import termios
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "rust" / "target" / "release" / "lzllm"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen--Qwen3-0.6B-speed"
OTHER = sys.argv[2] if len(sys.argv) > 2 else "Qwen--Qwen3-0.6B-capacity"
fails = 0


def ok(tag, cond):
    global fails
    fails += not cond
    print(f"{'ok  ' if cond else 'FAIL'} {tag}", flush=True)


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close()
    return p


def call(port, method, path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())
    except (urllib.error.URLError, ConnectionError) as e:
        return 0, {"error": str(e)}


class Tui:
    def __init__(self, args):
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            os.environ["TERM"] = "xterm-256color"
            # inline drawing: rows are written whole, so text() can match them in the byte stream (on the
            # alternate screen the full-screen diff rewrites only changed cells; tests/test_tui_scroll.py covers it)
            os.environ["LZLLM_TUI_ALTSCREEN"] = "0"
            os.execv(str(EXE), [str(EXE), *args])
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 220, 0, 0))
        self.buf = b""

    def pump(self, t):
        end = time.time() + t
        while time.time() < end:
            if select.select([self.fd], [], [], 0.05)[0]:
                try:
                    d = os.read(self.fd, 65536)
                except OSError:
                    return
                self.buf += d
                if b"\x1b[6n" in d:
                    os.write(self.fd, b"\x1b[1;1R")

    def wait_for(self, text, t):
        end = time.time() + t
        while time.time() < end and text not in self.text():
            self.pump(0.3)
        return text in self.text()

    def send(self, line):
        for ch in line:
            os.write(self.fd, ch.encode()); time.sleep(0.005)
        os.write(self.fd, b"\r")

    def text(self):
        return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07|\x1b[=>()][0-9A-B]?", "\n",
                      self.buf.decode(errors="replace"))

    def quit(self):
        os.write(self.fd, b"\x04"); self.pump(2)
        os.waitpid(self.pid, 0)


if not EXE.exists():
    raise SystemExit(f"build the Rust front end first: cd rust && cargo build --release ({EXE})")
port = free_port()
msgs = [{"role": "user", "content": "What is 2+3? Answer with just the number."}]
kw = {"enable_thinking": False}

t = Tui(["--api-port", str(port)])
try:
    ok("api row with the URL", t.wait_for(f"http://127.0.0.1:{port}/v1", 60))
    ok("no model yet", t.wait_for("● no model", 30))
    st, r = call(port, "GET", "/health")
    ok("/health before /load", st == 200 and r["model"] is None)
    st, r = call(port, "POST", "/v1/chat/completions", {"messages": msgs})
    ok("chat without a model: 503", st == 503 and r["error"]["code"] == "no_model_loaded")
    t.send(f"/load {MODEL} --ctx 2048")
    ok("/load", t.wait_for(f"loaded {MODEL}", 300))
    t.pump(1)
    st, r = call(port, "POST", "/v1/chat/completions", {"model": MODEL, "messages": msgs, "temperature": 0,
                                                        "max_tokens": 32, "chat_template_kwargs": kw})
    text = r["choices"][0]["message"]["content"] if st == 200 else ""
    print(f"    chat: {text!r}")
    ok("chat after /load: 200", st == 200 and "5" in text)
    st, r = call(port, "POST", "/v1/chat/completions", {"messages": msgs, "max_tokens": 8})
    ok("model omitted: the TUI's model", st == 200 and r["model"] == MODEL)
    st, r = call(port, "POST", "/v1/chat/completions", {"model": OTHER, "messages": msgs})
    ok("other model: 409", st == 409 and r["error"]["code"] == "model_not_loaded" and MODEL in r["error"]["message"])
    ok("api row: ready", t.wait_for("● ready", 10))
    t.send("/api")
    ok("/api: reachable", t.wait_for("reachable: GET /health -> 200 OK", 10))
    ok("/api: 4 requests, 2 errors", t.wait_for("4 (0 active, 2 errors", 5))
    ok("/api: last error", t.wait_for("409 'Qwen", 5) or t.wait_for(f"409 '{OTHER}'", 1))
    t.send("say hi in one word")                 # the TUI's own chat still works next to the API
    ok("TUI chat still works", t.wait_for("tok/s", 120))
    t.send("/unload")
    t.pump(3)
    st, r = call(port, "POST", "/v1/chat/completions", {"messages": msgs})
    ok("after /unload: 503", st == 503)
finally:
    t.quit()
ok("TUI exit closes the API", call(port, "GET", "/health")[0] == 0)

# port already taken: the TUI still runs and says why
blocker = socket.socket(); blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); blocker.bind(("127.0.0.1", port)); blocker.listen()
t = Tui(["--api-port", str(port)])
try:
    ok("port taken: api off with the reason", t.wait_for("api: not started", 60) and t.wait_for("off", 5))
    t.send("/list")
    ok("port taken: TUI still works", t.wait_for("Compressed models", 20))
finally:
    t.quit()
    blocker.close()

t = Tui(["--no-api", "--api-port", str(port)])
try:
    ok("--no-api: row says off", t.wait_for("off (--no-api)", 60))
    ok("--no-api: not listening", call(port, "GET", "/health")[0] == 0)
finally:
    t.quit()
print("-> all passed" if not fails else f"-> {fails} FAILED")
raise SystemExit(1 if fails else 0)

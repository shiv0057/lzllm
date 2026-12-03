"""Minimal client of the engine daemon (lzllm/serve.py). Used by the tests; the reference for the Rust client.

    with EngineClient.spawn() as c:            # or EngineClient.connect(path) to an already running daemon
        c.call("hello")
        for ev in c.stream("load", model="Qwen3-8B-speed", ctx=4096): ...
        rid = c.send("generate", token_ids=[...], max_new_tokens=64)
        for ev in c.events(rid): ...           # token events, then done
"""
from __future__ import annotations

import os
import queue
import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import Iterator

from .serve import default_socket, recv_frame, send_frame


class EngineError(RuntimeError):
    def __init__(self, msg: str, kind: str = ""):
        super().__init__(msg)
        self.kind = kind


class EngineClient:
    def __init__(self, sock: socket.socket, proc: subprocess.Popen | None = None):
        self.sock, self.proc = sock, proc
        self._next = 0
        self._lock = threading.Lock()
        self._queues: dict[int, queue.Queue] = {}
        self._closed = False
        threading.Thread(target=self._reader, daemon=True).start()

    # -------------------------------------------------------------- start / stop
    @classmethod
    def connect(cls, path: Path | None = None) -> "EngineClient":
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(str(path or default_socket()))
        return cls(s)

    @classmethod
    def spawn(cls, path: Path | None = None, python: str | None = None, env: dict | None = None) -> "EngineClient":
        """Start a daemon as a child (it exits when this process's end of its stdin pipe closes)."""
        path = Path(path or default_socket())
        proc = subprocess.Popen([python or sys.executable, "-m", "lzllm.serve", "--socket", str(path),
                                 "--exit-with-stdin"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                env={**os.environ, **(env or {})}, text=True)
        for line in proc.stdout:
            if line.startswith("ready "):
                break
        else:
            raise EngineError(f"engine exited with code {proc.wait()} before it was ready")
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(str(path))
        return cls(s, proc)

    def close(self) -> None:
        self._closed = True
        try:
            self.sock.close()
        except OSError:
            pass
        if self.proc is not None:
            self.proc.stdin.close()            # EOF -> daemon exits
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -------------------------------------------------------------- requests
    def _reader(self) -> None:
        try:
            while True:
                msg = recv_frame(self.sock)
                if msg is None:
                    break
                q = self._queues.get(msg.get("id"))
                if q is not None:
                    q.put(msg)
        except OSError:
            pass
        for q in list(self._queues.values()):
            q.put({"ev": "error", "error": "connection closed", "kind": "ConnectionClosed"})

    def send(self, op: str, **args) -> int:
        with self._lock:
            self._next += 1
            rid = self._next
            self._queues[rid] = queue.Queue()
            send_frame(self.sock, {"id": rid, "op": op, **args})
        return rid

    def events(self, rid: int, timeout: float | None = None) -> Iterator[dict]:
        """Events of request rid up to and including the final done; raises EngineError on an error reply."""
        q = self._queues[rid]
        try:
            while True:
                ev = q.get(timeout=timeout)
                if ev["ev"] == "error":
                    raise EngineError(ev["error"], ev.get("kind", ""))
                yield ev
                if ev["ev"] == "done":
                    return
        finally:
            self._queues.pop(rid, None)

    def stream(self, op: str, **args) -> Iterator[dict]:
        return self.events(self.send(op, **args))

    def call(self, op: str, **args) -> dict:
        done = None
        for ev in self.stream(op, **args):
            done = ev
        return done

    def cancel(self, rid: int) -> dict:
        return self.call("cancel", target=rid)

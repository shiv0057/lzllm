"""Engine daemon for the Rust front end (spec/SPEC_rust_frontend.md, stage 1).

    lzllm serve [--socket PATH] [--exit-with-stdin]

The front end renders the chat template and tokenizes; the daemon only sees token ids. It owns the GPU
work (load / generate / compress / estimate / bench), which runs on one worker thread in arrival order:
generations share it (spec/SPEC_48_batched_decode.md: each takes a KV slot, and the running ones decode in one
batched forward), any other GPU op waits until they are done and runs alone; everything else (hello, status,
list, gpus, plan, cancel, chat_template) is answered at once, also while a generation is streaming.

Transport: a Unix domain socket (default $LZLLM_HOME/engine.sock, mode 0600). Every message in both
directions is a frame: a 4-byte big-endian length, then a MessagePack map.

Request:   {"id": <uint, chosen by the client, unique per connection>, "op": <str>, ...arguments}
Replies:   zero or more events, then exactly one final reply, all carrying the request id:
    {"id", "ev": "progress", "i": <int>, "n": <int>, "msg": <str>}
    {"id", "ev": "token", "t": <token id>}
    {"id", "ev": "done", ...result}
    {"id", "ev": "error", "error": <str>, "kind": <exception class>}

Ops (arguments -> result of "done"):
    hello                                   -> protocol, version, backend, torch, triton, pid, home
    status                                  -> model, path, ctx, layers, cached_tokens (all slots), running,
                                               queued, seqs, slots [cached tokens per KV slot], batch
    list                                    -> sources [{name, arch, size, path}], models [{name, policy, size,
                                               ratio, source, path}]
    gpus                                    -> gpus [{index, name, arch, total, usable, supported, note}], profile [lines]
    plan {model, gpus?, ctx?, offload?}     -> plan {fits, message, ctx, weights_bytes, kv_bytes, host_bytes,
                                               rows [[device, content, usage]], layers}
    load {model, gpus?, ctx?, offload?, warmup?, seqs?}   progress per tensor group; seqs: KV slots 1..16 or
                                               "auto" (spec/SPEC_48 §2; default 1)
                                            -> model, path, ctx, seqs, seconds, eos_token_ids, plan
    unload                                  -> {}
    reset                                   -> {}   (forget the cached conversations / KV prefixes of all slots)
    generate {token_ids, max_new_tokens?, temperature?, top_p?, top_k?, stop_token_ids?, seed?, speculative?,
              logprobs?, mask?}                       token events (EOS and stop ids are not sent); logprobs = n (0..20):
                                               each token event also has lp (its raw log-probability) and
                                               top [[id, logprob] x n] (spec/SPEC_47_logprobs.md)
                                            -> prompt_tokens (newly prefilled), cached_tokens, new_tokens,
                                               prefill_s, decode_s, prefill_tps, decode_tps,
                                               reason (eos | stop | length | ctx | cancel),
                                               spec_drafted, spec_accepted (speculative decoding, spec/SPEC_46)
    cancel {target}                         -> {}   (stops / drops request `target` of this connection)
    mask {target, step, allow, eos}         -> found   (constrained output, spec/SPEC_50: generate with mask: true
                                               samples token `step` among the ids set in `allow`, a hex bitmask
                                               (bit t = byte t / 8, bit t % 8), plus the EOS ids when eos)
    chat_template {model | path, messages, add_generation_prompt?, kwargs?}   (path: any dir with tokenizer files)
                                            -> token_ids, text   (reference rendering by transformers, for
                                               checking the front end's own template / tokenizer)
    estimate {source}                       -> raw, speed, capacity (bytes), recommend [{policy, size, tps, fits,
                                               offload, best}] or None, progress per tensor
    tune {gpus?, keys?, kernels?}           progress lines -> lines (spec/SPEC_26_hardware_autotune.md)
    selftest {gpus?}                        progress lines -> lines, fails
    export {model, out?, check?}            progress i / n per file -> ok, out, files [{name, ok, sha256, expected}]
    rm_plan {names, force?}                 -> items [{name, kind, ok, text}]   (nothing is deleted)
    rm {names, force?}                      -> items [{name, ok, text}]   (deletes what the plan allows; never the
                                               loaded model)
    import_gguf {file, hf, name?}           -> name, path
    compress {source, policy?, budget_bytes?, name?}   progress per tensor (balanced without budget: auto)
                                            -> name, path, size, ratio, seconds
    bench {token_ids, steps?, at?}          -> prompt_tokens, steps, prefill_tps, decode_tps, decode_ms,
                                               at [{pos, decode_tps, decode_ms}] (decode ending at each position)
    pull {repo}                             -> path; progress i / n = bytes done / total (interim, not cancellable)
    import {dir, repo?}                     -> name, arch, size, path   (register a local HF model directory)
    shutdown                                -> {}, then the daemon exits

A request that is still queued when it is cancelled (or its connection closes) is dropped: generate
replies done with reason "cancel" and no tokens, other ops reply error "cancelled". The generations of one
request each are independent: seed (if given) seeds that request's own random generator.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import socket
import struct
import sys
import threading
import time
import traceback
from pathlib import Path

import msgpack

from . import store

PROTOCOL = 1
GPU_OPS = {"load", "unload", "reset", "generate", "estimate", "compress", "bench", "tune", "export", "selftest"}
MAX_FRAME = 64 << 20
TRACE = os.environ.get("LZLLM_SERVE_TRACE") == "1"


def default_socket() -> Path:
    return store.HOME / "engine.sock"


# ---------------------------------------------------------------------- framing
def send_frame(sock: socket.socket, obj: dict) -> None:
    b = msgpack.packb(obj, use_bin_type=True)
    sock.sendall(struct.pack(">I", len(b)) + b)


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def recv_frame(sock: socket.socket) -> dict | None:
    h = _recv_exact(sock, 4)
    if h is None:
        return None
    (n,) = struct.unpack(">I", h)
    if n > MAX_FRAME:
        raise ValueError(f"frame too large: {n} bytes")
    b = _recv_exact(sock, n)
    return None if b is None else msgpack.unpackb(b, raw=False)


class Cancelled(Exception):
    pass


# ---------------------------------------------------------------------- connection
class Conn:
    _ids = 0

    def __init__(self, server: "Server", sock: socket.socket):
        Conn._ids += 1
        self.cid = Conn._ids
        self.server, self.sock = server, sock
        self.lock = threading.Lock()
        self.closed = False
        self.cancel: dict[int, threading.Event] = {}      # in-flight request id -> cancel flag
        self.masks: dict[int, dict] = {}                  # constrained generate id -> {step: mask} (SPEC_50)

    def send(self, obj: dict) -> None:
        if self.closed:
            return
        try:
            with self.lock:
                send_frame(self.sock, obj)
        except OSError:
            self.closed = True

    def run(self) -> None:
        try:
            while True:
                req = recv_frame(self.sock)
                if req is None:
                    break
                self.server.dispatch(self, req)
        except Exception as e:          # broken frame / peer reset: drop this connection only
            print(f"lzllm serve: connection {self.cid}: {e}", file=sys.stderr)
        finally:
            self.closed = True
            for ev in list(self.cancel.values()):
                ev.set()
            try:
                self.sock.close()
            except OSError:
                pass


# ---------------------------------------------------------------------- server
class _Gen:
    """A generate request the scheduler runs: its connection, its engine.Seq, its KV slot."""

    def __init__(self, conn: Conn, rid: int, req: dict, cancel: threading.Event, top: int | None):
        self.conn, self.rid, self.req, self.cancel, self.top = conn, rid, req, cancel, top
        self.lps: list = []
        self.out: list[int] = []
        self.seq = None
        self.slot = None


class Server:
    def __init__(self, path: Path):
        self.path = path
        self.engine = None
        self.model = None           # CompressedModel
        self.plan = None
        self.gpu_q: queue.Queue = queue.Queue()
        self.running: str | None = None
        self.waiting: list = []         # GPU requests taken from gpu_q, not started yet (scheduler thread)
        self.wake = threading.Event()   # a mask arrived (the scheduler may be waiting for one)
        self.stop = threading.Event()
        self._toks: dict[str, object] = {}
        threading.Thread(target=self._gpu_worker, daemon=True, name="gpu").start()

    # -------------------------------------------------------------- dispatch
    def dispatch(self, conn: Conn, req: dict) -> None:
        rid, op = req.get("id"), req.get("op")
        if not isinstance(rid, int) or not isinstance(op, str):
            conn.send({"id": rid, "ev": "error", "error": "request needs an integer id and a string op",
                       "kind": "ProtocolError"})
            return
        fn = getattr(self, "op_" + op, None)
        if fn is None and op != "generate":
            conn.send({"id": rid, "ev": "error", "error": f"unknown op: {op}", "kind": "ProtocolError"})
            return
        if op in GPU_OPS:
            conn.cancel[rid] = threading.Event()
            if op == "generate" and req.get("mask"):
                conn.masks[rid] = {}
            self.gpu_q.put((conn, rid, op, req))
        else:
            # answered at once; chat_template may load a tokenizer (~1 s), so do not block the reader
            threading.Thread(target=lambda: conn.send(self._run(conn, rid, op, req, None)), daemon=True).start()

    def _run(self, conn: Conn, rid: int, op: str, req: dict, cancel: threading.Event | None) -> dict:
        """Runs one op (events are sent as they come) and returns its final reply, which the caller sends."""
        try:
            res = getattr(self, "op_" + op)(req, lambda ev: conn.send({"id": rid, **ev}),
                                           cancel or threading.Event(), conn)
            return {"id": rid, "ev": "done", **(res or {})}
        except Cancelled:
            return {"id": rid, "ev": "error", "error": "cancelled", "kind": "Cancelled"}
        except Exception as e:
            if isinstance(e, (ValueError, KeyError, TypeError)):     # bad request: one line is enough
                print(f"lzllm serve: {op}: {type(e).__name__}: {e}", file=sys.stderr)
            else:
                traceback.print_exc()
            return {"id": rid, "ev": "error", "error": str(e), "kind": type(e).__name__}
        finally:
            conn.cancel.pop(rid, None)

    def _cancel_queued(self, conn: Conn, rid: int, op: str) -> None:
        conn.cancel.pop(rid, None)
        conn.masks.pop(rid, None)
        if op == "generate":
            conn.send({"id": rid, "ev": "done", "prompt_tokens": 0, "cached_tokens": 0, "new_tokens": 0,
                       "prefill_s": 0.0, "decode_s": 0.0, "prefill_tps": 0.0, "decode_tps": 0.0,
                       "reason": "cancel"})
        else:
            conn.send({"id": rid, "ev": "error", "error": "cancelled", "kind": "Cancelled"})

    def _gpu_worker(self) -> None:
        """The scheduler (spec/SPEC_48 §4): requests in arrival order; a generate takes a free KV slot and is
        prefilled one chunk per round, the running generations advance one step per round (batched when there
        are several), any other GPU op waits for them and runs alone."""
        active: list[_Gen] = []
        filling: list = []              # [(_Gen, prefill iterator)]: at most one prefill at a time
        while True:
            idle = not active and not filling
            block = idle and not self.waiting
            while True:
                try:
                    item = self.gpu_q.get(block=block)
                except queue.Empty:
                    break
                self.waiting.append(item)
                block = False
            for item in list(self.waiting):         # dropped while queued
                conn, rid, op, _ = item
                c = conn.cancel.get(rid)
                if conn.closed or c is None or c.is_set():
                    self.waiting.remove(item)
                    self._cancel_queued(conn, rid, op)
            if self.waiting and not filling:
                conn, rid, op, req = self.waiting[0]
                if op != "generate":
                    if not active:
                        self.waiting.pop(0)
                        self._exclusive(conn, rid, op, req)
                        continue
                else:
                    busy = {g.seq.slot for g in active}
                    if self.engine is None or len(busy) < self.engine.nslots:
                        self.waiting.pop(0)
                        g = self._gen_start(conn, rid, req, busy)
                        if g is not None:
                            filling.append((g, g.seq.prefill(g.slot)))
            if filling and filling[0][0].cancel.is_set():       # cancelled while prefilling
                g = filling.pop()[0]
                g.seq.st.reason = "cancel"
                self._gen_done(g)
            if filling:
                g, it = filling[0]
                try:
                    next(it)
                except StopIteration:
                    filling.clear()
                    active.append(g)
                except Exception as e:
                    filling.clear()
                    self._gen_fail(g, e)
            if not self._round(active) and active and not filling:
                self.wake.wait(0.005)       # every running generation waits for its next mask
                self.wake.clear()
            self.running = ", ".join(f"generate#{g.conn.cid}.{g.rid}" for g in active + [f[0] for f in filling]) or None

    def _exclusive(self, conn: Conn, rid: int, op: str, req: dict) -> None:
        self.running = f"{op}#{conn.cid}.{rid}"
        try:
            reply = self._run(conn, rid, op, req, conn.cancel.get(rid) or threading.Event())
        finally:
            self.running = None      # cleared before the reply: a status sent after it never sees it running
        if op in ("estimate", "compress") or self.engine is None:
            from .gpu import release
            release()                # their VRAM is scratch: do not keep it reserved while idle
        conn.send(reply)

    # -------------------------------------------------------------- generations (scheduler thread)
    def _gen_start(self, conn: Conn, rid: int, req: dict, busy: set[int]) -> "_Gen | None":
        """Validates a generate request and claims its KV slot; None (error sent) if it is refused."""
        import torch
        from .engine import GenParams, GenStats, Seq
        try:
            if self.engine is None:
                raise ValueError("no model loaded")
            ids = [int(t) for t in req["token_ids"]]
            if not ids:
                raise ValueError("token_ids is empty")
            d = GenParams()
            p = GenParams(max_new_tokens=int(req.get("max_new_tokens", d.max_new_tokens)),
                          temperature=float(req.get("temperature", d.temperature)),
                          top_p=float(req.get("top_p", d.top_p)), top_k=int(req.get("top_k", d.top_k)))
            gen = None
            if req.get("seed") is not None:
                gen = torch.Generator(device=self.engine.head_dev)
                gen.manual_seed(int(req["seed"]))
            top = req.get("logprobs")
            top = None if top is None or top is False else min(max(int(top), 0), 20)
            g = _Gen(conn, rid, req, conn.cancel.get(rid) or threading.Event(), top)
            masks = conn.masks.setdefault(rid, {}) if req.get("mask") else None
            g.seq = Seq(self.engine, ids, p, GenStats(), g.cancel.is_set,
                        {int(x) for x in req.get("stop_token_ids") or []}, bool(req.get("speculative", True)),
                        top, g.lps, gen, masks)
            g.slot = self.engine.claim(g.seq.ids, busy)
            return g
        except Exception as e:
            if isinstance(e, (ValueError, KeyError, TypeError)):
                print(f"lzllm serve: generate: {type(e).__name__}: {e}", file=sys.stderr)
            else:
                traceback.print_exc()
            conn.cancel.pop(rid, None)
            conn.masks.pop(rid, None)
            conn.send({"id": rid, "ev": "error", "error": str(e), "kind": type(e).__name__})
            return None

    def _gen_fail(self, g: "_Gen", e: Exception) -> None:
        traceback.print_exc()
        g.conn.cancel.pop(g.rid, None)
        g.conn.masks.pop(g.rid, None)
        g.conn.send({"id": g.rid, "ev": "error", "error": str(e), "kind": type(e).__name__})

    def _gen_done(self, g: "_Gen") -> None:
        st, ids = g.seq.st, g.seq.ids
        if TRACE:   # LZLLM_SERVE_TRACE=1: what the front end sent and what came back, as text
            tok = self.engine.tok
            print(f"lzllm serve: generate {g.seq.p} slot {g.slot}\n  in : {tok.decode(ids)!r}\n  out: "
                  f"{tok.decode(g.out)!r} ({st.reason})", file=sys.stderr, flush=True)
        g.conn.cancel.pop(g.rid, None)
        g.conn.masks.pop(g.rid, None)
        g.conn.send({"id": g.rid, "ev": "done", "prompt_tokens": st.prompt_tokens,
                     "cached_tokens": len(ids) - st.prompt_tokens, "new_tokens": st.new_tokens,
                     "prefill_s": st.prefill_s, "decode_s": st.decode_s, "prefill_tps": st.prefill_tps,
                     "decode_tps": st.decode_tps, "reason": st.reason, "spec_drafted": st.spec_drafted,
                     "spec_accepted": st.spec_accepted})

    def _round(self, active: list) -> bool:
        """Send every running generation's pending tokens (finished ones reply done and leave), then advance the
        ones whose next token is known one step: alone (speculative decoding) or in one batched forward. A
        constrained generation (spec/SPEC_50) first samples once its mask is there. False: nothing advanced."""
        for g in list(active):
            sq = g.seq
            try:
                if sq.pending is not None:
                    if g.cancel.is_set():
                        sq.st.reason = "cancel"
                        sq._finish()
                    else:
                        sq.try_sample()
                if not sq.done:
                    for t in sq.emit():
                        if g.top is None:
                            g.conn.send({"id": g.rid, "ev": "token", "t": t})
                        else:
                            lp, tops = g.lps[-1]
                            g.conn.send({"id": g.rid, "ev": "token", "t": t, "lp": lp, "top": [[i, v] for i, v in tops]})
                        g.out.append(t)
            except Exception as e:
                active.remove(g)
                self._gen_fail(g, e)
                continue
            if sq.done:
                active.remove(g)
                self._gen_done(g)
        ready = [g for g in active if g.seq.out]
        if not ready:
            return False
        eng = self.engine
        if len(ready) > 1 and eng.batch_ok():
            try:
                rows = [g.seq.batch_input() for g in ready]
                L = eng.forward_batch([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows])
            except Exception as e:      # the shared forward failed: every row of it
                for g in ready:
                    self._gen_fail(g, e)
                    active.remove(g)
                return True
            steps = [(g, lambda g=g, b=b: g.seq.batch_output(L[b])) for b, g in enumerate(ready)]
        else:                           # one at a time (speculative decoding; or no batched decode)
            steps = [(g, g.seq.advance) for g in ready]
        for g, step in steps:
            try:
                step()
            except Exception as e:      # e.g. spec.NonFiniteLogits: only this request fails
                self._gen_fail(g, e)
                active.remove(g)
        return True

    # -------------------------------------------------------------- helpers
    def _model(self, name: str):
        m = next((m for m in store.list_compressed() if m.name == name), None)
        if m is None:
            raise ValueError(f"compressed model not found: {name}")
        return m

    def _source(self, name: str):
        s = next((s for s in store.list_sources() if s.name in (name, name.replace("/", "--"))), None)
        if s is None:
            raise ValueError(f"source model not found: {name}")
        return s

    def _make_plan(self, req: dict):
        from .placement import make_plan
        m = self._model(req["model"])
        from .gpu import list_gpus
        gs = list_gpus()                    # fresh: usable VRAM depends on what is loaded right now
        if req.get("gpus") is not None:
            idx = list(req["gpus"])
            sel = [g for i in idx for g in gs if g.index == i]
            if len(sel) != len(idx):
                raise ValueError(f"no such GPU in {idx}")
            gs = sel
        else:
            from .hwprofile import default_gpus
            gs = default_gpus(gs)
        seqs = req.get("seqs", 1)
        return m, make_plan(m, gs, int(req.get("ctx", 8192)), bool(req.get("offload", True)),
                            "auto" if seqs == "auto" else int(seqs or 1))

    @staticmethod
    def _plan_dict(p) -> dict:
        return {"fits": p.fits, "message": p.message, "ctx": p.ctx, "seqs": p.seqs, "weights_bytes": p.weights_bytes,
                "kv_bytes": p.kv_bytes, "host_bytes": p.host_bytes, "rows": [list(r) for r in p.summary()],
                "layers": list(p.layers)}

    def _unload(self) -> None:
        import gc
        import torch
        self.engine = self.model = self.plan = None
        gc.collect()
        torch.cuda.empty_cache()

    # -------------------------------------------------------------- immediate ops
    def op_hello(self, req, emit, cancel, conn):
        import torch
        import triton
        from importlib.metadata import version
        from .gpu import backend
        return {"protocol": PROTOCOL, "version": version("lzllm"), "backend": backend(), "torch": torch.__version__,
                "triton": triton.__version__, "pid": os.getpid(), "home": str(store.HOME)}

    def op_status(self, req, emit, cancel, conn):
        e = self.engine
        slots = [len(e.slot_tokens(i)) for i in range(e.nslots)] if e else []
        return {"model": self.model.name if self.model else None, "path": str(self.model.path) if self.model else None,
                "ctx": self.plan.ctx if self.plan else None, "layers": list(self.plan.layers) if self.plan else None,
                "cached_tokens": sum(slots), "running": self.running,
                "queued": self.gpu_q.qsize() + len(self.waiting), "seqs": e.nslots if e else None, "slots": slots,
                "batch": e.batch_ok() if e else False}

    def op_list(self, req, emit, cancel, conn):
        return {"sources": [{"name": s.name, "arch": s.arch, "size": s.size, "path": str(s.path)}
                            for s in store.list_sources()],
                "models": [{"name": m.name, "policy": m.manifest.get("policy", "?"), "size": m.size,
                            "ratio": m.manifest.get("stats", {}).get("ratio", 0.0),
                            "source": m.manifest.get("source", ""), "path": str(m.path)}
                           for m in store.list_compressed()]}

    def op_gpus(self, req, emit, cancel, conn):
        from .gpu import list_gpus
        from .hwprofile import describe, load
        return {"gpus": [{"index": g.index, "name": g.name, "arch": g.arch, "total": g.total, "usable": g.usable,
                          "supported": g.supported, "note": g.note, "pci": g.pci} for g in list_gpus()],
                "profile": describe(load())}

    def op_plan(self, req, emit, cancel, conn):
        return {"plan": self._plan_dict(self._make_plan(req)[1])}

    def op_mask(self, req, emit, cancel, conn):
        """The allowed tokens of one step of a constrained generate of this connection (spec/SPEC_50 §1)."""
        d = conn.masks.get(req.get("target"))
        if d is not None:
            d[int(req["step"])] = (str(req["allow"]), bool(req.get("eos")))
            self.wake.set()
        return {"found": d is not None}

    def op_cancel(self, req, emit, cancel, conn):
        ev = conn.cancel.get(req.get("target"))
        if ev is not None:
            ev.set()
        return {"found": ev is not None}

    def op_chat_template(self, req, emit, cancel, conn):
        path = str(Path(req["path"])) if req.get("path") else str(self._model(req["model"]).path)
        tok = self._toks.get(path)
        if tok is None:
            from transformers import AutoTokenizer
            tok = self._toks[path] = AutoTokenizer.from_pretrained(path)
        gp = bool(req.get("add_generation_prompt", True))
        kw = dict(req.get("kwargs") or {})          # extra template variables, e.g. enable_thinking
        text = tok.apply_chat_template(req["messages"], add_generation_prompt=gp, tokenize=False, **kw)
        ids = tok.apply_chat_template(req["messages"], add_generation_prompt=gp, tokenize=True, **kw)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return {"token_ids": list(ids), "text": text}

    def op_pull(self, req, emit, cancel, conn):
        # interim (stage 5 moves downloads to the Rust front end); not cancellable
        from .hub import download
        path = download(req["repo"], lambda d, t: emit({"ev": "progress", "i": d, "n": t, "msg": "bytes"}))
        return {"path": str(path)}

    def op_import(self, req, emit, cancel, conn):
        s = store.register_source(Path(req["dir"]).expanduser(), req.get("repo"))
        return {"name": s.name, "arch": s.arch, "size": s.size, "path": str(s.path)}

    def op_import_gguf(self, req, emit, cancel, conn):
        from .gguf import import_gguf
        out = import_gguf(Path(req["file"]).expanduser(), req["hf"], req.get("name"),
                          lambda i, n, msg: emit({"ev": "progress", "i": i, "n": n, "msg": msg}))
        return {"name": out.name, "path": str(out)}

    def _rm_plan(self, req):
        from .remove import plan_removal
        keep = {self.model.name} if self.model else set()
        return plan_removal(list(req["names"]), bool(req.get("force")), keep)

    def op_rm_plan(self, req, emit, cancel, conn):
        return {"items": [{"name": r.name, "kind": r.kind, "ok": r.ok, "text": r.describe()} for r in self._rm_plan(req)]}

    def op_rm(self, req, emit, cancel, conn):
        """Deletes what the plan allows (re-planned here, so a stale client cannot delete more)."""
        from .remove import execute
        out = []
        for r in self._rm_plan(req):
            out.append({"name": r.name, "ok": r.ok, "text": execute(r) if r.ok else r.describe()})
        return {"items": out}

    def op_shutdown(self, req, emit, cancel, conn):
        def bye():
            try:
                self.path.unlink()
            except OSError:
                pass
            os._exit(0)
        threading.Timer(0.2, bye).start()
        return {}

    # -------------------------------------------------------------- GPU ops (worker thread)
    def op_load(self, req, emit, cancel, conn):
        from .engine import Engine, GenParams
        m, plan = self._make_plan(req)
        if not plan.fits:
            raise ValueError(f"does not fit: {plan.message}")
        self._unload()
        t0 = time.time()

        def cb(i, n, msg):
            if cancel.is_set():
                raise Cancelled()
            emit({"ev": "progress", "i": i, "n": n, "msg": msg})
        eng = Engine(m, plan, cb)
        if req.get("warmup", True):
            emit({"ev": "progress", "i": 0, "n": 0, "msg": "warming up (compiling kernels)"})
            ids = eng.tok.encode("warm up " * 20)
            eng.prefill(ids, 0); eng.forward([ids[0]], len(ids))
            eng.tokens = list(ids)
            if eng.spec_ok(GenParams()):
                eng._spec_costs()        # speculative decoding: forwards of 2..8 tokens timed (spec/SPEC_46 §3)
            eng.reset()
        self.engine, self.model, self.plan = eng, m, plan
        return {"model": m.name, "path": str(m.path), "ctx": plan.ctx, "seqs": eng.nslots, "seconds": time.time() - t0,
                "eos_token_ids": sorted(eng.eos), "plan": self._plan_dict(plan)}

    def op_unload(self, req, emit, cancel, conn):
        self._unload()
        return {}

    def op_reset(self, req, emit, cancel, conn):
        if self.engine:
            self.engine.reset()
        return {}

    def op_bench(self, req, emit, cancel, conn):
        from .engine import bench
        if self.engine is None:
            raise ValueError("no model loaded")
        return bench(self.engine, [int(t) for t in req["token_ids"]], int(req.get("steps", 256)),
                     [int(p) for p in req.get("at") or []])

    def _progress(self, emit, cancel):
        def cb(p):
            if cancel.is_set():
                raise Cancelled()
            emit({"ev": "progress", "i": p.done, "n": p.total, "msg": f"{p.phase} {p.tensor} {p.message}".strip()})
        return cb

    def op_estimate(self, req, emit, cancel, conn):
        from .compress import estimate
        s = self._source(req["source"])
        est = estimate(s.path, cb=self._progress(emit, cancel))
        tot = lambda pick: sum(pick(e) for e in est.values())
        from .hwprofile import recommend
        cfg = json.loads((s.path / "config.json").read_text()) if (s.path / "config.json").exists() else None
        rec = None
        if cfg:
            try:
                rec = recommend(est, cfg)
            except Exception as e:         # a prediction must never fail the estimate itself
                print(f"recommend: {type(e).__name__}: {e}", file=sys.stderr)
        return {"raw": tot(lambda e: e["raw"] or 0), "speed": tot(lambda e: e["zn4"] or e["eh"] or e["raw"] or 0),
                "capacity": tot(lambda e: e["eh"] or e["zn4"] or e["raw"] or 0), "recommend": rec}

    def _gpu_list(self, req):
        if req.get("gpus") is None:
            return None
        from .gpu import list_gpus
        gs = list_gpus()
        sel = [g for i in req["gpus"] for g in gs if g.index == i]
        if len(sel) != len(req["gpus"]):
            raise ValueError(f"no such GPU in {list(req['gpus'])}")
        return sel

    @staticmethod
    def _logger(emit):
        lines = []
        def log(line):
            lines.append(line)
            emit({"ev": "progress", "i": 0, "n": 0, "msg": line.rstrip()})
        return lines, log

    def op_tune(self, req, emit, cancel, conn):
        from .hwprofile import describe, tune
        lines, log = self._logger(emit)
        prof = tune(self._gpu_list(req), req.get("keys"), bool(req.get("kernels")), log)
        return {"lines": lines + describe(prof)}

    def op_selftest(self, req, emit, cancel, conn):
        import contextlib
        from .gpu import list_gpus
        from .hwprofile import _Lines
        from .selftest import selftest
        lines, log = self._logger(emit)
        out = _Lines(log)
        with contextlib.redirect_stdout(out):
            fails = selftest(self._gpu_list(req) or list_gpus())
        if out.buf:
            log(out.buf)
        return {"lines": lines, "fails": fails}

    def op_export(self, req, emit, cancel, conn):
        from .export import export
        m = self._model(req["model"])
        check = bool(req.get("check"))
        out = None
        if not check:
            out = Path(req["out"]).expanduser() if req.get("out") else store.hf_dir() / m.manifest.get("source", m.name)
            if out.exists() and any(out.glob("*.safetensors")):
                raise ValueError(f"{out} already has safetensors files (use --out, or --check to only verify)")
        def cb(fn, d, t):
            if cancel.is_set():
                raise Cancelled()
            emit({"ev": "progress", "i": d, "n": t, "msg": fn})
        r = export(m, out, req.get("device", "cuda:0"), check, cb)
        return {"ok": r["ok"], "out": str(out) if out else None,
                "files": [{"name": fn, "ok": fr["ok"], "sha256": fr["sha256"], "expected": fr.get("expected")}
                          for fn, fr in r["files"].items()]}

    def op_compress(self, req, emit, cancel, conn):
        from .compress import compress
        s = self._source(req["source"])
        policy = req.get("policy", "speed")
        budget = req.get("budget_bytes")
        name = req.get("name") or f"{s.name}-{policy}"
        dest = store.models_dir() / name
        existed = dest.exists()
        try:
            out = compress(s.path, dest, policy, int(budget) if budget else None,
                           cb=self._progress(emit, cancel), source_name=s.name)
        except BaseException:
            if not existed:              # cancelled / failed: do not leave a half-written model behind
                import shutil
                shutil.rmtree(dest, ignore_errors=True)
            raise
        m = store.CompressedModel.open(out)
        st = m.manifest["stats"]
        return {"name": name, "path": str(out), "size": m.size, "ratio": st["ratio"], "seconds": st["seconds"],
                "budget_bytes": m.manifest.get("budget_bytes"), "budget_auto": bool(m.manifest.get("budget_auto"))}

    # -------------------------------------------------------------- listen
    def serve_forever(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.connect(str(self.path))
                raise SystemExit(f"lzllm serve: another engine is listening on {self.path}")
            except (ConnectionRefusedError, FileNotFoundError):
                self.path.unlink()           # stale socket of a dead daemon
            finally:
                probe.close()
        ls = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old = os.umask(0o177)                # socket file 0600: only this user can drive the GPU / files
        try:
            ls.bind(str(self.path))
        finally:
            os.umask(old)
        ls.listen(8)
        print(f"ready {self.path} pid {os.getpid()}", flush=True)
        sys.stdout.flush()
        os.dup2(2, 1)       # nobody reads our stdout after "ready": later prints must not fill (block) the pipe
        try:
            while not self.stop.is_set():
                s, _ = ls.accept()
                c = Conn(self, s)
                threading.Thread(target=c.run, daemon=True, name=f"conn{c.cid}").start()
        finally:
            ls.close()
            try:
                self.path.unlink()
            except OSError:
                pass


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="lzllm serve")
    ap.add_argument("--socket", type=Path, default=None, help=f"default {default_socket()}")
    ap.add_argument("--exit-with-stdin", action="store_true",
                    help="exit when stdin reaches EOF (the front end holds the pipe; its death closes it)")
    a = ap.parse_args(argv)
    path = a.socket or default_socket()
    srv = Server(path)
    if a.exit_with_stdin:
        def watch():
            try:
                while sys.stdin.buffer.read(4096):
                    pass
            finally:
                try:
                    path.unlink()
                except OSError:
                    pass
                os._exit(0)
        threading.Thread(target=watch, daemon=True).start()
    # A shell without job control (scripts, `cmd &` in `bash -c`) starts background jobs with SIGINT
    # ignored, and Python then never installs its KeyboardInterrupt handler: `kill -INT` would be a no-op
    # and `wait` would hang. Install the handlers explicitly; SIGTERM shuts down the same way.
    def on_signal(signum, frame):
        raise KeyboardInterrupt
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, on_signal)
    try:
        srv.serve_forever()              # its finally closes the listener and removes the socket
    except KeyboardInterrupt:
        pass
    # Same exit as the shutdown op: skip interpreter finalization, which would run while the GPU worker
    # (a daemon thread) may still be inside a kernel / driver call.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

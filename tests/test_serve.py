"""Engine daemon (lzllm/serve.py) end to end: spawn, immediate ops, errors, load, token streaming identical to
the in-process engine, KV prefix reuse, cancel (running and queued), concurrent status, a second connection,
bench, shutdown.

  python tests/test_serve.py [model] [gpu]"""
import os, sys, tempfile, threading, time
from pathlib import Path

from lzllm.client import EngineClient, EngineError

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen2.5-0.5B-Instruct-speed"
GPU = int(sys.argv[2]) if len(sys.argv) > 2 else 0
fails = 0


def check(ok, what, detail=""):
    global fails
    fails += not ok
    print(f"[{'OK' if ok else 'FAIL'}] {what}" + (f"  {detail}" if detail else ""))


def expect_error(fn, kind_or_text):
    try:
        fn()
    except EngineError as e:
        return kind_or_text in (e.kind, ) or kind_or_text in str(e)
    return False


sock = Path(tempfile.mkdtemp(prefix="lzllm-test-")) / "engine.sock"
t0 = time.time()
with EngineClient.spawn(sock) as c:
    print(f"spawned in {time.time() - t0:.1f}s")
    h = c.call("hello")
    check(h["protocol"] == 1 and h["pid"] > 0, "hello", f"{h['backend']} torch {h['torch']} triton {h['triton']}")
    check(oct(sock.stat().st_mode & 0o777) == "0o600", "socket mode 0600")
    g = c.call("gpus")["gpus"]
    check(len(g) >= 1 and all("usable" in x for x in g), "gpus", ", ".join(f"cuda:{x['index']} {x['name']}" for x in g))
    lst = c.call("list")
    check(any(m["name"] == MODEL for m in lst["models"]), "list", f"{len(lst['sources'])} sources, {len(lst['models'])} models")
    p = c.call("plan", model=MODEL, gpus=[GPU], ctx=4096)["plan"]
    check(p["fits"] and p["ctx"] == 4096, "plan", p["message"])

    check(expect_error(lambda: c.call("nosuch"), "ProtocolError"), "unknown op -> error")
    check(expect_error(lambda: c.call("plan", model="nosuch"), "not found"), "unknown model -> error")
    check(expect_error(lambda: c.call("generate", token_ids=[1, 2]), "no model loaded"), "generate before load -> error")
    check(expect_error(lambda: c.call("load", model=MODEL, gpus=[99]), "no such GPU"), "bad gpu -> error")

    t0 = time.time()
    prog = [ev for ev in c.stream("load", model=MODEL, gpus=[GPU], ctx=4096) if ev["ev"] == "progress"]
    st = c.call("status")
    check(st["model"] == MODEL and st["ctx"] == 4096, "load", f"{len(prog)} progress events, {time.time() - t0:.1f}s, "
          f"layers on {sorted(set(st['layers']))}")

    msgs = [{"role": "user", "content": "富士山の高さは？"}]
    ids = c.call("chat_template", model=MODEL, messages=msgs)["token_ids"]
    toks, done = [], None
    for ev in c.stream("generate", token_ids=ids, max_new_tokens=40, temperature=0):
        if ev["ev"] == "token": toks.append(ev["t"])
        else: done = ev
    check(done["new_tokens"] == len(toks) and done["reason"] in ("eos", "length"), "generate streams tokens",
          f"{len(toks)} tok, {done['decode_tps']:.1f} tok/s, reason {done['reason']}")

    # same prompt after reset: full prefill again, same output. (Without reset everything but the last prompt
    # token comes from the KV cache and that token runs through the fused M=1 path instead of the prefill
    # GEMM, so greedy text may diverge after a few dozen tokens -- the same as in the in-process engine.)
    c.call("reset")
    d_r = c.call("status")
    toks2 = [ev["t"] for ev in c.stream("generate", token_ids=ids, max_new_tokens=40, temperature=0) if ev["ev"] == "token"]
    check(d_r["cached_tokens"] == 0 and toks2 == toks, "reset, then the same prompt gives the same tokens")
    c.call("reset")
    evs = list(c.stream("generate", token_ids=ids, max_new_tokens=40, temperature=0, logprobs=2))
    tev, dn = [e for e in evs if e["ev"] == "token"], evs[-1]
    check([e["t"] for e in tev] == toks and all(e["lp"] <= 0 and len(e["top"]) == 2 and e["top"][0][0] == e["t"]
                                                 for e in tev) and "spec_drafted" in dn and "spec_accepted" in dn,
          "logprobs in token events, speculative stats in done",
          f"drafted {dn.get('spec_drafted')}, accepted {dn.get('spec_accepted')}")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(st["path"])
    msgs2 = msgs + [{"role": "assistant", "content": tok.decode(toks, skip_special_tokens=True)},
                    {"role": "user", "content": "では、エベレストは？"}]
    ids2 = c.call("chat_template", model=MODEL, messages=msgs2)["token_ids"]
    d2 = c.call("generate", token_ids=ids2, max_new_tokens=8, temperature=0)
    check(d2["cached_tokens"] >= len(ids), "second turn reuses the KV prefix", f"{d2['cached_tokens']} cached, "
          f"{d2['prompt_tokens']} prefilled")

    # running cancel + status answered while generating + queued cancel
    ra = c.send("generate", token_ids=ids, max_new_tokens=3000, temperature=0.8, top_p=0.95, seed=1)
    rb = c.send("generate", token_ids=ids, max_new_tokens=50, temperature=0)
    n, st_mid, t_status, da = 0, None, None, None
    for ev in c.events(ra):
        if ev["ev"] == "token":
            n += 1
            if n == 5:
                ts = time.perf_counter(); st_mid = c.call("status"); t_status = time.perf_counter() - ts
                c.cancel(rb); c.cancel(ra)
        else:
            da = ev
    check(st_mid["running"] is not None and st_mid["queued"] == 1, "status while generating",
          f"running {st_mid['running']}, queued {st_mid['queued']}, answered in {t_status * 1e3:.1f} ms")
    check(da["reason"] == "cancel" and da["new_tokens"] < 50, "cancel a running generation", f"stopped after {da['new_tokens']} tok")
    db = list(c.events(rb))
    check(len(db) == 1 and db[0]["reason"] == "cancel" and db[0]["new_tokens"] == 0, "cancel a queued generation")

    with EngineClient.connect(sock) as c2:
        check(c2.call("status")["model"] == MODEL, "second connection")

    b = c.call("bench", token_ids=(ids * 20)[:200], steps=64)
    check(b["decode_tps"] > 0 and b["prefill_tps"] > 0, "bench", f"prefill {b['prefill_tps']:.0f} tok/s, decode "
          f"{b['decode_tps']:.1f} tok/s")
    check(c.call("status")["cached_tokens"] == 0, "bench resets the cache")
    ctx = c.call("status")["ctx"]
    b = c.call("bench", token_ids=(ids * 20)[:200], steps=64, at=[64, ctx])
    check([a["pos"] for a in b["at"]] == [64, ctx] and all(a["decode_tps"] > 0 for a in b["at"]),
          "bench at positions", ", ".join(f"@{a['pos']} {a['decode_tps']:.1f} tok/s" for a in b["at"]))
    check(expect_error(lambda: c.call("bench", token_ids=(ids * 20)[:200], steps=64, at=[ctx + 1]), "must be in"),
          "bench past ctx is refused")
    # KV slots + batched decode (spec/SPEC_48): three requests at once, alternating conversations, a cancel
    c.call("load", model=MODEL, gpus=[GPU], ctx=4096, seqs=3)
    st = c.call("status")
    check(st["seqs"] == 3 and st["batch"] == (os.environ.get("LZLLM_BATCH", "1") != "0"), "load with 3 KV slots",
          f"batched decode {st['batch']}")
    qs = [c.call("chat_template", model=MODEL, messages=[{"role": "user", "content": q}])["token_ids"]
          for q in ("富士山の高さは？", "Name three colours.", "What is 17 * 3?")]
    solo = []
    for q in qs:
        c.call("reset")
        solo.append([ev["t"] for ev in c.stream("generate", token_ids=q, max_new_tokens=24, temperature=0,
                                                speculative=False) if ev["ev"] == "token"])
    c.call("reset")
    rids = [c.send("generate", token_ids=q, max_new_tokens=24, temperature=0, speculative=False) for q in qs]
    time.sleep(0.05)
    st_mid = c.call("status")
    got = [[ev["t"] for ev in c.events(r) if ev["ev"] == "token"] for r in rids]
    agree = [next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b))) for a, b in zip(got, solo)]
    check(all(len(g) == len(s) for g, s in zip(got, solo)) and min(agree) >= 8, "three requests at once",
          f"tokens {[len(g) for g in got]}, agree with solo runs for {agree}, running {st_mid['running']}")
    d1 = c.call("generate", token_ids=qs[0] + solo[0][:4], max_new_tokens=4, temperature=0)
    d2 = c.call("generate", token_ids=qs[1] + solo[1][:4], max_new_tokens=4, temperature=0)
    d3 = c.call("generate", token_ids=qs[0] + solo[0][:6], max_new_tokens=4, temperature=0)
    check(d1["cached_tokens"] >= len(qs[0]) and d2["cached_tokens"] >= len(qs[1]) and d3["cached_tokens"] >= len(qs[0]),
          "alternating conversations keep their KV", f"cached {d1['cached_tokens']}, {d2['cached_tokens']}, "
          f"{d3['cached_tokens']}")
    ra = c.send("generate", token_ids=qs[0], max_new_tokens=2000, temperature=0.8, seed=3)
    rb = c.send("generate", token_ids=qs[1], max_new_tokens=30, temperature=0)
    n, da = 0, None
    for ev in c.events(ra):
        if ev["ev"] == "token":
            n += 1
            if n == 3:
                c.cancel(ra)
        else:
            da = ev
    db = list(c.events(rb))[-1]
    check(da["reason"] == "cancel" and db["reason"] in ("eos", "length") and db["new_tokens"] > 0,
          "cancelling one request leaves the other running", f"{da['reason']} / {db['reason']} {db['new_tokens']} tok")
    s1 = [ev["t"] for ev in c.stream("generate", token_ids=qs[2], max_new_tokens=12, temperature=0.9, seed=7) if ev["ev"] == "token"]
    list(c.stream("generate", token_ids=qs[0], max_new_tokens=30, temperature=0.9))    # draws from the global RNG
    s2 = [ev["t"] for ev in c.stream("generate", token_ids=qs[2], max_new_tokens=12, temperature=0.9, seed=7) if ev["ev"] == "token"]
    check(s1 == s2 and len(s1) > 0, "a seeded request has its own random generator")
    c.call("unload")
    check(c.call("status")["model"] is None, "unload")
    proc = c.proc

# in-process engine on the same GPU: the daemon must give exactly the same greedy tokens
from lzllm.engine import Engine, GenParams
from lzllm.gpu import list_gpus
from lzllm.placement import make_plan
from lzllm.store import list_compressed
m = next(x for x in list_compressed() if x.name == MODEL)
eng = Engine(m, make_plan(m, [g for g in list_gpus() if g.index == GPU], 4096, True))
ref = list(eng.generate_ids(ids, GenParams(max_new_tokens=40, temperature=0)))
check(ref == toks, "same tokens as the in-process engine", f"{len(ref)} tok")
check(proc.poll() is not None and not sock.exists(), "daemon exits when the client closes", f"code {proc.poll()}")

print("-> all passed" if not fails else f"-> {fails} FAILED")
sys.exit(1 if fails else 0)

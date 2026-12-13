"""OpenAI-compatible API (spec/SPEC_28_openai_api.md): start `lzllm api` on a small model and call it over HTTP.

  python tests/test_openai_api.py [model]      (default Qwen--Qwen3-0.6B-speed; needs rust/target/release/lzllm)"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "rust" / "target" / "release" / "lzllm"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen--Qwen3-0.6B-speed"
KEY = "test-key"
fails = 0


def ok(tag, cond):
    global fails
    fails += not cond
    print(f"{'ok  ' if cond else 'FAIL'} {tag}", flush=True)


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close()
    return p


PORT = free_port()
BASE = f"http://127.0.0.1:{PORT}"


def call(method, path, body=None, key=KEY, raw=False):
    req = urllib.request.Request(BASE + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {key}"} if key else {})})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read().decode()
            return r.status, (data if raw else json.loads(data))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


if not EXE.exists():
    raise SystemExit(f"build the Rust front end first: cd rust && cargo build --release ({EXE})")
srv = subprocess.Popen([str(EXE), "api", "--model", MODEL, "--port", str(PORT), "--ctx", "2048", "--api-key", KEY],
                       stderr=subprocess.PIPE, text=True)
try:
    t0 = time.time()
    while True:
        try:
            if call("GET", "/health")[1].get("model") == MODEL:
                break
        except (urllib.error.URLError, ConnectionError):
            pass
        if srv.poll() is not None or time.time() - t0 > 300:
            raise SystemExit(f"server did not start: {srv.stderr.read()}")
        time.sleep(1)
    print(f"    server up in {time.time() - t0:.0f}s", flush=True)

    st, r = call("GET", "/v1/models", key=None)
    ok("no API key: 401", st == 401 and r["error"]["code"] == "invalid_api_key")
    st, r = call("GET", "/v1/models")
    ok("/v1/models lists the loaded model first", st == 200 and r["data"][0]["id"] == MODEL)

    msgs = [{"role": "user", "content": "What is 2+3? Answer with just the number."}]
    kw = {"enable_thinking": False}
    st, r = call("POST", "/v1/chat/completions", {"model": MODEL, "messages": msgs, "temperature": 0,
                                                  "max_tokens": 32, "chat_template_kwargs": kw})
    text = r["choices"][0]["message"]["content"] if st == 200 else ""
    print(f"    chat: {text!r}  usage {r.get('usage')}")
    ok("chat completion", st == 200 and r["object"] == "chat.completion" and "5" in text
       and r["choices"][0]["finish_reason"] == "stop" and r["usage"]["completion_tokens"] > 0)

    # same answer as `lzllm run` (same template, greedy)
    run = subprocess.run([str(EXE), "run", MODEL, "--ctx", "2048", "--prompt", msgs[0]["content"], "--temperature", "0",
                          "--max-tokens", "32", "--template-var", "enable_thinking=false"],
                         capture_output=True, text=True, timeout=600)
    out = run.stdout.split("\n[prefill")[0]
    ok("temperature 0 matches `lzllm run`", out.rstrip().endswith(text.rstrip()) and text.strip() != "")

    st, s = call("POST", "/v1/chat/completions", {"model": MODEL, "messages": msgs, "temperature": 0, "max_tokens": 32,
                                                  "stream": True, "stream_options": {"include_usage": True},
                                                  "chat_template_kwargs": kw}, raw=True)
    events = [ln[6:] for ln in s.split("\n") if ln.startswith("data: ")]
    chunks = [json.loads(e) for e in events if e != "[DONE]"]
    streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    ok("stream: same text, finish_reason, usage chunk, [DONE]",
       st == 200 and streamed == text and events[-1] == "[DONE]"
       and any(c["choices"] and c["choices"][0]["finish_reason"] == "stop" for c in chunks)
       and chunks[-1]["usage"]["completion_tokens"] == r["usage"]["completion_tokens"])

    st, r = call("POST", "/v1/chat/completions", {"model": MODEL, "max_tokens": 5, "temperature": 0,
                                                  "messages": [{"role": "user", "content": "Count from 1 to 50."}]})
    ok("max_tokens: finish_reason length", st == 200 and r["choices"][0]["finish_reason"] == "length"
       and r["usage"]["completion_tokens"] == 5)

    st, r = call("POST", "/v1/completions", {"model": MODEL, "prompt": "1, 2, 3, 4,", "max_tokens": 40,
                                             "temperature": 0, "stop": [" 8"]})
    t = r["choices"][0]["text"] if st == 200 else ""
    print(f"    completion with stop: {t!r}")
    ok("completions + stop string", st == 200 and r["object"] == "text_completion" and " 8" not in t
       and "7" in t and r["choices"][0]["finish_reason"] == "stop")

    st, s = call("POST", "/v1/completions", {"model": MODEL, "prompt": "1, 2, 3, 4,", "max_tokens": 40,
                                             "temperature": 0, "stop": [" 8"], "stream": True}, raw=True)
    ev = [json.loads(ln[6:]) for ln in s.split("\n") if ln.startswith("data: ") and ln != "data: [DONE]"]
    ok("streamed stop string is not leaked", "".join(e["choices"][0]["text"] for e in ev) == t)

    # logprobs (spec/SPEC_47_logprobs.md)
    st, r = call("POST", "/v1/chat/completions", {"model": MODEL, "messages": msgs, "temperature": 0, "max_tokens": 32,
                                                  "logprobs": True, "top_logprobs": 3, "chat_template_kwargs": kw})
    lc = r["choices"][0]["logprobs"]["content"] if st == 200 else []
    ok("chat logprobs: one per token, text, top 3 descending, greedy token first",
       st == 200 and len(lc) == r["usage"]["completion_tokens"]
       and "".join(e["token"] for e in lc).strip() == r["choices"][0]["message"]["content"].strip()
       and all(e["logprob"] <= 0 and len(e["top_logprobs"]) == 3 for e in lc)
       and all([t["logprob"] for t in e["top_logprobs"]] == sorted([t["logprob"] for t in e["top_logprobs"]], reverse=True)
               for e in lc)
       and all(e["top_logprobs"][0]["token"] == e["token"] and abs(e["top_logprobs"][0]["logprob"] - e["logprob"]) < 1e-6
               for e in lc)
       and all(bytes(e["bytes"]).decode("utf-8", "replace") == e["token"] for e in lc if "\ufffd" not in e["token"]))
    print(f"    chat logprobs: {[(e['token'], round(e['logprob'], 3)) for e in lc[:4]]}")
    st, s = call("POST", "/v1/chat/completions", {"model": MODEL, "messages": msgs, "temperature": 0, "max_tokens": 32,
                                                  "logprobs": True, "stream": True, "chat_template_kwargs": kw}, raw=True)
    chunks = [json.loads(ln[6:]) for ln in s.split("\n") if ln.startswith("data: ") and ln != "data: [DONE]"]
    sl = [e for c in chunks if c["choices"] and c["choices"][0]["logprobs"] for e in c["choices"][0]["logprobs"]["content"]]
    # against a repeated request with the same KV cache state (the first request prefilled the whole prompt; later
    # ones reuse it and run the last prompt token alone, which rounds differently)
    st2, r2 = call("POST", "/v1/chat/completions", {"model": MODEL, "messages": msgs, "temperature": 0, "max_tokens": 32,
                                                    "logprobs": True, "chat_template_kwargs": kw})
    lc2 = r2["choices"][0]["logprobs"]["content"] if st2 == 200 else []
    dl = max((abs(a["logprob"] - b["logprob"]) for a, b in zip(sl, lc2)), default=0.0)
    ok(f"stream chat logprobs: same tokens and values as without stream (max diff {dl:.1e})",
       st == 200 and [e["token"] for e in sl] == [e["token"] for e in lc2] == [e["token"] for e in lc] and dl < 1e-6
       and all(a["top_logprobs"] == [] for a in sl))
    st, r = call("POST", "/v1/completions", {"model": MODEL, "prompt": "1, 2, 3, 4,", "max_tokens": 40,
                                             "temperature": 0, "stop": [" 8"], "logprobs": 2})
    lp = r["choices"][0]["logprobs"] if st == 200 else {}
    t = r["choices"][0]["text"] if st == 200 else ""
    ok("completions logprobs: tokens before the stop string, offsets, top 2",
       st == 200 and len(lp["tokens"]) == len(lp["token_logprobs"]) == len(lp["text_offset"]) == len(lp["top_logprobs"]) > 0
       and "".join(lp["tokens"]).startswith(t) and " 8" not in "".join(lp["tokens"])[: len(t)]
       and all(o < len(t) for o in lp["text_offset"]) and lp["text_offset"] == sorted(lp["text_offset"])
       and all(len(m) <= 2 for m in lp["top_logprobs"]))
    print(f"    completion logprobs: {list(zip(lp.get('tokens', []), lp.get('text_offset', [])))[-3:]} for {t!r}")
    st, r = call("POST", "/v1/chat/completions", {"model": MODEL, "messages": msgs, "top_logprobs": 2})
    ok("top_logprobs without logprobs: 400", st == 400)
    st, r = call("POST", "/v1/completions", {"model": MODEL, "prompt": "x", "logprobs": 21})
    ok("logprobs > 20: 400", st == 400)

    st, r = call("POST", "/v1/chat/completions", {"model": "no-such-model", "messages": msgs})
    ok("unknown model: 404", st == 404 and r["error"]["code"] == "model_not_found")
    st, r = call("POST", "/v1/chat/completions", {"model": MODEL, "messages": msgs, "n": 2})
    ok("n > 1: 400", st == 400)
    st, r = call("POST", "/v1/chat/completions", {"model": MODEL, "messages": msgs,
                                                  "tools": [{"type": "function", "function": {"name": "f"}}]})
    ok("tools: 400", st == 400 and "tool" in r["error"]["message"])
    st, r = call("POST", "/v1/chat/completions", {"model": MODEL})
    ok("no messages: 400", st == 400)

    try:          # optional: the official SDK
        from openai import OpenAI
        c = OpenAI(base_url=BASE + "/v1", api_key=KEY)
        rr = c.chat.completions.create(model=MODEL, messages=msgs, temperature=0, max_tokens=32,
                                       extra_body={"chat_template_kwargs": kw})
        ok("openai SDK", rr.choices[0].message.content == text)
    except ImportError:
        print("    (openai SDK not installed: skipped)")
finally:
    srv.terminate()
    srv.wait(timeout=30)
print("-> all passed" if not fails else f"-> {fails} FAILED")
raise SystemExit(1 if fails else 0)

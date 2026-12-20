"""Ollama-compatible API (spec/SPEC_51_ollama_api.md): start `lzllm api` on a small model and call /api/... over HTTP
the way Ollama clients (AnythingLLM, Open WebUI, the `ollama` package) do.

  python tests/test_ollama_api.py [model]      (default Qwen--Qwen3-0.6B-capacity; needs rust/target/release/lzllm)"""
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "rust" / "target" / "release" / "lzllm"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen--Qwen3-0.6B-capacity"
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


def request(method, path, body=None, key=KEY):
    return urllib.request.Request(BASE + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                  headers={"Content-Type": "application/json",
                                           **({"Authorization": f"Bearer {key}"} if key else {})})


def call(method, path, body=None, key=KEY, raw=False):
    try:
        with urllib.request.urlopen(request(method, path, body, key), timeout=300) as r:
            data = r.read().decode()
            return r.status, (data if raw else json.loads(data)), r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode()), e.headers.get("Content-Type", "")


def lines(path, body):
    """A streamed (NDJSON) answer: the parsed lines, as they come."""
    with urllib.request.urlopen(request("POST", path, body), timeout=300) as r:
        ctype = r.headers.get("Content-Type", "")
        return ctype, [json.loads(l) for l in r if l.strip()]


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

    st, r, _ = call("GET", "/", key=None, raw=True)
    ok("GET / (no key): Ollama is running", st == 200 and r == "Ollama is running")
    st, r, _ = call("GET", "/api/version", key=None)
    ok("/api/version (no key)", st == 200 and r["version"].count(".") == 2)
    st, r, _ = call("GET", "/api/tags", key=None)
    ok("/api/tags without the key: 401 {error}", st == 401 and isinstance(r.get("error"), str))
    st, r, _ = call("GET", "/api/tags")
    m0 = r["models"][0] if st == 200 and r.get("models") else {}
    ok("/api/tags lists the loaded model first", m0.get("name") == MODEL and m0.get("model") == MODEL
       and m0.get("size", 0) > 0 and m0["details"]["format"] and "T" in m0.get("modified_at", ""))
    st, r, _ = call("POST", "/api/show", {"model": MODEL + ":latest"})
    cl = [v for k, v in r.get("model_info", {}).items() if k.endswith(".context_length")] if st == 200 else []
    print(f"    show: details {r.get('details')}  capabilities {r.get('capabilities')}  ctx {cl}")
    ok("/api/show: context_length = the loaded ctx, capabilities", cl == [2048]
       and "completion" in r["capabilities"] and r["model_info"]["general.architecture"])
    st, r, _ = call("POST", "/api/show", {"model": "no-such-model"})
    ok("/api/show unknown model: 404 {error}", st == 404 and "not found" in r["error"])
    st, r, _ = call("GET", "/api/ps")
    ok("/api/ps: the loaded model", st == 200 and [m["name"] for m in r["models"]] == [MODEL]
       and r["models"][0]["context_length"] == 2048)

    q = "What is 2+3? Answer with just the number."
    msgs = [{"role": "user", "content": q}]
    greedy = {"temperature": 0, "num_predict": 32}
    st, r, ctype = call("POST", "/api/chat", {"model": MODEL, "messages": msgs, "stream": False, "think": False,
                                              "options": greedy})
    text = r["message"]["content"] if st == 200 else ""
    print(f"    chat: {text!r}  eval_count {r.get('eval_count')}  prompt_eval_count {r.get('prompt_eval_count')}")
    ok("chat, not streamed", st == 200 and "json" in ctype and r["done"] is True and r["done_reason"] == "stop"
       and r["message"]["role"] == "assistant" and "5" in text and r["model"] == MODEL
       and r["eval_count"] > 0 and r["prompt_eval_count"] > 0 and r["total_duration"] >= r["eval_duration"] > 0
       and "T" in r["created_at"])
    st, o, _ = call("POST", "/v1/chat/completions", {"model": MODEL, "messages": msgs, "temperature": 0, "max_tokens": 32,
                                                     "chat_template_kwargs": {"enable_thinking": False}})
    ok("same text as /v1/chat/completions (greedy)", st == 200 and o["choices"][0]["message"]["content"] == text)

    ctype, ls = lines("/api/chat", {"model": MODEL, "messages": msgs, "think": False, "options": greedy})
    streamed = "".join(l["message"]["content"] for l in ls)
    ok("chat streamed by default (NDJSON), same text, closing line", "ndjson" in ctype and len(ls) >= 3
       and all(not l["done"] for l in ls[:-1]) and ls[-1]["done"] and ls[-1]["done_reason"] == "stop"
       and ls[-1]["eval_count"] == r["eval_count"] and streamed == text)

    st, r, _ = call("POST", "/api/chat", {"model": MODEL + ":latest", "messages": msgs, "stream": False, "think": False,
                                          "options": {"temperature": 0, "num_predict": 3}})
    ok("num_predict -> done_reason length, ':latest' accepted", st == 200 and r["done_reason"] == "length"
       and r["eval_count"] == 3)

    st, r, _ = call("POST", "/api/generate", {"model": MODEL, "prompt": q, "stream": False, "think": False,
                                              "options": greedy})
    print(f"    generate: {r.get('response')!r}")
    ok("generate (templated) = chat", st == 200 and r["response"] == text and r["done"] and "message" not in r)
    ctype, ls = lines("/api/generate", {"model": MODEL, "prompt": "1, 2, 3, 4,", "raw": True,
                                        "options": {"temperature": 0, "num_predict": 24, "stop": [" 8"]}})
    raw = "".join(l["response"] for l in ls)
    print(f"    generate raw: {raw!r}")
    ok("generate raw, stop string", raw.startswith(" 5, 6, 7,") and " 8" not in raw and ls[-1]["done_reason"] == "stop")

    st, r, _ = call("POST", "/api/chat", {"model": MODEL, "stream": False, "format": "json", "think": False,
                                          "messages": [{"role": "user", "content": "Give a JSON object with the keys "
                                                                                   "name and age for Alice, 30."}],
                                          "options": {"temperature": 0, "num_predict": 64}})
    try:
        js = json.loads(r["message"]["content"])
    except (ValueError, KeyError):
        js = None
    print(f"    format json: {r.get('message', {}).get('content')!r}")
    ok("format: json -> a JSON object", st == 200 and isinstance(js, dict))

    st, r, _ = call("POST", "/api/chat", {"model": MODEL, "messages": []})
    ok("empty messages: load only", st == 200 and r["done"] and r["done_reason"] == "load")
    st, r, _ = call("POST", "/api/generate", {"model": MODEL})
    ok("empty prompt: load only", st == 200 and r["done_reason"] == "load" and r["response"] == "")

    st, r, _ = call("POST", "/api/chat", {"model": MODEL, "stream": False,
                                          "messages": [{"role": "user", "content": "hi", "images": ["AAAA"]}]})
    ok("images: 400 {error}", st == 400 and "images" in r["error"])
    st, r, _ = call("POST", "/api/chat", {"model": "no-such-model", "stream": False, "messages": msgs})
    ok("unknown model: 404 {error}", st == 404 and isinstance(r["error"], str))
    st, r, _ = call("POST", "/api/embed", {"model": MODEL, "input": "x"})
    ok("unserved path: 404 {error}", st == 404 and "not served" in r["error"])
finally:
    srv.terminate()
    srv.wait(timeout=30)

print("-> all passed" if fails == 0 else f"-> {fails} FAILED")
sys.exit(fails > 0)

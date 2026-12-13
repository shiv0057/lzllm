"""Aggregate decode speed of concurrent requests through the engine daemon (spec/SPEC_48_batched_decode.md §6).

usage: python tests/bench_batch.py [model] [gpu] [counts]   (default: Qwen--Qwen3-8B-speed on GPU 0, 1,2,4,8)

Loads the model with as many KV slots as the largest count, then for each count N sends N generate requests
at once (different prompts, 256 new tokens each, greedy, no EOS stop, no speculative decoding) and reports the
total generated tokens / wall time from the first request to the last reply, and the mean per-request decode
Tok/s.
"""
import sys
import tempfile
import time
from pathlib import Path

from lzllm.client import EngineClient

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen--Qwen3-8B-speed"
GPU = int(sys.argv[2]) if len(sys.argv) > 2 else 0
COUNTS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "1,2,4,8").split(",")]
NEW = 256
TOPICS = ["the sea", "mountains", "a city at night", "autumn", "trains", "the moon", "a library", "rain"]

sock = Path(tempfile.mkdtemp(prefix="lzllm-bench-")) / "engine.sock"
with EngineClient.spawn(sock) as c:
    c.call("load", model=MODEL, gpus=[GPU], ctx=4096, seqs=max(COUNTS))
    st = c.call("status")
    print(f"{MODEL} on cuda:{GPU}, {st['seqs']} KV slots, batched decode {st['batch']}")
    prompts = [c.call("chat_template", model=MODEL, messages=[{"role": "user", "content": f"Write a long story about {t}."}])
               ["token_ids"] for t in TOPICS]
    for t in prompts[:2]:      # warm-up (kernels for every batch size are compiled on first use)
        c.call("generate", token_ids=t, max_new_tokens=8, temperature=0, speculative=False)
    rows = []
    for n in COUNTS:
        for k in range(1, n + 1):               # compile M = 1..n once
            rs = [c.send("generate", token_ids=prompts[i % len(prompts)], max_new_tokens=4, temperature=0,
                         speculative=False, stop_token_ids=[]) for i in range(k)]
            [list(c.events(r)) for r in rs]
        c.call("reset")
        t0 = time.perf_counter()
        rs = [c.send("generate", token_ids=prompts[i % len(prompts)], max_new_tokens=NEW, temperature=0,
                     speculative=False) for i in range(n)]
        dones = [list(c.events(r))[-1] for r in rs]
        wall = time.perf_counter() - t0
        tot = sum(d["new_tokens"] for d in dones)
        per = sum(d["decode_tps"] for d in dones) / n
        rows.append((n, tot / wall, per))
        print(f"  {n} at once: {tot} tokens in {wall:.2f} s -> {tot / wall:7.1f} Tok/s total, "
              f"{per:6.1f} Tok/s per request (decode)", flush=True)
    base = rows[0][1]
    print("total vs 1 request: " + ", ".join(f"{n}: {t / base:.2f}x" for n, t, _ in rows))

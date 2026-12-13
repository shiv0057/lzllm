# 仕様 #47: API の logprobs

対象: `lzllm/engine.py`（`logprobs_of`、`generate_ids(logprobs=, lps=)`）、`lzllm/serve.py`（`generate` の `logprobs`）、`rust/src/api.rs`（OpenAI 互換の `logprobs`）、`tests/test_openai_api.py`、`tests/test_spec.py`。計画: SPEC_42 §2.5（段階 B）。

## 1. 目的

評価（選択肢の尤度、校正）、分類、出力の確信度を使う道具（Open WebUI の表示、LLM の評価の枠組み）が OpenAI 互換の `logprobs` を要る。今は 400 で断っている。

## 2. 値の定義

* 出した token ごとに、その位置の logits の `log_softmax`（fp32）の値。**温度・top-k・top-p をかける前**の分布（OpenAI と vLLM の既定と同じ）。温度 0 でも同じ。
* 上位 n 個（`top`）も同じ分布で、確率の大きい順。
* 先読み（SPEC_46）の時も、受理した下書きの token はその検証の forward の行、最後の token はその行の logits から取る。先読みなしの値とは T > 1 の forward の丸めの分だけ違うことがある（試験: 最初の 32 token で差 0.1 未満）。

## 3. serve（engine の口）

`generate` の `logprobs`（整数 0〜20、なし = 求めない）。各 `token` の event に `lp`（float）と `top`（`[[id, logprob], ...]`、n 個）を足す。求めない時の event は今と同じ（`{"ev": "token", "t": id}`）。

## 4. OpenAI 互換の API

要求:

* chat: `logprobs: true`、`top_logprobs`（0〜20、既定 0）。`top_logprobs` だけで `logprobs` が true でなければ 400。
* completions: `logprobs`（整数 0〜20。OpenAI は 5 まで）。`echo` は対象外（今まで通り）。

応答:

* chat: `choices[0].logprobs = {"content": [{"token", "logprob", "bytes", "top_logprobs": [{"token", "logprob", "bytes"}]}]}`。stream では各 chunk に、その chunk の text を作った token の分。
* completions: `{"tokens", "token_logprobs", "top_logprobs": [{token: logprob}], "text_offset"}`。stream も同じ形で chunk の分。
* `token` は 1 token だけを detokenize した文字列。UTF-8 の途中で切れた token は U+FFFD を含む。`bytes` は tokenizer の語彙の表記（byte-level BPE）を元の byte に戻したもの。それができない語彙では `token` の UTF-8。
* 停止文字列で text を切った時、切った位置より後から始まる token の分は出さない。stream では、まだ出していない text（停止文字列の可能性で保留中）の token の分も保留する。

## 5. 検証

* `tests/test_spec.py`: token ごとに 1 つ、上位 n 個、温度 0 で選んだ token が上位 1 位、先読みあり・なしの差。
* `tests/test_openai_api.py`: chat（非 stream / stream）と completions で、logprobs の数が `completion_tokens` と一致、token をつなぐと text、logprob ≤ 0、上位が降順、選んだ token が上位 1 位（温度 0）、`top_logprobs` だけは 400、停止文字列で切った後の token が入らない。

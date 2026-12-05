# 仕様 #28: OpenAI 互換の HTTP API（`lzllm api`）

対象: 新規 `rust/src/api.rs`、`rust/src/main.rs`（サブコマンド）、`rust/Cargo.toml`（`tiny_http`）

## 1. 目的と範囲

OpenAI の API に対応したクライアント（`openai` SDK、curl、Open WebUI、エディタの拡張など）から lzllm のモデルを使えるようにする。

```bash
lzllm api --model Qwen--Qwen3-8B-speed [--host 127.0.0.1] [--port 8000] [--gpus 1,0] [--ctx 8192] [--api-key KEY]
```

* Rust の `lzllm` に入れる（SPEC_27: 入口は Rust だけ）。チャットテンプレートとトークナイザーは Rust 側（`chat.rs`、TUI・`run` と同じ）、生成はエンジンの `generate` op。
* HTTP は `tiny_http`（同期、依存が小さい）。リクエストごとにスレッドを 1 つ使う。GPU の処理はエンジンが 1 つずつ順に行うので、同時に来たリクエストは順番待ちになる。
* 対象のエンドポイント:

| メソッド | パス | 内容 |
| :-- | :-- | :-- |
| GET | `/v1/models` | 圧縮済みモデルの一覧（読み込み中のものが先頭） |
| POST | `/v1/chat/completions` | チャット（`stream` あり / なし） |
| POST | `/v1/completions` | テキストの続き（`prompt` は文字列。テンプレートを通さない） |
| GET | `/health` | `{"status": "ok", "model": <読み込み中>}` |

範囲外: embeddings、tool calling / function calling、画像入力、`n > 1`、`logprobs`、音声。来たら 400 で「未対応」と返す（`n > 1`、`logprobs: true`、`tools` があるとき）。

## 2. モデル

* `--model` のモデルを起動時に読み込む（配置は `/load` と同じ: `--gpus` を省くと SPEC_26 の順番、ctx 既定 8192）。
* リクエストの `model` が別の圧縮済みモデルの名前なら、読み込み直してから答える（1 度に読み込めるのは 1 つ）。知らない名前なら 404（`model_not_found`）。`--model` を省いたときは、最初のリクエストの `model` を読み込む。

## 3. リクエストの対応

| OpenAI | lzllm |
| :-- | :-- |
| `messages`（`content` は文字列、または `[{"type": "text", "text": ...}]`） | `chat.render(messages, add_generation_prompt=true)` → `encode` |
| `max_tokens` / `max_completion_tokens` | `max_new_tokens`（省略時は ctx の残り） |
| `temperature`、`top_p`、`seed` | そのまま（`temperature` 既定 1.0 は OpenAI に合わせる） |
| `top_k`（拡張） | そのまま |
| `stop`（文字列か配列、最大 4） | 出力の文字列で見つけたらそこで切り、生成を cancel。`finish_reason: "stop"` |
| `chat_template_kwargs`（拡張、vLLM と同じ名前） | テンプレートの変数（例: `{"enable_thinking": false}`） |
| `stream`、`stream_options.include_usage` | SSE（`data: {...}\n\n`、最後に `data: [DONE]`） |

* `finish_reason`: エンジンの `reason` が `eos` / `stop` → `"stop"`、`length` / `ctx` → `"length"`。
* `usage`: `prompt_tokens` はプロンプトのトークン数（KV キャッシュで再利用した分も含む）、`completion_tokens` は生成したトークン数。
* ストリームの途中でクライアントが切断したら生成を cancel する。

## 4. エラーと認証

* エラーは OpenAI の形 `{"error": {"message", "type", "code"}}`。JSON が壊れている・必須項目がない → 400、モデルがない → 404、エンジンのエラー → 500。
* `--api-key`（または環境変数 `LZLLM_API_KEY`）を指定したときは `Authorization: Bearer <key>` を求め、違えば 401。
* 既定は `127.0.0.1` だけで待ち受ける（外に出すときは `--host 0.0.0.0` と `--api-key`）。

## 5. 不変条件

* 同じプロンプト・同じ `seed`・`temperature: 0` なら、`lzllm run` と同じトークン列を返す（同じテンプレート・同じ生成 op）。
* エンジンの op は変えない（Rust 側だけの追加）。

## 6. 検証

| 検証 | 基準 |
| :-- | :-- |
| `tests/test_openai_api.py`（小さいモデル、`lzllm api` を起動して HTTP で叩く） | `/v1/models`、chat（非ストリーム / ストリーム、usage）、completions、`stop` で切れる、`max_tokens` で `length`、未対応の項目は 400、知らないモデルは 404、`--api-key` で 401、`temperature: 0` の結果が `lzllm run` と同じ |
| `openai` SDK があれば、SDK からも同じ（任意） | 動く |
| `cd rust && cargo test && cargo build --release` | 通る |

## 7. 結果（2026-12-05）

| 検証 | 結果 |
| :-- | :-- |
| `tests/test_openai_api.py`（Qwen3-0.6B speed、ctx 2048） | all passed（起動 6 秒）。chat `temperature: 0` の答え「2 + 3 = 5」は `lzllm run` と同じ。ストリームの文字列・usage・`[DONE]`、`max_tokens` で `length`、completions の `stop: [" 8"]` で「 5, 6, 7,」で止まり、ストリームでも止める文字列は送らない。未対応の項目・知らないモデル・API キーなしは 400 / 404 / 401 |
| `openai` SDK（`uv run --with openai`） | 非ストリーム・ストリーム・`models.list` が動く |
| 同時に 3 リクエスト | 3 つとも答えが返る（2.3 秒、エンジンが順に処理） |
| ストリームの途中で切断 | 生成を cancel し、次のリクエストは 0.3 秒で返る |

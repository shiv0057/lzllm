# 仕様 #51: Ollama 互換の HTTP API

対象: `rust/src/api.rs`（`lzllm api` と TUI の API、SPEC_28 / SPEC_29 と同じサーバー）

## 1. 目的と範囲

AnythingLLM・Open WebUI・Continue など、Ollama の API にしか対応していない（または Ollama を既定にしている）クライアントから lzllm のモデルを使えるようにする。

lzllm は今まで OpenAI 互換の `/v1/...` だけを持っていた。AnythingLLM の「Ollama」接続は `GET /api/tags` でモデル一覧を取り、空または 404 なら「接続できない」と扱う。そのため Ollama として登録できなかった。

OpenAI 互換の API と同じポートで、次の Ollama のエンドポイントを受ける。ポートは今までどおりで、Ollama の既定 11434 にしたいときは `--port 11434` / `--api-port 11434` を使う。

| メソッド | パス | 内容 |
| :-- | :-- | :-- |
| GET / HEAD | `/` | `Ollama is running`（クライアントの生存確認） |
| GET | `/api/version` | `{"version": "0.9.0"}` |
| GET | `/api/tags` | 圧縮済みモデルの一覧（`/v1/models` と同じ順番） |
| GET | `/api/ps` | 読み込み中のモデル |
| POST | `/api/show` | モデルの情報: `details`、`model_info`（`general.architecture`、`<arch>.context_length`）、`capabilities`、`template` |
| POST | `/api/chat` | チャット（`stream` の既定は **true**、NDJSON） |
| POST | `/api/generate` | プロンプトの続き（既定はテンプレートを通す。`raw: true` なら通さない） |

範囲外: `/api/embed`・`/api/embeddings`・`/api/pull`・`/api/create` など、モデルを管理するもの。画像（`images`）と `suffix` は 400 を返す。

## 2. リクエストの対応

生成は OpenAI の経路（`completion`）をそのまま使う。Ollama のリクエストは OpenAI の形に直してから渡す。

| Ollama | lzllm（OpenAI の形） |
| :-- | :-- |
| `model`（`name` も可）。末尾の `:latest` は取る | `model` |
| `messages`（`role`、`content`、`tool_calls`（`arguments` はオブジェクト）、`tool_name`） | `messages`（`tool_name` → `name`） |
| `stream`（省略時 true） | `stream` |
| `options.temperature` / `top_p` / `top_k`（省略時 0.8 / 0.9 / 40 = Ollama の既定値） | `temperature` / `top_p` / `top_k` |
| `options.seed`、`options.stop` | `seed`、`stop` |
| `options.num_predict`（> 0） | `max_tokens`（-1 / -2 / 省略は ctx の残り） |
| `format: "json"` / JSON Schema のオブジェクト | `response_format` の `json_object` / `json_schema`（SPEC_50） |
| `tools` | `tools`（SPEC_49） |
| `think: true / false`（`"high"` などの文字列は true と `reasoning_effort`） | `chat_template_kwargs.enable_thinking`（と `reasoning_effort`） |
| generate の `system` + `prompt` | `messages: [system, user]`（`raw: true` なら `prompt` をそのまま） |

* `options.num_ctx` と `keep_alive` は無視する。ctx は読み込むときに決まる（`--ctx`、TUI の `/load`）。`/api/show` は実際に使える ctx を返すので、クライアントはそれに合わせる。
* `messages` が空の chat と `prompt` が空の generate は、Ollama と同じく「モデルを読み込むだけ」。モデルを用意して `done_reason: "load"` を返す。
* 思考の出力は分けない。`<think>…</think>` はそのまま `content` に入る（OpenAI の経路と同じ）。そのため `capabilities` に `thinking` は入れない。AnythingLLM は `<think>` の入った `content` を思考として表示する。

## 3. 応答

* ストリーム: `Content-Type: application/x-ndjson`。1 行に 1 つの JSON。
  * chat: `{"model", "created_at", "message": {"role": "assistant", "content": <差分>}, "done": false}`
  * generate: `{"model", "created_at", "response": <差分>, "done": false}`
  * 最後の行: `done: true`、`done_reason`（`stop` / `length`。tool call も `stop`）、`total_duration`、`load_duration`、`prompt_eval_count`、`prompt_eval_duration`、`eval_count`、`eval_duration`（ナノ秒）
  * tool call は `message.tool_calls: [{"function": {"name", "arguments": {...}}}]` の行で送る。
* 非ストリーム: 最後の行と同じ形のオブジェクトを 1 つ返し、全文を入れる。
* `created_at` は RFC 3339（UTC、ナノ秒）。
* `/api/tags` の各モデル: `name` / `model`（lzllm の名前）、`modified_at`（manifest の更新時刻）、`size`（重みのバイト数）、`digest`（空）、`details`（`format`: `safetensors` か `gguf`、`family`: config の `model_type`、`quantization_level`: `BF16`、GGUF なら `GGUF`）。
* エラー: Ollama の形 `{"error": "<message>"}`。ステータスは OpenAI の経路と同じ（400 / 401 / 404 / 409 / 503 / 500）。ストリームの途中のエラーは `{"error": ...}` の 1 行。
* 認証: `--api-key` を付けたときは Ollama の経路にも `Authorization: Bearer` を求める。AnythingLLM の「Ollama Auth Token」がこれに当たる。`/` と `/api/version` は鍵なしでも答える（`/health` と同じ）。
* TUI の中では OpenAI の経路と同じく、`/load` したモデルだけに答える（別の名前は 409、読み込んでいなければ 503）。

## 4. 不変条件

* OpenAI の経路（`/v1/...`）の応答は変えない。
* 同じプロンプト・`temperature: 0`・同じ `seed` なら、`/api/chat` と `/v1/chat/completions` は同じテキストを返す（同じテンプレート・同じ生成 op）。
* エンジンの op は変えない（Rust 側だけ）。

## 5. 検証

| 検証 | 基準 |
| :-- | :-- |
| `tests/test_ollama_api.py`（小さいモデル、`lzllm api` を起動して HTTP で叩く） | `/`、`/api/version`、`/api/tags`（1 つ以上、`name`）、`/api/show`（`context_length`、`capabilities`）、`/api/ps`、chat（非ストリーム / NDJSON ストリーム、最後の行に `done`・`eval_count`）、`temperature: 0` の結果が `/v1/chat/completions` と同じ、generate（テンプレートあり / `raw`）、`num_predict` で `length`、`stop`、`format: "json"` が JSON になる、`:latest` 付きの名前、空の messages で `done_reason: "load"`、`images` は 400、知らないモデルは 404（`{"error"}`）、`--api-key` で 401 |
| `ollama` の Python パッケージがあれば、そこからも同じ（任意） | `list` / `show` / `chat` が動く |
| `cd rust && cargo test && cargo build --release`、`tests/test_openai_api.py` | 通る（OpenAI の経路は変わらない） |

## 6. 結果（2026-12-20）

| 検証 | 結果 |
| :-- | :-- |
| `tests/test_ollama_api.py`（Qwen3-0.6B capacity、ctx 2048） | all passed（20 項目）。`/api/chat` の greedy の答え「2 + 3 = 5」は `/v1/chat/completions`・`/api/generate`・NDJSON ストリームを連結したものと同じ。raw の generate は `stop: [" 8"]` で「 5, 6, 7,」で止まる。`format: "json"` は JSON として読める。`/api/show` の `qwen3.context_length` は 2048 |
| `ollama` パッケージ（`uv run --with ollama`） | `list`・`show`・`ps`・`chat`（ストリーム）・`generate` が動く。`tools=[get_weather]` で `tool_calls: [{function: {name: get_weather, arguments: {city: Tokyo}}}]` が返り、`role: "tool"`（`tool_name`）で結果を返した次の答えも正しい |
| `tests/test_openai_api.py`、`tests/test_rust_tui_api.py`、`cargo test` | 通る（OpenAI の経路は変わらない） |

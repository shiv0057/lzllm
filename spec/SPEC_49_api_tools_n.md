# 仕様 #49: API の `n > 1` と `tools`（SPEC_42 §2.5、段階 C）

2026-12-13 作成。SPEC_48（枠とまとめた decode）の上に作る。出力の形の制約（`response_format`）は SPEC_50。

## 0. 目的と範囲

`lzllm api`（`rust/src/api.rs`、SPEC_28）は `n > 1` と `tools` / `functions` を 400 で拒否している。エージェントの枠組み（tool calling）と、評価・候補の比較（`n > 1`）で使えるようにする。

## 1. `n > 1`

* `n`: 1〜16。それ以外は 400。
* 選択肢 k ごとに、同じ token 列の `generate` を daemon に送る（`seed` があれば `seed + k`。全部が同じ seed だと同じ出力になるため）。同じ要求を繰り返しても同じ出力になるとは限らない（2 回目はプロンプトが KV にあり、まとめ方も変わるので丸めが変わる。SPEC_48 §3.2）。daemon は SPEC_48 §2 の先頭のコピーでプロンプトの KV を共有し、枠が足りれば全部をまとめて decode する。枠が `n` より少なければ、残りは枠が空くのを待ち、待っている間に先頭のキャッシュで prefill をほぼ省く。
* 応答: `choices[k]`（`index` = k）。`usage.completion_tokens` は全選択肢の合計、`prompt_tokens` は 1 回分（OpenAI と同じ）。
* stream: 選択肢ごとの chunk を、届いた順にそのまま流す（chunk の `choices[0].index` = k）。chat では各選択肢の最初に `role` の chunk、最後に `finish_reason` の chunk。
* `stop`、`logprobs`、`max_tokens` は選択肢ごとに同じ扱い。

## 2. `tools`（chat のみ）

### 2.1 要求

* `tools`: `[{"type": "function", "function": {"name", "description"?, "parameters"?}}]`。`functions`（古い形）は `tools` に読み替える。
* `tool_choice`: `"auto"`（既定）、`"none"`（tools を template に渡さず、解析もしない）、`"required"`、`{"type": "function", "function": {"name": ...}}`。
* chat template に `tools` を変数として渡す（transformers の `apply_chat_template(tools=...)` と同じ。minijinja は既に使っている）。
* messages の変換:
  * `role: "tool"`: `content`、`tool_call_id`、`name` をそのまま渡す。
  * `role: "assistant"` の `tool_calls`: 各 `function.arguments`（JSON の文字列）を object に直して渡す（多くの template は `arguments | tojson` と書き、Qwen の template は文字列と object の両方を受ける）。`content` が null なら空の文字列。
* tool call の id は 9 文字の英数字（Mistral の template は 9 文字を要求する）。

### 2.2 出力の解析

モデルの書式を、生成した token 列の **特殊 token を含む文字列**（raw）から読む。通常の detokenize は特殊 token を落とすので、Mistral の `[TOOL_CALLS]` や gpt-oss の `<|channel|>` が見えない。

| 書式 | モデル | 形 |
| :-- | :-- | :-- |
| Hermes | Qwen2.5 / Qwen3 / Qwen3.5 / Qwen4 など | `<tool_call>{"name": .., "arguments": {..}}</tool_call>`（複数可） |
| GLM | GLM-4.5 | `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>..</tool_call>` |
| Mistral | Mistral v0.3 など | `[TOOL_CALLS][{"name": .., "arguments": {..}}, ..]`、新しい形の `[TOOL_CALLS]name[ARGS]{..}` |
| harmony | gpt-oss | `<|channel|>commentary to=functions.NAME .. <|message|>{..}`（`<|call|>` で終わる） |
| JSON | Llama 3.x | 出力の全体が `{"name": .., "parameters": {..}}`（`<|python_tag|>` で始まることがある。`;` で複数） |

* 見つかったら、`message.tool_calls = [{"id", "type": "function", "function": {"name", "arguments": JSON の文字列}}]`、`finish_reason: "tool_calls"`。`content` は最初の tool call より前の文字列（空なら null）。
* 見つからない、または JSON が壊れているときは、今までと同じく全体を `content` で返す（推測で直さない）。

### 2.3 stream

* tool call が始まり得る位置から先は送らずに持つ。raw の末尾が書式の目印（`<tool_call>`、`[TOOL_CALLS]`、`to=functions.`）の途中なら、その token から先を持つ。目印が現れたら、以後の content は送らない。出力の最初が `{`（`<|python_tag|>` の後を含む）なら、JSON の書式かもしれないので最後まで持つ。
* 生成が終わったら raw を解析し、tool call があれば、持っていた content の残り（目印の前の分）を送ってから、tool call ごとに 1 つの `delta.tool_calls` の chunk（`index`、`id`、`type`、`function.name`、`function.arguments` の全体）を送り、`finish_reason: "tool_calls"`。なければ持っていた分を content として送る。
* token ごとの raw と表示の文字列の位置を対応させて持つので、目印の分だけを正確に持てる。

### 2.4 `tool_choice` の強制

* `"required"` と関数の指名は、Hermes の書式（template に `<tool_call>` がある）だけ、生成の前置きで強制する: 生成のプロンプトの後に `<tool_call>\n`（指名なら `<tool_call>\n{"name": "NAME", "arguments": `）を足して生成し、解析のときに前置きを先頭に戻す。
* ほかの書式では強制できない（文法の制約は SPEC_50）。`"required"` で tool call が出なければ、そのまま content で返す。

## 3. 不変条件

* `tools` も `n` もない要求の応答は今と同じ。
* daemon の protocol は変えない（`n` は API 側で要求を分けるだけ、tools は template と解析だけ）。

## 4. 検証

* `tests/test_openai_api.py`:
  * `n = 3`（stream あり / なし）: 3 つの選択肢、`index` 0〜2、`usage` は合計、選択肢が互いに違う。
  * 同時に 3 つの要求: すべて 200、1 つずつ流した場合と先頭が同じ（温度 0）。
  * `tools`（Qwen2.5-0.5B、Hermes）: 天気の関数を渡して「東京の天気は？」→ `tool_calls` に `get_weather`、`arguments` が JSON で `finish_reason: "tool_calls"`。その結果を `role: "tool"` で返した次の要求が通り、文章で答える。
  * `tool_choice` の指名: 必ずその関数の tool call になる。`"none"`: tool call にならない。
  * stream の `tools`: content に `<tool_call>` が出ず、`delta.tool_calls` の chunk と `finish_reason: "tool_calls"`。
* 解析の単体試験（`cargo test`）: 5 つの書式の正例、壊れた JSON、複数の tool call、目印の途中での持ち方。

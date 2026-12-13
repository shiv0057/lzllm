# 仕様 #50: 出力の形の制約（`response_format`、SPEC_42 §2.5、段階 C）

2026-12-13 作成。

## 0. 目的と範囲

API の `response_format: {"type": "json_object"}` と `{"type": "json_schema", "json_schema": {"schema": ...}}` で、出力を **必ず文法どおりの JSON** にする。各 token をサンプリングする前に、文法で続けられない token の logits を −∞ にする（mask）。mask は分布を変える機能なので、要求で明示されたときだけ使う（SPEC_42 §0 の「分布を変えない」の例外。要求した人が分布の変更を求めている）。

## 1. 分担

* **Rust（`rust/src/grammar.rs`）**: JSON schema から文法（schema の node の木と、key / enum の trie）を作り、出力した byte で状態を進め、各 step で「次に置ける token」の bitmask を作る。
* **daemon（`serve.py` / `engine.Seq`）**: mask を受け取り、その step のサンプリングの前に logits に掛ける。文法を知らない。
* protocol:
  * `generate {.., mask: true}`: その要求の各 step は mask を待ってからサンプリングする。先読みは使わない。
  * `mask {target, step, allow, eos}`（すぐ答える op）: 要求 `target` の step 番目（0 から）の token に許す集合。`allow` は token id の bitmask を 16 進の文字列にしたもの（bit t = byte t/8 の bit t%8）。`eos` は EOS を許すか（JSON が完成した）。
  * Rust は `generate` を送った直後に step 0 の mask を、token の event を受けるたびに次の step の mask を送る。daemon は、mask がまだ届いていない系列のサンプリングを後回しにし、ほかの系列は進める（その系列の次の forward は、前の token が決まった時点で走っているので、mask を作る時間は forward と重なる）。

## 2. 文法

* `json_object`: 任意の JSON の object。
* `json_schema`: 次を扱う。
  * `type`: `object`、`array`、`string`、`number`、`integer`、`boolean`、`null`、それらの配列（どれか）。
  * `object`: `properties` の **schema に書いた順**（OpenAI の strict と同じ）。`required` は省けない、ほかは省ける。`properties` があれば、ほかの key は許さない。`properties` がなければ、任意の key（値は `additionalProperties` の schema、なければ任意）。
  * `array`: `items`（なければ任意の値）。
  * `enum`、`const`: JSON の値のどれか（文字列・数・object も、`serde_json` の詰めた書き方で）。
  * `anyOf` / `oneOf`: 最初の文字で選ぶ（object / array / 文字列 / 数 / true・false / null）。同じ最初の文字の候補が 2 つ以上あれば、その種類の任意の値にゆるめる。
  * `$ref`（`#/$defs/..`、`#/definitions/..`）: 再帰も可。深さ 32 から先は任意の値。
  * 扱わないもの（無視して、型だけを守る）: `pattern`、`format`、`minLength` / `maxLength`、`minimum` / `maximum`、`minItems` / `maxItems`、`uniqueItems`、`patternProperties`、`allOf`。
* 空白: 構造の間に、続けて 32 文字まで（改行・字下げを許す。無限の空白で止まらないための上限）。完成した後は空白も許さず EOS だけ。
* 数は 24 文字まで、入れ子は 20 段まで。
* 特殊 token（`<|im_end|>` など、tokenizer で special のもの）は mask に入れない（JSON の文字列の中にも出さない）。EOS は `eos` で別に許す。

## 3. mask の作り方

* 語彙の trie（token の byte 列、Chat ごとに 1 回作る）を深さ優先でたどり、状態を byte ずつ進め、進めない枝を切る。状態は固定の大きさの値（コピーが安い）。
* 同じ状態の mask を覚えておく（文字列の中や、同じ形の object の繰り返しで同じ状態に戻る）。

## 4. 不変条件

* `response_format` のない要求は今と同じ（mask の経路を通らない）。
* 出力は必ず文法どおり（max_tokens で切れた場合を除く: そのときは `finish_reason: "length"`）。
* `logprobs` は mask の前の値（SPEC_47 と同じく、加工前の分布）。

## 5. 検証

* `cargo test`: 文法の単体試験（object の key の順と省略、required、enum、入れ子、数、escape、anyOf、`$ref` の再帰、空白の上限、完成の判定）。小さい語彙での mask の正しさ（mask で許した token だけで、正しい JSON を最後まで作れる）。
* `tests/test_openai_api.py`: `json_object` で JSON として読める出力。`json_schema`（name: string, age: integer, tags: array of enum）で、schema どおり（key の順、型、enum）。stream でも同じ。`n = 2` でも両方が正しい。
* 速度: mask を作る時間（ms / token）を測り、README に書く。

## 6. 結果

* 実装: `rust/src/grammar.rs`（`Grammar` / 状態 `St` / 語彙の trie `Vocab` / `Constrainer`）、`chat.rs` の `vocab()`（byte-level BPE は GPT-2 の字母を戻す、SentencePiece は `▁` を空白に）、`api.rs` の `response_format` と `collect` の mask 送信、`serve.py` の `op_mask`、`engine.Seq` の `pending` / `try_sample`。
* mask で許す token が 1 つもないとき（語彙で続けられない状態）は EOS を許し、生成を終える（失敗にしない）。
* `cargo test`（grammar の 6 件）と `tests/test_openai_api.py`（json_object、json_schema、stream、`n = 2` と温度 1.0、未知の type は 400）はすべて通過。
* 速度（400 token、温度 0、`LZLLM_SPEC=0` でそろえる、R9700）: Qwen3-8B 49.4 → 49.0 Tok/s、Qwen3-0.6B 112.3 → 104.6 Tok/s。mask は forward と重なるので、forward が短い小さいモデルほど差が見える。先読みありの普通の生成と比べると、先読みを使わない分だけ遅い（Qwen3-8B 58.6 Tok/s、JSON は繰り返しが多く先読みが効く）。

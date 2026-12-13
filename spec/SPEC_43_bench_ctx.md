# 仕様 #43: 文脈の位置ごとの decode の bench（`lzllm bench --at`）

対象: `rust/src/main.rs`（`bench` の引数）、`lzllm/serve.py`（`bench` の op）、`lzllm/engine.py`（`bench`、`Engine.seek`）、`lzllm/qwen35.py` / `lzllm/qwen4.py`（線形 attention の状態の長さ）、`tests/test_serve.py`。計画: SPEC_42 §2.6（段階 A の最初）。

## 1. 目的と範囲

今の `lzllm bench` は、512 token のプロンプトの直後の 256 token の decode しか測らない。長い文脈で decode がどれだけ落ちるか（SPEC_42 §1.2: Qwen3-8B `ZN4-RS` で位置 512 の 62.4 Tok/s が 32k で 17.9 Tok/s）が数字に出ない。これを測れるようにし、SPEC_44（decode attention）の前後の比較に使う。

範囲外: 非圧縮 BF16 の比較対象の Triton GEMV（SPEC_42 §2.6 の後半。SPEC_45 の M = 1〜16 の GEMV と同じ kernel で行う）。

## 2. 使い方

```text
lzllm bench <model> [--gpus 0] [--ctx 32768] [--at 4096,16384,32768]
```

* `--at P[,P...]`: 位置 P で終わる 256 token の decode（位置 P − 256 から P − 1 まで）の Tok/s を、今までの行の後に 1 行ずつ出す。
* 条件: 256 ≤ P ≤ `--ctx`。満たさない値はエラー（読み込みの前に Rust 側で確かめる）。
* `--at` がなければ、出力は今と同じ。

出力の例:

```text
  prefill 512 tok: 4012 tok/s | decode: 61.7 tok/s (16.2 ms/token)
  decode @ 4096: 48.1 tok/s (20.8 ms/token)
  decode @ 32768: 17.9 tok/s (56.0 ms/token)
```

## 3. 測り方

* KV キャッシュの中身は decode の時間に関係しない（読むバイトは位置だけで決まる）。prefill せずに、位置だけを P − 256 に進めて `step` を回す。プロンプトより先の KV は、前の計測の残りか 0 のまま。
* MoE では選ばれる expert が中身で変わるが、1 token に読むバイトはほぼ同じ。
* Qwen3.5 / Qwen4 の線形 attention の状態は大きさが一定で、`forward` は「状態が吸収した token の数（`state_len`）」からしか続けられない。`Engine.seek(pos)` で `state_len` だけを pos に合わせる（bench 専用。状態の中身は意味を持たない）。普通の Engine では何もしない。
* 各位置で、測る前に 8 token を同じ位置から回して温める（L ごとに attention の kernel の選び方が変わるため）。
* 最後に `reset()` する（今の bench と同じ。キャッシュは空になる）。

## 4. 不変条件

* `--at` を付けない bench の結果（op の返り値の既存のキー）は変わらない。
* KV キャッシュは境界を確かめないので、P ≤ ctx を必ず守る（Python 側でも確かめて ValueError にする）。

## 5. serve の op

`bench {token_ids, steps?, at?}` → 既存のキーに加えて `at: [{pos, decode_tps, decode_ms}]`（`at` がなければ空のリスト）。

## 6. 検証

* `tests/test_serve.py`: `at` を付けた bench が、位置ごとに正の Tok/s を返す。ctx を超える位置はエラー。
* 実モデル: Qwen3-8B `ZN4-RS`（RX 7900 XTX、`--ctx 32768 --at 4096,16384,32768`）で SPEC_42 §1.2 と同じ水準の数字が出る。Qwen3.5 / Qwen4 の系統でも動く（`seek`）。

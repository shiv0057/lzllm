# 仕様 #29: TUI の起動と一緒に OpenAI 互換 API を起動し、TUI に API の状態を表示する

対象: `rust/src/api.rs`（`start`、`set_model`、`health`）、`rust/src/tui.rs`、`rust/src/main.rs`

## 1. 目的と範囲

`lzllm`（TUI）を起動すると、同じエンジンを使う OpenAI 互換 API（SPEC_28）も裏で起動する。TUI で読み込んだモデルを、そのまま API からも使える。TUI には API の状態（待ち受けの URL、モデル、リクエスト数、処理中の数、最後のリクエスト、エラー）を常に 1 行出し、`/api` で詳しく見られる。

```bash
lzllm [--api-port 8000] [--api-host 127.0.0.1] [--api-key KEY] [--no-api]
```

* 既定で有効、`127.0.0.1:8000`。`--no-api` か `LZLLM_TUI_API=0` で起動しない。`--api-key` の既定は `LZLLM_API_KEY`。
* ポートが使われていて起動できなくても TUI は動く（API の行に「起動できない: 理由」を出す）。

## 2. モデルの扱い（TUI に組み込んだとき）

* モデルを決めるのは TUI（`/load` / `/unload`）。API はそれに従い、自分では読み込まない。
  * TUI が読み込んだモデルと同じ名前（または `model` を省略） → 答える。
  * 別の名前 → 409（`model_not_loaded`、「TUI は X を読み込んでいる」）。何も読み込んでいない → 503（`no_model_loaded`）。
* `/load` / `/unload` が終わったら、API の側のモデル（テンプレートとトークナイザー）を差し替える。API が生成中なら、その生成が終わるのを待ってから差し替える（UI のスレッドは待たない）。
* GPU の処理はエンジンが 1 つずつ順に行うので、TUI の会話と API のリクエストは順番待ちになる（同時に投げても壊れない）。
* TUI に組み込んだ API は端末に何も書かない（画面が崩れないように）。エラーは状態に残し、API の行と `/api` に出す。

## 3. 表示

ステータスに `api` の行を 1 つ足す:

```text
api     http://127.0.0.1:8000/v1 · ● ready · 12 req · 1 active · last 200 POST /v1/chat/completions 3s ago · 2 errors
```

* `● ready`（緑）: モデルが読み込まれていて答えられる。`● no model`（黄）: 起動しているがモデルがない。`off`（赤）: 起動できなかった（理由つき）。`off`（灰）: `--no-api`。
* `/health` の問い合わせは数えない（監視で数が増え続けないように）。

`/api`: URL、API キーの有無、モデル、リクエスト数・処理中・エラー数・生成したトークン数、最後のリクエストと最後のエラー、それに実際に `GET /health` を TCP で送って返事が来るか（到達できるか）を表示する。

## 4. 検証

| 検証 | 基準 |
| :-- | :-- |
| `tests/test_rust_tui_api.py`（TUI を疑似端末で起動、空いているポート） | 起動直後に API の行が出る。モデルなしで chat → 503。`/load` 後に chat → 200 で、API の行のリクエスト数が増える。別のモデル名 → 409。`/api` で到達できると出る。`--no-api` では待ち受けない |
| 同じポートを先に使っておく | TUI は動き、API の行に起動できない理由が出る |
| `tests/test_openai_api.py`（`lzllm api` 単体） | 今までどおり通る |
| `cd rust && cargo test && cargo build --release` | 通る |

## 5. 結果（2026-12-05）

| 検証 | 結果 |
| :-- | :-- |
| `tests/test_rust_tui_api.py`（Qwen3-0.6B speed） | all passed。起動直後に API の行と `● no model`、モデルなしで 503、`/load` 後に chat 200（「2 + 3 = 5」）、`model` 省略で TUI のモデル、別のモデルで 409、`/api` で到達確認と「4 (0 active, 2 errors」、TUI の会話も並んで動く、`/unload` 後は 503、TUI の終了で API も止まる、ポートが使用中でも TUI は動いて理由を表示、`--no-api` では待ち受けない |
| `tests/test_openai_api.py`、`tests/test_rust_tui.py`、`cargo test` | 通る |

メモ: ステータス行は変わった文字だけ書き直されるので、テストでは件数を `/api` の出力で確かめる。

# 仕様 #27: コマンドの入口を Rust に一本化する（Python の CLI / TUI を廃止）

対象: `lzllm/serve.py`（op の追加）、`rust/src/main.rs`（CLI）、`rust/src/tui.rs`（TUI）、削除: `lzllm/tui.py`、`lzllm/cli.py` の大半、`lzllm-py`。README・web・AGENTS.md・install.sh

## 1. 目的と範囲

今はユーザーが打つ入口が 2 つある（Python の `lzllm` CLI / Textual の TUI と、Rust の `lzllm` CLI / TUI）。機能を足すたびに両方を直していて、見た目や動きがずれる。入口を Rust に一本化する。

* GPU の仕事は今までどおり Python のエンジン（`lzllm/serve.py`、Rust が `python -m lzllm.serve` で子プロセスとして起動）が行う。廃止するのはユーザー向けの入口だけ。
* Rust にない機能を先に serve の op と Rust の CLI / TUI に移し、同じ結果になることを確かめてから Python の入口を消す。

## 2. 移す機能

| 機能 | serve の op | Rust CLI | Rust TUI |
| :-- | :-- | :-- | :-- |
| pull | `pull`（既存） | `lzllm pull <org/name>`（新） | `/pull`（既存） |
| import | `import`（既存） | `lzllm import <dir> [--repo]`（新） | `/import`（既存） |
| import-gguf | `import_gguf {file, hf, name?}`（新） | `lzllm import-gguf <file> --hf <repo|dir> [--name]`（新） | `/import-gguf`（新） |
| estimate | `estimate`（既存） | `lzllm estimate <source>`（新） | `/estimate`（既存） |
| compress | `compress`（既存） | `lzllm compress <source> [--policy] [--budget-gb] [--name]`（新） | `/compress`（既存） |
| export | `export {model, out?, check?}`（新） | `lzllm export <model> [--out] [--check]`（新） | `/export`（新） |
| rm | `rm_plan {names, force?}` と `rm {names, force?}`（新） | `lzllm rm <name>... [-y] [--force]`（新） | `/rm`（新、まとめて 1 回確認） |
| selftest | `selftest {gpus?}`（新） | `lzllm selftest [--gpus]`（新） | — |
| tune | `tune {gpus?, keys?, kernels?}`（`gpus` を追加） | `lzllm tune [--kernels] [--gpus] [--keys]`（新） | `/tune`（既存） |

* **export:** Python CLI と同じ規則（`--check` なしで出力先に safetensors があれば止める、既定の出力先は `~/.lzllm/hf/<source>`）。進み具合はファイルごと。結果はファイルごとの sha256 と一致・不一致。不一致なら終了コード 1。
* **rm:** `rm_plan` は何を消すか / 消さない理由を返すだけで、何も消さない（`remove.plan_removal`）。`rm` は計画を作り直して、許された項目だけ消す。エンジンに読み込んでいるモデルは消さない（`keep`）。CLI は項目ごとに確認（`-y` で確認なし、端末でなければ `-y` が必要）。TUI は計画を全部表示して 1 回だけ `y/N` を聞く。
* **selftest / tune:** 出力の行を progress で流し、最後に全部の行と失敗の数を返す。selftest は失敗があれば終了コード 1。
* GPU を使う op（export、selftest）は GPU の列に入れる（1 つずつ順に動く）。

## 3. 廃止するもの

* `lzllm/tui.py`（Textual の TUI）と、そのテスト（`tests/test_tui_logo.py` は Rust のロゴの単体テストに置き換える）。
* `lzllm/cli.py` のユーザー向けコマンド。`pyproject.toml` の `[project.scripts] lzllm` は消す（`python -m lzllm.serve` で起動するので要らない）。
* 依存の `textual`。
* install.sh の `lzllm-py` と「Rust 版が取れなければ Python の TUI」。Rust 版が取れなければ、`cargo` があればソースからビルドし、なければ止める。

`lzllm/listing.py` などエンジンやテストが使うものは残す。テストは Python のモジュールを直接呼ぶので影響しない。

## 4. 不変条件

* export `--check` の結果（ファイルごとの sha256 と一致）は Python の CLI と同じ。
* rm は確認なしに消さない。消してよいかの判断（`remove.plan_removal`）は Python のまま 1 か所。
* 既存の op の形は変えない（足すだけ）。

## 5. 検証

| 検証 | 基準 |
| :-- | :-- |
| `lzllm export <model> --check`（Rust）と、廃止前の Python の CLI | 同じファイル・同じ sha256・同じ判定 |
| `lzllm rm`（Rust、一時的な `LZLLM_HOME` に作った仮のモデル） | 確認なしでは消えない、`-y` で消える、復元できないソースは `--force` なしでは消えない |
| `lzllm selftest`（Rust） | Python の CLI と同じ結果（all passed） |
| `lzllm tune` / `estimate` / `compress`（Rust、小さいモデル） | 動く |
| `cd rust && cargo test && cargo build --release` | 通る |
| install.sh（一時的な場所へ） | `lzllm` が Rust 版になる。`lzllm-py` は作らない |

## 6. 結果（2026-12-05、手順 2・3）

| 検証 | 結果 |
| :-- | :-- |
| `lzllm export --check`（Rust と Python の CLI）: Qwen3-0.6B-capacity、gemma-3-1b-it-speed | どちらも同じファイル・同じ sha256（`f47f7117…`、`3d4ef8d7…`）・同じ判定。復元できないモデル（Qwen3-0.6B-speed）は両方とも同じエラー |
| `lzllm rm`（Rust、一時的な `LZLLM_HOME`） | 端末でなく `-y` なし: 消さない。復元できないソース: `--force` なしでは消さない。`-y`: 消える。`--force`: 消える。ない名前: 終了コード 1 |
| `/rm`・`/export --check`（Rust の TUI を疑似端末から操作） | 計画を表示して 1 回だけ確認、`n` で何も消さない、`y` で消える。export は sha256 と一致を表示 |
| `lzllm selftest`（Rust と Python） | 2 枚とも all passed |
| `lzllm compress --policy balanced`（Rust、Qwen3-0.6B） | budget 1.1 GiB（自動）で圧縮、`rm -y` で削除 |
| `lzllm tune`（Rust） | 計測と保存。PCIe の測り方のばらつきを直した（SPEC_26 の 6） |

気づいたこと: エンジンのソケットは `$LZLLM_HOME` の下に作るので、`LZLLM_HOME` が長いパス（108 バイトを超える）だとエンジンが起動しない（`AF_UNIX path too long`）。今回の変更の前からある制約。

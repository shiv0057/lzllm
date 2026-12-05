# 仕様 #24: curl 1 行でのインストール（install.sh）と Rust バイナリの配布 CI

対象: `install.sh`（リポジトリ直下）、`.github/workflows/release-rust.yml`、README（日本語・英語）

## 1. 目的と範囲

次の 1 行で、GPU に合った Python 環境と Rust のフロントエンドを入れる。

```bash
bash -c "$(curl -fsSL https://raw.githubusercontent.com/shiv0057/lzllm/main/install.sh)"
```

* 配るのは main ブランチの最新（タグ付きのリリースはまだ作らない）。
* Rust のフロントエンドは CI がビルドして GitHub Releases に置き、install.sh はそれをダウンロードする（ユーザーに cargo は要らない）。
* 対象は Linux x86_64 だけ（AMD ROCm 7.2 / NVIDIA CUDA）。

## 2. 置き場所

| もの | 場所 |
| :-- | :-- |
| ソースと Python 環境 | `~/.local/share/lzllm`（`git clone`、その中に `.venv`） |
| Rust のバイナリ | `~/.local/share/lzllm/bin/lzllm` |
| コマンド | `~/.local/bin/lzllm` → Rust のバイナリ（シンボリックリンク）、`~/.local/bin/lzllm-py` → `.venv/bin/lzllm` |
| モデル | `~/.lzllm`（今までどおり。install.sh は触らない） |

Rust のバイナリは `find_python` でそのまま Python のエンジンを見つける。探す順番は `LZLLM_PYTHON` → 実行ファイルの上のディレクトリ → カレントディレクトリ（`.venv/bin/python` と `lzllm/` がある所）。実行ファイルの側を先にするのは、古い `.venv` があるソースのディレクトリで起動しても、インストールした環境を使うため（NVIDIA の PC で `No module named msgpack` になった）。シンボリックリンクは `/proc/self/exe` で実体に解決される。

環境変数で変えられるもの: `LZLLM_PREFIX`（ソースの場所）、`LZLLM_BIN_DIR`（コマンドの場所）、`LZLLM_GPU=rocm|cuda`（GPU の判別を上書き）、`LZLLM_REPO`（clone 元）、`LZLLM_BRANCH`（既定 `main`）、`LZLLM_RUST_URL`（バイナリの取得元）。

## 3. 手順

1. Linux x86_64 でなければ止める。`git`、`curl`、`tar` がなければ止める。
2. GPU を判別する: `/sys/class/drm/*/device/vendor` に `0x1002` があれば `rocm`、`nvidia-smi` があれば `cuda`。どちらでもなければ止めて `LZLLM_GPU` を案内する。NVIDIA でドライバが 580 より古ければ警告する（CUDA 13 の torch が動かない）。AMD でユーザーが `render` / `video` グループにいなければ案内する。
3. `uv` がなければ公式のインストーラ（`https://astral.sh/uv/install.sh`）で入れる。
4. `LZLLM_PREFIX` がなければ `git clone --depth 1`、あれば `git pull --ff-only`（更新）。手元に変更があるときは止める。
5. `uv sync --frozen --extra rocm|cuda`。
6. Rust のバイナリをダウンロードし、`sha256` を確かめて `bin/lzllm` に置く。取れなければ警告し、`~/.local/bin/lzllm` を Python の TUI（`.venv/bin/lzllm`）に向ける。
7. `~/.local/bin` にリンクを作る。PATH に入っていなければ追加の方法を表示する。
8. `install.sh --uninstall`: `LZLLM_PREFIX` とリンクを消す（`~/.lzllm` は消さない）。

途中で失敗したら、何が足りないかを表示して止める（`set -euo pipefail`）。2 回目以降の実行は更新として動く。

## 4. CI（`.github/workflows/release-rust.yml`）

* きっかけ: main への push（`rust/**`、ワークフロー自身）と手動実行。
* `ubuntu-22.04`（glibc 2.35。新しいディストリでも動くように古めの環境でビルド）で `cargo build --release --locked`、`cargo test --locked`。
* `lzllm-x86_64-linux.tar.gz`（中身は `lzllm` 1 つ）と `.sha256` を作る。
* プレリリース `main-latest` のアセットを置き換え、タグをそのコミットへ動かす（`gh release`）。

取得元: `https://github.com/shiv0057/lzllm/releases/download/main-latest/lzllm-x86_64-linux.tar.gz`

## 5. 検証

| 検証 | 基準 |
| :-- | :-- |
| `bash -n install.sh`、`shellcheck install.sh`（あれば） | 文法エラーなし |
| 手元で一時ディレクトリへインストール（`LZLLM_PREFIX`、`LZLLM_BIN_DIR`、`LZLLM_REPO` をローカルに、`LZLLM_RUST_URL` を手元でビルドした tar に） | `lzllm --help`、`lzllm-py selftest` が動く。2 回目の実行が更新として通る。`--uninstall` で消える |
| バイナリが取れないとき | 警告して Python の TUI にリンクする |
| CI | push 後に `main-latest` にアセットが置かれる（push 後に確認） |

## 6. 変更（2026-12-05、SPEC_27）

Python の CLI / TUI を廃止したので、`~/.local/bin/lzllm-py` は作らない（前のインストールで作ったものは更新時に消す）。Rust 版がダウンロードできないときは、`cargo` があれば `$LZLLM_PREFIX/rust` でビルドし、なければ止める（Python の TUI につなぐ代わりの手段はなくなった）。

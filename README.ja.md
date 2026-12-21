<p align="center">
  <img src="assets/logo.svg" alt="lzllm logo" width="64" height="64" />
</p>

<h1 align="center">lzllm</h1>

<p align="center">
  <a href="README.md">English</a> | <strong>日本語</strong>
</p>

<p align="center">
  <strong>BF16 フルモデルの重みを無損失のまま圧縮して VRAM に載せ、その形式のまま高速推論する LLM ランタイム（ZN4-RS / EH v2）</strong>
</p>

<p align="center">
  <img src="assets/zn4_braille_fold.svg" alt="lzllm ZN4-RS Braille Fold 無損失 BF16 圧縮イメージ" width="880" />
</p>

シンプルな対話 TUI / CLI で、量子化による精度劣化を一切起こさずにモデルサイズを削減し、メモリ帯域律速となるトークン生成（Decode）を非圧縮 BF16 より最大 **2.18×**（オフロード時は最大 **2.65×**）高速化します。

---

## 目的

従来の INT4 / INT8 量子化は重みの精度を削ることで VRAM 使用量を減らすため、わずかな品質劣化や外れ値の丸めが避けられません。`lzllm` は次の両立を目的としています。

* **完全無損失（Bit-Exact BF16）**：伸長した重みは元の BF16 チェックポイントとビット単位で完全一致します。`lzllm export --check` で元の safetensors ファイルをバイト単位で再構築し、SHA-256 の一致を検証できます。
* **非圧縮より速い推論**：重みの転送バイト数を減らし、融合 Triton カーネル内でオンザフライ伸長しながら計算することで、非圧縮 BF16 を上回るトークン生成速度を実現します。
* **ゼロコピーロード＆軽快な操作性**：ディスク上の形式と VRAM 上のメモリ配置が同一のためロード時の変換が不要です。AMD（ROCm）と NVIDIA（CUDA）の両方、マルチ GPU 分割、ホストメモリへのオフロードに対応します。

### 対応モデル

| 種別 | 対応アーキテクチャ | 実モデル検証済み |
| :--- | :--- | :--- |
| **Dense** | Qwen3 / Qwen2 / Llama / Mistral / Gemma 3 / OLMo-2 / Granite 3.x / SmolLM3 / Muse-Glimmer 1.5（テキスト、[spec](spec/SPEC_52_muse_glimmer.md)） | Qwen3 (0.6B / 4B / 8B), Qwen2.5 (0.5B / 14B), Gemma-3-1B-it, OLMo-2-1B-Instruct, Muse-Glimmer-1.5-30B |
| **MoE** | Qwen3-MoE / Qwen3.5-MoE (Gated DeltaNet + MoE) / Qwen4-MoE (+ hyper-connections, PLE, indexed attention) / Mixtral / gpt-oss（MXFP4 の experts はそのまま、[spec](spec/SPEC_38_gpt_oss.md)）/ GLM-4-MoE（[spec](spec/SPEC_39_glm4_moe.md)） | gpt-oss-20b、Qwen3-30B-A3B, Qwen3.5-MoE (Ornith-1.5-35B-A3B), Qwen4-35B-A3B ([spec](spec/SPEC_30_qwen4_moe.md)) |
| **GGUF**（付属機能：llama.cpp のファイルをそのまま実行、無損失圧縮の対象外） | Llama 系（Mistral を含む）、Qwen2 / Qwen3 / Qwen3-MoE（[spec](spec/SPEC_34_gguf_qwen3.md)）、Gemma 3、Qwen3.5-MoE（[spec](spec/SPEC_36_gguf_gemma3_qwen35.md)）、Qwen4-MoE（`qwen4exp`）、GLM-4-MoE（`glm4moe`、[spec](spec/SPEC_39_glm4_moe.md)） · `Q2_K` / `Q3_K` / `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` / `Q5_1` / `IQ4_XS` / `IQ4_NL`（`Q2_K`、`Q3_K_M`、`Q4_K_M`、`Q5_K_M`、`Q6_K`、`Q8_0`、`IQ4_XS` のファイル、[spec](spec/SPEC_35_gguf_lowbit.md)） | Llama-3.2-1B-Instruct `Q4_K_M`、Llama-3.3-70B-Instruct `Q4_K_M`、Qwen4-35B-A3B `Q4_K_M`（ggml-org）、Mistral-7B-Instruct-v0.3 / Gemma 3 12B it / Qwen3.5-35B-A3B `Q4_K_M`、GLM-4.5-Air `Q2_K`（bartowski） |

> **GGUF は互換のための付属機能です。** lzllm の目的は BF16 の重みの無損失圧縮（ZN4-RS / EH v2）で、GGUF の対応は動く状態を保ちますが、新しい量子化形式やアーキテクチャは追加しません（[計画](spec/SPEC_32_model_roadmap.md)）。GGUF の重みはすでに（非可逆に）量子化されています。`lzllm import-gguf` はファイルをコピーせずに登録し、ブロックはそのまま（ゼロコピーで）ロードしてカーネルの中で展開します。無損失の保証（`export --check`、BF16 チェックポイントとのビット一致）は対象外です。`LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0` では、同じ `.gguf` を読み込んだ `transformers` と隠れ状態・logits がビット単位で一致します（[spec/SPEC_19_gguf_kquant.md](spec/SPEC_19_gguf_kquant.md)）。Qwen4-MoE の GGUF（分割ファイルは 1 つ目を指定、`--hf Qwen/Qwen4-35B-A3B`）は取り込み時に HF の並びへ戻して書き出し（約 20 GiB、n-gram の表は `.gguf` から読む）、llama.cpp の変換を通した `tests/test_gguf_qwen4.py` で確認（[spec/SPEC_31_gguf_qwen4.md](spec/SPEC_31_gguf_qwen4.md)）。
>
> Granite 3.x・SmolLM3・Mixtral・GLM-4-MoE・Gemma 3 (4B+ マルチモーダル)・Muse-Glimmer 1.5 は小型モデルで HF ビット一致を検証済みです（Muse-Glimmer は実際の重みでも、層を減らしたチェックポイントで確認。`tests/test_muse_glimmer_real.py`）。マルチモーダルのチェックポイント（Gemma 3・Muse-Glimmer）はテキストモデルを動かし、vision の重みは `lzllm export` 用に残すだけです。RoPE スケーリングは `llama3`、`yarn`（[spec](spec/SPEC_33_yarn_rope.md)）、Gemma 3 の `linear` に対応しています。OpenAI / Ollama 互換 API は `lzllm api` と TUI で使えます。

---

## 動作原理

### 1. BF16 の無損失圧縮フォーマット（`ZN4-RS` / `EH v2`）

BF16 重み（16 bit = 符号 1 + 指数 8 + 仮数 7）は、行ごとに指数部が狭い範囲に集中する性質があります。`lzllm` は **`sm`（符号 1 + 仮数 7 = 8 bit）を無変換で保持**し、指数部だけを無損失圧縮します。

* **`ZN4-RS`（速度重視・`--policy speed`、重み圧縮率 約 1.30×）**
  行ごとの基準指数 `rbase` からの差分を 4 bit ニブル（`nib`）で格納し、15 段階のウィンドウ外に出た外れ値指数は CSR 形式のエスケープ配列（`ecol` / `eexp`）で 100% 無欠損保存します。メモリは `16×256` タイル連続配置（`layout: "t16"`）で保持し、エスケープ先読みと融合 GEMV カーネルで高速に読み出します。
* **`EH v2`（容量重視・`--policy capacity`、重み圧縮率 約 1.43×）**
  指数部を長さ制限付き正準ハフマン符号（最大 12 bit）でエントロピー符号化し、1 行を 32 並列のビットストリームへ分割して GPU 上で並列伸長します。1 行 32 本のレーン長は、行の最小値（`int16`）とそこからの差（`uint8`）で持ちます（1 行 64 B → 34 B。`int16` のレーン長を持つ以前のモデルもそのまま読めます）。幅の狭い MoE のエキスパートで効きます（`down_proj`、K = 768：`1.409× → 1.449×`）。
* **バランス配置（`--policy balanced [--budget-gb <GiB>]`）**
  ロードする重みが予算に収まるまで、「1 トークンあたりに読む量に対して縮む量」の大きいテンソルから `EH v2` へ切り替えます。ルーティングされる MoE のエキスパートは `top_k / E` のトークンにしか読まれない（Qwen3.5-MoE では 8 / 256）ので、毎トークン読むアテンションや `lm_head` より先に `EH v2` になります。エキスパートは層ごとにまとめて切り替えるので、層ごとに形式が揃っていることが条件の grouped GEMV がそのまま使えます。エンジンが読まないテンソル（MTP ヘッド、ビジョン部。`lzllm export` 用に保存）は常に `EH v2` で、予算には数えません。埋め込み層は `ZN4-RS` のままです。予算を省くと、この PC の GPU に `ctx 8192`・オフロードなしで載る中で最も速い（`ZN4-RS` が最も多い）組み合わせを自動で選びます（[spec](spec/SPEC_25_auto_budget.md)）。

### 2. なぜ伸長処理が増えてもトークン出力が速くなるのか

LLM のトークン生成（Decode, batch=1）は、1 トークンごとに全層の重みを VRAM から読み出す必要があるため **VRAM メモリ帯域が 100% ボトルネック**になり、GPU の演算コアは大半がデータ到着待ち（アイドル状態）になります。

`lzllm` は、その**余っている空き演算コア上で軽量な `ZN4-RS` のビット伸長をメモリ読み込みと並列実行**します。伸長コストが計算律速にならないため表に出ず、VRAM から読み込むバイト数が減った分（および融合カーネル・タイル配置による帯域効率向上分、理論帯域の約 87%）だけトークン出力が高速化します。

```text
非圧縮 BF16 (16.6 GiB): [██████████████████████ VRAM 読込 (律速) ██████████████████████] ~35 ms/tok
                        [▓ 演算] ← 演算コアの 90% 以上が待機（アイドル）

ZN4-RS      (14.2 GiB): [████████████ 圧縮読込 (-23%) ████████████]                     ~16 ms/tok
                        [▓▓ オンザフライ伸長 + 融合GEMV ▓▓] ← 空きコアで隠蔽（最大 2.18×）
```

---

## インストール手順

`lzllm` は Rust 製の 1 つのコマンド（CLI とインライン TUI）です。GPU の処理を行うエンジン（Python。[`uv`](https://docs.astral.sh/uv/) で管理）は、`lzllm` が自分で起動します。

### 要件

* **AMD GPU**：ROCm 7.2（RX 7900 XTX `gfx1100` / Radeon AI PRO R9700 `gfx1201` で検証済み）
* **NVIDIA GPU**：Ampere 以降（compute capability `sm_80+`、BF16 `tl.dot` 対応が必要。RTX 3070 `sm_86` で検証済み）

### かんたんインストール（Linux x86_64）

```bash
bash -c "$(curl -fsSL https://raw.githubusercontent.com/shiv0057/lzllm/main/install.sh)"
```

GPU を判別し（AMD → ROCm、NVIDIA → CUDA。`LZLLM_GPU=rocm|cuda` で指定も可）、`uv` がなければ入れ、最新の `main` を `~/.local/share/lzllm` に clone して `uv sync` します。Rust のフロントエンドは CI がビルドした [`main-latest`](https://github.com/shiv0057/lzllm/releases/tag/main-latest) リリースからダウンロードします。コマンドは `~/.local/bin` の `lzllm` です（ダウンロードできないときは、`cargo` があればビルドします）。同じ 1 行をもう一度実行すると更新、`bash ~/.local/share/lzllm/install.sh --uninstall` で削除します（`~/.lzllm` のモデルは残ります）。先に中身を見たいときは `curl -fsSLO https://raw.githubusercontent.com/shiv0057/lzllm/main/install.sh` でダウンロードしてから `bash install.sh` を実行してください。

### ソースから入れる

```bash
uv sync --extra rocm                 # AMD（ROCm 7.2）。NVIDIA は uv sync --extra cuda
cd rust && cargo build --release && cd ..
./rust/target/release/lzllm selftest # 合成重みでカーネルのビット一致を確認（モデル不要）
./rust/target/release/lzllm tune     # この PC を測る（~/.lzllm/hardware.json、カーネル設定は tuning.json）
./rust/target/release/lzllm          # インライン TUI を起動
```

バイナリは自分の場所からエンジンの環境（`.venv` と `lzllm/`）を見つけるので、`PATH` のどこにリンクしても動きます。TUI はまっさらな画面（端末の代替画面）で始まり、終了するとシェルの画面を元の状態に戻します。会話ログを上に足していき、下の数行（進捗・入力枠・GPU 負荷とステータス）だけを描き直します。エンジンは専用の子プロセスとして動きます。`.venv/bin/python -m lzllm.serve &` で共有のエンジンを常駐させると、`gpus` / `plan` が約 0.1 秒で返ります。

> R580 未満の NVIDIA ドライバ（CUDA 13 非対応）では、`pyproject.toml` の `pytorch-cuda` の URL を `cu126` に変えて `uv lock && uv sync --extra cuda` を実行してください。

### 主な環境変数

| 環境変数 | 既定値 | 内容 |
| :--- | :--- | :--- |
| `LZLLM_HOME` | `~/.lzllm` | ダウンロード済みモデル（`hf/`）と圧縮済みモデル（`models/`）の保存先 |
| `LZLLM_GPU_MEM_FRACTION` | `0.85` | VRAM 使用上限の割合（画面出力なしのサーバーでは `0.95` 等に引き上げ可能） |
| `LZLLM_FUSED_MAX_M` | `16` | `0` にすると融合 GEMV を無効化（HF ビット一致検証用、`LZLLM_FUSED_OPS=0` と併用） |
| `LZLLM_OFFLOAD_DUAL` | `1` | dense モデルを 2 枚以上の GPU でオフロードするとき、ホストに置いた層を最後の 2 枚で交互に計算し、PCIe 2 本で同時に転送する。`0` にすると最後の GPU だけで計算する。設定しないときは、`lzllm tune` で測った PCIe の速さで決める |
| `LZLLM_TUI_MOUSE` | `1` | `0` にすると代替画面でマウスを捕捉しない（ふつうのドラッグで文字を選択できる。ホイールでは会話ログをスクロールしなくなるが、`PgUp` / `PgDn` は使える） |
| `LZLLM_TUI_ALTSCREEN` | `1` | `0` にすると代替画面を使わず、シェルの出力の下にインラインで描く（会話ログが端末のスクロールバックに残り、終了後もスクロール・検索・コピーができる） |
| `LZLLM_HWPROFILE` | `1` | `0` にすると `lzllm tune` の `~/.lzllm/hardware.json` を使わない（GPU は番号順、予測なし） |
| `LZLLM_EH_COMPACT` | `1` | 圧縮時：`0` にすると `EH v2` のレーン長を `int16` で書く（以前のレイアウト、A/B 用）。どちらのレイアウトも読める |
| `LZLLM_NGRAM_REF` | `0` | Qwen4-MoE の圧縮時に `1` にすると、n-gram の表（約 41 GB）をコピーせず元のチェックポイントを参照する（元のファイルを消せなくなる） |
| `LZLLM_KQ_GROUPED` | `1` | `0` にすると GGUF の k-quant の MoE の experts を decode で 1 つずつ計算する（grouped GEMV を使わない） |
| `LZLLM_GGUF_ZEROCOPY` | `1` | Qwen3-MoE / GLM-4-MoE の GGUF の取り込みで、重みを書き直さず manifest から .gguf を直接参照する（ディスクを追加で使わない）。`0` で従来どおり `weights-*.safetensors` に並べ直す（[spec](spec/SPEC_39_glm4_moe.md)） |
| `LZLLM_DN_INV` | `auto` | Qwen3.5 / Qwen4 の prefill の DeltaNet で、下三角の求解を逆行列（16 × 16 ブロックの前進代入とブロックの合成）で行う。`auto` は gfx12（R9700 など、rocBLAS の trsm が遅い）だけ、`0` で常に trsm、`1` で全 GPU（[spec](spec/SPEC_37_deltanet_inverse.md)） |
| `LZLLM_SPEC` | `1` | `0` にすると n-gram の下書きによる先読みを使わない（`LZLLM_SPEC_K`: 1 回に確かめる下書きの上限、既定 `7`。[spec](spec/SPEC_46_speculative_decoding.md)） |
| `LZLLM_BATCH` | `1` | `0` にすると同時に来たリクエストを 1 回の forward でまとめて decode しない（KV スロットで会話ごとのキャッシュは残す。[spec](spec/SPEC_48_batched_decode.md)） |
| `LZLLM_KQ_MM` | `1` | `0` にすると GGUF の k-quant の融合 GEMM（prefill）を使わない（decode は GEMV、`LZLLM_FUSED_MAX_M` を超える M は伸長 + GEMM） |

---

## 使い方

### 基本ワークフロー（TUI）

引数なしで `lzllm` を起動すると、3×3 ドットの起動画面とライブ GPU 負荷表示付きのインライン TUI が開きます。通常の文章はロード中のモデルへ送信され、`/` で始まる行がコマンドとして実行されます（`Tab / →` で補完、`↑↓` で履歴、マウスホイール / `PgUp` `PgDn` で会話ログをスクロール（`Enter` で末尾に戻る）、`Esc / Ctrl+C` で生成停止、`Ctrl+D` で終了）。代替画面ではマウスを捕捉するので、ホイールは `↑↓` にならずに会話ログをスクロールします。文字の選択は `Shift` + ドラッグです。

```text
> /pull Qwen/Qwen3-8B
  ━━━━━━━━━━━━━━━━━━──────────  64%  9.80 GiB / 15.26 GiB  412 MiB/s
> /estimate Qwen--Qwen3-8B
> /compress Qwen--Qwen3-8B speed                     # speed (ZN4-RS) | capacity (EH v2) | none
> /compress Qwen--Qwen3-30B-A3B balanced            # この PC の GPU に載るように圧縮（MoE エキスパートを層ごとに EH v2 化。--budget 41 で指定も可）
> /export Qwen--Qwen3-8B-speed --check               # SHA-256 で元チェックポイントとのバイト完全一致を検証
  ✓ identical to the source (sha256 verified)
> /load Qwen--Qwen3-8B-speed --gpus 1,0 --ctx 8192
  cuda:1   36 layers + embed, head          14.9 / 20.4 GiB
  ✓ loaded Qwen--Qwen3-8B-speed (12s)
> /set template.enable_thinking false
> 富士山の高さは？
富士山の高さは約3,776メートルです。…
12 prompt tok @ 310 Tok/s · 45 tok @ 55.1 Tok/s
```

### TUI コマンド一覧

| コマンド | 内容 |
| :--- | :--- |
| `/list` / `/gpus` / `/help` | ソース・圧縮済みモデル一覧（方式・サイズ・圧縮率・復元検証状態・ZN4/EH/RAW 数・空き容量）、GPU・利用可能 VRAM、コマンド一覧の表示 |
| `/pull <org/name>` / `/import <dir> [org/name]` | Hugging Face から取得、またはローカルディレクトリを登録（不足トークナイザ補完） |
| `/import-gguf <file> --hf <org/name\|dir> [--name N]` | GGUF ファイルを登録（config とトークナイザーは `--hf` から） |
| `/estimate <src>` | 各方式（`raw` / `speed` / `capacity`）のサイズと `balanced` の予算の範囲を見積もり（任意）。`/tune` の後は、この PC での decode の予測で方式に順位を付ける |
| `/api` | TUI と一緒に起動した OpenAI / Ollama 互換 API（既定 `127.0.0.1:8000`）: URL、`/health` の到達確認、リクエスト数、最後のエラー |
| `/tune [--kernels]` | この PC を測る（[ハードウェアの自動チューニング](#ハードウェアの自動チューニング)） |
| `/compress <src> [speed\|balanced\|capacity\|none] [--budget GiB] [--name N]` | 無損失圧縮を実行（`balanced` で `--budget` を省くと、この PC の GPU に載るように自動で決める） |
| `/export <model> [--check] [--out DIR]` | 元 safetensors をバイト単位で完全復元（`--check` は書込なし SHA-256 検証） |
| `/rm <name>... [-y] [--force]` | 圧縮／ソースモデルを削除（消すものを表示して 1 回だけ確認。復元不能なソースは `--force` なしでは保護） |
| `/plan <model>` / `/load <model> [--gpus 1,0] [--ctx 8192] [--seqs 1] [--no-offload]` / `/unload` | 配置計画の確認・指定順での GPU ロード（2 枚以上のオフロード時はデュアル PCIe 並列転送を自動適用）・アンロード。`--seqs N`: API で同時に受けるリクエストの KV スロット数 |
| `/set [key] [value]` / `/reset` / `/clear` / `/quit` | `temperature` / `max_tokens` / `top_p` / `top_k` / `seed` / `system` / `template.<var>` の設定、履歴消去、終了 |

### CLI サブコマンド一覧

```bash
lzllm                                                      # インライン TUI を起動（既定、`lzllm tui` でも可）
lzllm pull Qwen/Qwen3-8B                                   # HF からモデルを取得
lzllm import /path/to/model --repo Qwen/Qwen3-8B           # ローカルディレクトリを登録
lzllm import-gguf model-Q4_K_M.gguf --hf unsloth/Llama-3.3-70B-Instruct   # GGUF を登録（config とトークナイザーは --hf から）
lzllm list                                                 # ソース・圧縮済みモデル・ディスク空き容量（エンジン不要で約 10 ms）
lzllm gpus                                                 # GPU と利用可能 VRAM
lzllm estimate Qwen--Qwen3-8B                              # 方式ごとのサイズ（tune の後は順位も）
lzllm compress Qwen--Qwen3-8B --policy speed               # speed (ZN4-RS) | capacity (EH v2) | none
lzllm compress Qwen--Qwen3-30B-A3B --policy balanced       # この PC の GPU に載るように圧縮（予算は自動）
lzllm compress Qwen--Qwen3-30B-A3B --policy balanced --budget-gb 41 --name qwen3-30b-41g   # 予算を指定
lzllm export Qwen--Qwen3-8B-speed --check                  # 元チェックポイントとのバイト一致検証（--out で復元）
lzllm rm <name>... [-y] [--force]                          # モデル削除
lzllm plan Qwen--Qwen3-8B-speed --gpus 1,0 --ctx 8192      # GPU 配置・オフロード見積もり
lzllm run Qwen--Qwen3-8B-speed --prompt "..." --seed 42 --template-var enable_thinking=false
lzllm bench Qwen--Qwen3-8B-speed --gpus 0 --ctx 4096       # Prefill / Decode (256 tok) 実測
lzllm bench Qwen--Qwen3-8B-speed --ctx 32768 --at 8192,32768  # + 文脈のその位置での Decode
lzllm selftest [--gpus 0,1]                                # カーネルのビット一致検証
lzllm tune [--kernels] [--gpus 0] [--keys zn4.m1 eh.m1]    # この PC を測る。必要な GPU はカーネル設定も
lzllm check-template [model...] [--dir DIR]                # Rust のチャットテンプレートと transformers の一致検証
lzllm api --model Qwen--Qwen3-8B-speed --port 8000         # OpenAI / Ollama 互換の HTTP API（/v1/...、/api/...）
```

---

### OpenAI / Ollama 互換の API

```bash
lzllm api --model Qwen--Qwen3-8B-speed [--port 8000] [--host 127.0.0.1] [--gpus 1,0] [--ctx 8192] [--seqs auto] [--api-key KEY]
```

OpenAI の API（`GET /v1/models`、`POST /v1/chat/completions`（ストリームあり / なし、`usage`、`stop`、`seed`、`stream_options.include_usage`）、`POST /v1/completions`、`GET /health`）と Ollama の API（下記）に答えるので、`openai` SDK や AnythingLLM、Open WebUI、エディタの拡張から圧縮済みモデルを使えます（[spec](spec/SPEC_28_openai_api.md)）。リクエストの `model` が別の圧縮済みモデルなら、それを読み込み直します（同時に 1 つ）。`chat_template_kwargs` でテンプレートの変数（例: `{"enable_thinking": false}`）を渡せ、`top_k` も拡張として受け付けます。`logprobs`（chat は `logprobs` + `top_logprobs`、completions は `logprobs`、上位 20 まで、ストリームでも）は温度・top-p をかける前の対数確率です（[spec](spec/SPEC_47_logprobs.md)）。画像は未対応（400）。既定では `127.0.0.1` だけで待ち受けます。`--host 0.0.0.0` で外に出すときは `--api-key`（または `LZLLM_API_KEY`）を付けてください。

- **同時リクエスト** — モデルに `--seqs` 個の KV スロットを用意します（`auto`: ホストメモリへ追い出す量を増やさずに収まる 4 まで、`1`〜`16`）。リクエストはそれぞれスロットを取り、走っているものは 1 回の batched forward でまとめて decode するので、合計の速度はリクエスト数とともに伸びます（ベンチマーク §4）。スロットは会話の KV を保つので、交互に話す利用者が履歴を prefill し直すことはなく、別のスロットにあるプロンプトの先頭（共通の system プロンプト、`n > 1`）は計算し直さずにコピーします（[spec](spec/SPEC_48_batched_decode.md)）。batch の行は単独のリクエストと丸めが違うため、greedy や seed 付きの出力は同時に走る他のリクエストによって変わることがあります（分布は変わりません）。dense と MoE のモデルが対象。fused 経路のない Llama 系（OLMo-2・Granite・SmolLM3）は会話ごとの KV を保ちつつ batch せずに交代で進み、Qwen3.5 / Qwen4 はスロット 1 つです（線形 attention の状態が系列ごとのため）。
- **`n` は 16 まで** — 選択肢ごとに 1 つ生成し（選択肢 k は `seed + k`）、プロンプトの KV を共有して batch します（[spec](spec/SPEC_49_api_tools_n.md)）。
- **tools / function calling** — `tools`（または `functions`）をチャットテンプレートに渡し、出力を `tool_calls`（`finish_reason: "tool_calls"`、ストリームでは `delta.tool_calls`）に変換します。対応形式: Hermes / Qwen の `<tool_call>`、GLM、Mistral の `[TOOL_CALLS]`、gpt-oss の harmony、Llama 3.x の JSON。ツールの結果は `role: "tool"` のメッセージで返します。`tool_choice`: `auto`・`none`・`required`・関数名の指定（Hermes 形式では強制）（[spec](spec/SPEC_49_api_tools_n.md)）。
- **Ollama の API** — 同じサーバーが Ollama のクライアント（AnythingLLM、Open WebUI の Ollama 接続、Continue、`ollama` パッケージ）にも答えます: `GET /api/tags`、`POST /api/show`（`context_length` は読み込んだ ctx、`capabilities`）、`GET /api/ps`、`GET /api/version`、`POST /api/chat` と `POST /api/generate`（既定で NDJSON のストリーム。最後の行に `eval_count` と所要時間）、`GET /` → `Ollama is running`。`options`（`temperature`・`top_p`・`top_k`・`seed`・`num_predict`・`stop`）、`format`（`"json"` かスキーマ）、`tools`、`think` は上の OpenAI の項目に対応します。`num_ctx` と `keep_alive` は無視します（ctx は読み込み時に決まります）。AnythingLLM では **Ollama** を選び、ベース URL を `http://127.0.0.1:8000` にします（末尾の `/` は付けない。Ollama の既定のまま使うなら `--port 11434` で起動）。**Generic OpenAI** なら `http://127.0.0.1:8000/v1` です。`--api-key` を付けたときは、その鍵を AnythingLLM の Ollama Auth Token に入れます。Docker の AnythingLLM からは `http://host.docker.internal:8000` になるので、`--host 0.0.0.0`（と `--api-key`）が必要です（[spec](spec/SPEC_51_ollama_api.md)）。
- **構造化出力** — `response_format: {"type": "json_object"}` または `{"type": "json_schema", ...}` で、文法が許さない token をすべてマスクするので、出力は必ず JSON として読めます（オブジェクトのキーはスキーマの順、`required`、型、`enum` / `const`、`anyOf`、`$ref`。`pattern`・長さ・範囲の制約は見ません）。マスクは GPU が次の token を計算している間にフロントエンドで作るので、Qwen3-8B の decode はマスクなし 49.4 Tok/s に対し 49.0 Tok/s です（[spec](spec/SPEC_50_structured_output.md)）。

TUI も起動と同時に同じ API を立ち上げます（`lzllm` で `127.0.0.1:8000`。`--api-port`、`--api-host`、`--api-key`、`--no-api` か `LZLLM_TUI_API=0` で変更・停止）。答えるのは `/load` で読み込んだモデルです（別のモデル名は 409、未読み込みは 503）。ステータスに `api` の行（URL、ready / no model、リクエスト数、最後のリクエスト、エラー）が出て、`/api` で実際に `GET /health` を送って確かめた結果を含む詳細を見られます（[spec](spec/SPEC_29_tui_api.md)）。

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Qwen--Qwen3-8B-speed", "messages": [{"role": "user", "content": "こんにちは"}], "stream": true}'
```

### ハードウェアの自動チューニング

`lzllm tune`（TUI では `/tune`）でこの PC を一度測り、`~/.lzllm/hardware.json` に保存します（[spec](spec/SPEC_26_hardware_autotune.md)）。測るのは、GPU ごとの `ZN4-RS` / `EH v2` / BF16 の GEMV の速さと PCIe の速さ（ピン留めしたホストメモリ → VRAM）、全 GPU へ同時に送るときの PCIe の速さ、ホストのメモリです。今の GPU が測ったときと同じあいだ、次のように使います。

* **GPU の順番:** `--gpus` を省いた `/load`・`/plan`・`run`・`bench` で、速い GPU（`ZN4-RS` の GEMV）を先にします。層は順に詰めるので、速い GPU に多く載ります。
* **オフロードの転送:** ホストに置いた層を PCIe 2 本で同時に送るのは、測って速いときだけにします（`LZLLM_OFFLOAD_DUAL` を書いたときはそれに従う）。
* **圧縮方式の順位:** `/estimate` で `speed` / `balanced`（自動の予算）/ `capacity` を decode の予測で並べます。予測は重みを読む時間だけ（アテンションやカーネル起動は入れない）なので、一番速い方式に対する比で表示します。
* **カーネル設定:** 測った既定値がない GPU（`gfx1201` / `gfx1100` 以外）で `tuning.json` にまだないものは、カーネルの起動設定の探索も行います（`--kernels` で必ず行う）。

R9700 + RX 7900 XTX での測定: GEMV の `ZN4-RS` は 599 / 712 GB/s、PCIe は 14.4 / 14.1 GB/s（2 枚へ同時に 28.1 GB/s）で、7900 XTX（`cuda:1`）が先になります。Qwen2.5-14B `speed`・`ctx 4096` では、decode が自動の順番 `1,0` で **34.2 Tok/s**、`0,1` で 26.9 Tok/s。prefill は 1558 と 1924 Tok/s です（prefill は R9700 のほうが速い。順番は decode を優先して決めています）。自分で選ぶときは `--gpus` を書きます。`LZLLM_HWPROFILE=0` でこのファイルを使いません。

## ベンチマーク結果

すべて `lzllm bench`（256 トークン連続デコード）による実機計測値です。単位は `GiB` と `Tok/s` に統一しています。

### 1. 単一 GPU 比較（非圧縮 BF16 vs `ZN4-RS`）

| モデル（条件） | GPU | 方式 | 非圧縮 (GiB) | 圧縮後 (GiB) | サイズ倍率 | 非圧縮 (Tok/s) | 圧縮後 (Tok/s) | Tok/s 倍率 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-8B** (`ctx 4096`) | AMD RX 7900 XTX | `ZN4-RS` | 16.6 | **14.2** | 1.17× | 28.3 | **61.7** | **2.18×** |
| **Qwen3-8B** (`ctx 4096`) | AMD R9700 | `ZN4-RS` | 16.6 | **14.2** | 1.17× | 29.0 | **49.1** | **1.69×** |
| **Qwen3-4B** (`ctx 1024`, オフロード) | NVIDIA RTX 3070 (8 GiB) | `ZN4-RS` | 7.5 | **5.8** | 1.29× | 8.9 | **23.6** | **2.65×** |
| **Qwen3-4B** (`ctx 4096`, オフロード) | NVIDIA RTX 3070 (8 GiB) | `ZN4-RS` | 7.5 | **5.8** | 1.29× | 7.8 | **16.8** | **2.15×** |
| **Qwen3-0.6B**（超小型参考値） | NVIDIA RTX 3070 (8 GiB) | `ZN4-RS` | 1.4 | **1.1** | 1.24× | 117.5 | 100.0 | 0.85× |

* サイズ倍率は表内の実測 VRAM（非圧縮の Embedding 層・KV キャッシュ含む）に対する比です（重み単体の `ZN4-RS` 圧縮率は Qwen3-8B で `1.30×`）。
* `EH v2`（容量重視）では Qwen3-8B が `13.1 GiB`（RX 7900 XTX `17.1 Tok/s` / R9700 `16.8 Tok/s`）、RTX 3070 の Qwen3-4B が `5.3 GiB`（オフロード 3 層・`15.8 Tok/s`・`1.78×`）となります。
* 非圧縮では R9700 1 枚に収まらない **Qwen2.5-14B**（`ctx 16384`）も `ZN4-RS` では単体稼働し `26.7 Tok/s`（2 枚構成・`ctx 8192` では `34.8 Tok/s`）で動作します。
* Qwen3-8B（`ZN4-RS` と `EH v2` の Tok/s）・OLMo-2・Gemma 3・gpt-oss の行は、Triton の起動キャッシュと decode の融合経路（[spec/SPEC_41_fast_launch.md](spec/SPEC_41_fast_launch.md)）を入れた 2026-12-08 に測り直した値です。RTX 3070 の行はそれ以前の計測です。
* Prefill は「伸長後に GEMM」を行うため非圧縮比で約 `0.6×` となります。0.6B 級の極小モデルはメモリ帯域よりカーネル起動コストが支配的になるため非圧縮の方が速くなります。

### 2. 追加アーキテクチャ・MoE 実モデル実測値

| モデル（条件） | GPU | 方式 | 圧縮後 (GiB) | 重み圧縮率 | Decode (Tok/s) | Prefill (Tok/s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **OLMo-2-1B-Instruct** (16層, Dense) | AMD R9700 | `ZN4-RS` | — | 1.27× | **77.6** | 17,271 |
| **Gemma-3-1B-it** (26層, Dense) | AMD R9700 | `ZN4-RS` | — | 1.25× | **66.1** | 19,456 |
| **Muse-Glimmer-1.5-30B** (52層, Dense・テキスト) | R9700 + 7900 XTX | `ZN4-RS` | 38.9 | 1.31× | **16.3** | 886 |
| **gpt-oss-20b** (24層, MoE · MXFP4 の専門家はそのまま) | AMD R9700 | `ZN4-RS` | 13.3 | — | **71.1** | 1,822 |
| **Qwen3-30B-A3B** (48層, MoE) | R9700 + 7900 XTX | `ZN4-RS` | 42.9 | 1.33× | **17.5** | 344 |
| **Qwen3-30B-A3B** (48層, MoE · `--budget-gb 41`) | R9700 + 7900 XTX | `balanced`（`EH v2` + `ZN4-RS`） | 41.0 | 1.39× | **17.3** | 349 |
| **Qwen3-30B-A3B** (48層, MoE) | R9700 + 7900 XTX | `EH v2` | 40.0 | 1.44× | **17.5** | 335 |
| **Qwen3.5-MoE (35B-A3B)** (全40層 VRAM, grouped) | R9700 + 7900 XTX | `EH v2` | — | — | **15.1** | 74 |
| **Qwen3.5-MoE (35B-A3B)** (4層オフロード, grouped) | R9700 + 7900 XTX | `ZN4-RS` | — | — | **12.9** | 78 |
| **Qwen3.5-MoE (35B-A3B)** (4層オフロード, 2026-12-04) | R9700 + 7900 XTX | `ZN4-RS` | 49.1 | 1.31× | **14.9** | 91 |
| **Qwen3.5-MoE (35B-A3B)** (全層 VRAM, 2026-12-04) | R9700 + 7900 XTX | `balanced`（`EH v2` エキスパート + `ZN4-RS`） | 44.4 | 1.45× | **18.9** | 78 |

> Muse-Glimmer-1.5-30B（2026-12-21、`lzllm bench`、`ctx 16384`）の圧縮後のサイズは、エンジンがロードするテキストモデルの重みです。文脈位置 8192 での decode は 14.4 Tok/s。export 用に残すビジョン部を含めると 42.4 GiB で、`export --check` で元の 12 ファイルすべてが一致します（[spec](spec/SPEC_52_muse_glimmer.md)）。
>
> 2026-12-04 の 2 行は、同じ日に別々に `lzllm bench`（`ctx 4096`）で測った値です。圧縮後のサイズはエンジンがロードする重みです（2 行目は `--policy balanced --budget-gb 44.4` で、ルーティングされるエキスパートは全部レーン長圧縮の `EH v2`、アテンションと `lm_head` は `ZN4-RS`。このモデルは `lzllm export` 用に MTP・ビジョン部 1.9 GiB も保存。`export --check` で元の 16 ファイルすべてが一致）。レーン長の圧縮により、Qwen3-30B-A3B を `EH v2` にした場合は `38.6 GiB`（`1.474×`、同じテンソルで以前は `1.450×`）と見積もられます。
>
> Qwen3.5-MoE では選択された 8 個の専門家を 1 回のカーネル起動にまとめる grouped GEMV により、`EH v2` で `1.93×`（`7.85 → 15.1 Tok/s`）、`ZN4-RS` で `1.69×`（`7.63 → 12.9 Tok/s`）の高速化を達成しています。また、2 枚以上の GPU での dense オフロード時はデュアル PCIe 並列転送（`LZLLM_OFFLOAD_DUAL=1`、[spec/SPEC_22_dual_pcie_offload.md](spec/SPEC_22_dual_pcie_offload.md)）により decode が **1.5×〜2.0×** 高速化します（Qwen2.5-14B `speed`・R9700 + RX 7900 XTX、12 層オフロード時 `2.7 → 5.4 Tok/s`）。

### 3. 先読み（n-gram の下書き）

プロンプトやそれまでの出力から写した下書きの token を、最大 8 token の 1 回の forward でまとめて確かめます（prompt lookup）。サンプリングでは棄却サンプリングでモデルの分布をそのまま保ちます。確かめる下書きの数は、その GPU で測った複数 token の forward の時間と受理の率から選ぶので、入力を写さない文章では先読みなしの速度のままです。dense と MoE のエンジンが対象（MoE の 2〜16 token の expert は 1 回の grouped GEMV）。Qwen3.5 / Qwen4 は対象外（線形 attention の状態を巻き戻せない）。`LZLLM_SPEC=0` で無効（[spec](spec/SPEC_46_speculative_decoding.md)）。`lzllm bench` は先読みなしの decode を測ります。

| モデル | GPU | 作業 | 先読みなし (Tok/s) | 先読みあり (Tok/s) | 倍率 | 受理率 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-8B `ZN4-RS` | RX 7900 XTX | コードの書き換え | 60.1 | **215.8** | 3.59× | 87% |
| Qwen3-8B `ZN4-RS` | RX 7900 XTX | 引用つき要約 | 60.7 | **76.0** | 1.25× | 31% |
| Qwen3-8B `ZN4-RS` | RX 7900 XTX | 自由な物語 | 61.6 | **60.1** | 0.97× | 3% |
| Qwen3-8B `ZN4-RS` | R9700 | コードの書き換え | 48.1 | **235.2** | 4.89× | 85% |
| Qwen3-8B `ZN4-RS` | R9700 | 引用つき要約 | 48.5 | **68.2** | 1.41× | 28% |
| Qwen3-8B `ZN4-RS` | R9700 | 自由な物語 | 49.3 | **50.8** | 1.03× | 6% |
| gpt-oss-20b `ZN4-RS` | R9700 | 引用つき要約 | 69.9 | **90.4** | 1.29× | 80% |

> 生成 384 token、温度 0（温度 0.7 は spec に記載: コードの書き換えで 2.74× / 4.50× など）。複数 token の forward は丸めが違うので、温度 0 の出力は上位が僅差の位置で先読みなしと分かれることがあります。

### 4. 同時リクエスト（batched decode）

同時に走るリクエストはそれぞれ KV スロットを取り、1 回の forward でまとめて decode します。重みの読み出しは全員で 1 回（M = 2〜16 の fused GEMV）なので、合計のスループットはリクエスト数とともに伸びます（[spec](spec/SPEC_48_batched_decode.md)）。`tests/bench_batch.py`: N 個のリクエストをエンジンのデーモンへ同時に送り、それぞれ 256 token を greedy・先読みなしで生成。合計 = 生成した全 token / prefill を含む経過時間。

| モデル | GPU | リクエスト数 | 合計 (Tok/s) | 倍率 |
| :--- | :--- | ---: | ---: | ---: |
| Qwen3-8B `ZN4-RS` | R9700 | 1 | 49.6 | 1.00× |
| Qwen3-8B `ZN4-RS` | R9700 | 2 | 93.1 | 1.88× |
| Qwen3-8B `ZN4-RS` | R9700 | 4 | 156.7 | 3.16× |
| Qwen3-8B `ZN4-RS` | R9700 | 8 | **342.1** | 6.90× |
| Qwen3-8B `ZN4-RS` | RX 7900 XTX | 1 | 60.4 | 1.00× |
| Qwen3-8B `ZN4-RS` | RX 7900 XTX | 2 | 81.3 | 1.35× |
| Qwen3-8B `ZN4-RS` | RX 7900 XTX | 4 | 134.1 | 2.22× |
| Qwen3-8B `ZN4-RS` | RX 7900 XTX | 8 | **289.0** | 4.78× |

> RX 7900 XTX（gfx1100）では 2〜8 行の fused GEMV がまだ 1 行の約 1.5 倍かかるため（spec/SPEC_45）、2〜4 リクエストでの伸びが小さくなります。

### 5. 長文品質検証（WikiText-2 · 2,048 トークン）

既定の融合カーネル実行時でも、パープレキシティ（PPL）および KL ダイバージェンスは「通常の BF16 推論で別 GPU に替えただけの差（HF-B）」と同水準であり、系統的な品質劣化はありません（`LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0` では同一 GPU 上で HF とビット単位で完全一致します）。

| モデル | 実行構成 | PPL | KL 平均 (nats) | top-1 一致率 |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-8B** | HF BF16 基準（R9700） | 6.8693 | 0 | 100.00% |
| **Qwen3-8B** | HF BF16 別 GPU 参考（RX 7900 XTX） | 6.8663 | 6.40e-4 | 98.88% |
| **Qwen3-8B** | `ZN4-RS`（R9700） | **6.8610** | 8.11e-4 | **98.94%** |
| **Qwen3-8B** | `EH v2`（R9700） | **6.8636** | 6.46e-4 | **98.83%** |
| **Qwen3.5-MoE (35B-A3B)** | HF BF16 基準（R9700） | 4.9795 | 0 | 100.00% |
| **Qwen3.5-MoE (35B-A3B)** | HF BF16 別 GPU 参考（RX 7900 XTX） | 4.9997 | 1.34e-2 | 95.76% |
| **Qwen3.5-MoE (35B-A3B)** | `ZN4-RS`（2 GPU · オフロード） | **4.9780** | 1.37e-2 | **96.37%** |
| **Qwen3.5-MoE (35B-A3B)** | `EH v2`（2 GPU · 全層 VRAM） | **4.9672** | 1.35e-2 | **95.70%** |

---

### 6. GGUF モデル（付属機能：llama.cpp の k-quant をそのまま実行、無損失圧縮の対象外）

| モデル（条件） | GPU | 形式 | 重み (GiB) | ロード (s) | Decode (Tok/s) | Prefill (Tok/s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **Llama-3.3-70B-Instruct**（80層、`ctx 4096`、全層 VRAM） | R9700 + RX 7900 XTX | `GGUF Q4_K_M` | 39.6 | 41 | **8.2** | 157 |
| **Qwen4-35B-A3B**（40層 MoE、`ctx 4096`、全層 VRAM） | R9700 | `GGUF Q4_K_M` | 19.9 | 42 | **13.8** | 59 |

* 配置：R9700 に 50 層 + 埋め込み（26.9 / 27.1 GiB）、RX 7900 XTX に 30 層 + 出力層（17.2 / 20.4 GiB）。`MemoryMax=18G` の下で動作。日本語・英語の回答、簡単な計算（`17 × 23 = 391`）が正しく、TUI でもチャットできる。
* Prefill は 734 トークンのプロンプト（最初のトークンまで 4.7 秒）。Decode は GGUF のブロックをレジスタ内で展開する GEMV（約 300〜450 GB/s）。Prefill は GPU・型・M ごとに、GEMV、展開 + `tl.dot` の融合 GEMM、展開 + BF16 GEMM を選ぶ（`lzllm/kernels/kquant.py`、`tests/bench_kquant.py` で測定）。
* 正しさ：`tests/test_kquant.py`（全型を llama.cpp の参照の逆量子化と比較）と `tests/test_gguf_vs_hf.py`（Llama-3.2-1B-Instruct `Q4_K_M` を `transformers` と比較：`LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0` で全層ビット一致、両モード・両 GPU で greedy 32/32 トークン一致）。

---

## 関連ドキュメント

* [spec/SPEC_20_moe_compression.md](spec/SPEC_20_moe_compression.md) — `EH v2` レーン長圧縮および読む量で重み付けした `balanced` 圧縮仕様
* [spec/SPEC_22_dual_pcie_offload.md](spec/SPEC_22_dual_pcie_offload.md) — dense モデルの 2 枚 GPU デュアル PCIe 並列オフロード仕様
* [spec/SPEC_19_gguf_kquant.md](spec/SPEC_19_gguf_kquant.md) — GGUF k-quant モデルの直接実行仕様
* [spec/SPEC_31_gguf_qwen4.md](spec/SPEC_31_gguf_qwen4.md) — Qwen4-MoE の GGUF の取り込み
* [spec/SPEC_23_tui_logo.md](spec/SPEC_23_tui_logo.md) — TUI 起動時のロゴ表示仕様
* [spec/SPEC_rust_frontend.md](spec/SPEC_rust_frontend.md) — Rust 製 CLI / インライン TUI とエンジンデーモンの設計仕様
* [spec/SPEC_cuda_validation.md](spec/SPEC_cuda_validation.md) — NVIDIA CUDA 環境での検証記録
* [AGENTS.md](AGENTS.md) — 開発・テスト手順および仕様作成ルール（`spec/`）

---

## ライセンス

[Apache License, Version 2.0](LICENSE) のもとで公開しています。

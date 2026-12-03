# 仕様 #19: GGUF（llama.cpp 形式）の k-quant モデルをそのまま実行する

対象: `lzllm/gguf.py`、`lzllm/kernels/kquant.py`、`lzllm/qlinear.py`（k-quant の経路）、`lzllm/store.py`（GGUF 参照のモデル）、`lzllm/placement.py`（scratch の見積もり）、`lzllm import-gguf`

## 1. 目的と範囲

* 目的: llama.cpp の量子化済みモデル（例: Llama 3.3 70B Instruct の Q4_K_M、42.5 GB）を、lzllm の TUI / CLI / デーモンでそのまま動かす。BF16 では VRAM に載らない大きさ（70B は BF16 で約 141 GB）を、手元の 2 枚の GPU（R9700 32 GB + 7900 XTX 24 GB）で動かせるようにする。
* GGUF の重みは、すでに非可逆に量子化されている。lzllm の無損失圧縮（ZN4-RS / EH v2）の対象ではない。「元の BF16 とビット単位で一致」「`export --check`」は適用しない。GGUF のモデルは、ファイルの中身のとおりに計算する（llama.cpp の逆量子化と同じ値）。
* 範囲:
  * アーキテクチャ: GGUF の `general.architecture == "llama"`（Llama 2 / 3.x、Mistral 系）。
  * テンソル型: F32 / F16 / BF16 / Q8_0 / Q4_K / Q5_K / Q6_K（Q4_K_M / Q5_K_M / Q6_K / Q8_0 のファイルが使う型）。
  * それ以外の型（Q2_K、Q3_K、IQ 系など）と、llama 以外のアーキテクチャは、`import-gguf` の時点で理由を示して拒否する。
* トークナイザーと config.json は、同じモデルの HF リポジトリ（またはディレクトリ）から取る（`--hf`）。GGUF 内のトークナイザーのメタデータは使わない。config.json の層数・幅・ヘッド数・FFN 幅は GGUF のメタデータと突き合わせ、食い違えば拒否する。

## 2. 入出力と形式

### `lzllm import-gguf <file.gguf> --hf <repo or dir> [--name N]`

`~/.lzllm/models/<name>/` に次を書く（重みはコピーしない）。

* `manifest.json`: `{"policy": "gguf", "gguf": <.gguf の絶対パス>, "tensors": {HF 名: {fmt, shape, gguf, gguf_type, permute, nbytes}}, "skipped": [...], "stats": {count, ratio, file_type}}`
  * `fmt`: `q4_k` / `q5_k` / `q6_k` / `q8_0`、浮動小数点の型は `raw`。
  * `permute`: Q / K の射影ならヘッド数、それ以外は 0。
  * `nbytes`: ロード後のバイト数（配置計画が使う）。k-quant はファイル上のバイト数と同じ。F32 / F16 は BF16 にして数える。
* `config.json`、トークナイザーのファイル、`generation_config.json`: `--hf` からコピーする。`output.weight` があれば `tie_word_embeddings=false` にする。
* 名前の対応: `token_embd` → `model.embed_tokens`、`output_norm` → `model.norm`、`output` → `lm_head`、`blk.N.{attn_q,attn_k,attn_v,attn_output,ffn_gate,ffn_up,ffn_down,attn_norm,ffn_norm}` → HF の名前。`rope_freqs` は使わない（config.json の `rope_scaling`（llama3）で同じ値になる）。

### ロード（ゼロコピー）

* k-quant のテンソルは、ファイルのブロック列をそのまま 1 つの u8 テンソル `{"blk": u8 [n, 行のバイト数]}` として GPU に置く（mmap のビュー → `.to(device)`）。ロード時の再符号化はしない（AGENTS.md の「Zero-copy format」）。
* ブロック形式（ggml と同じ）:

| 型 | 要素 / ブロック | バイト | 中身 |
| :-- | --: | --: | :-- |
| Q4_K | 256 | 144 | d f16, dmin f16, scales[12]（6 ビットの scale 8 個 + min 8 個）, qs[128] |
| Q5_K | 256 | 176 | d, dmin, scales[12], qh[32], qs[128] |
| Q6_K | 256 | 210 | ql[128], qh[64], scales i8[16], d f16 |
| Q8_0 | 32 | 34 | d f16, qs i8[32] |

* Q / K の行の並び: llama.cpp の変換スクリプトは、HF の重みを `w.reshape(heads, 2, D/2, k).swapaxes(1, 2)` で並べ替えて保存する（RoPE を隣り合う 2 要素に掛けるため）。エンジンは HF 式の RoPE なので、カーネルが HF の行 `h*D + i*D/2 + t` をファイルの行 `h*D + 2t + i` から読む（`parts["_perm"] = D`）。行の中身は動かさない。
* GPU へ送る前に `.clone()` する（mmap のビューを直接 `.to(cuda)` すると ROCm がファイルのページをピン留めし、常駐メモリがファイルの大きさまで増えて、ロードが 10 分以上かかった。AGENTS.md の「Host memory leaks」と同じ問題）。
* F32 / F16 / BF16（ノルムなど）は `{"w": tensor}`。エンジンが BF16 に丸める（HF の BF16 モデルと同じ値）。

### カーネル（`kernels/kquant.py`、QLinear の形式 `q4_k` / `q5_k` / `q6_k` / `q8_0`）

| 関数 | 用途 | 計算 |
| :-- | :-- | :-- |
| `matmul` | decode（M ≤ 2） | GEMV。重みは fp32 のまま、fp32 で累積、出力 BF16 |
| `matmul_large` | prefill の小〜中くらいの M | 重みをレジスタ内で BF16 に戻して `tl.dot`（[BM, BN] タイル） |
| `decode` | prefill の大きい M、ビット一致の検証 | 重み全体を BF16 に戻して scratch へ → BF16 GEMM |
| `rows` | 埋め込み | 参照した行だけを BF16 に戻す |

* どれを使うかは `kquant.route(device, fmt, M)`。GPU の世代（gfx1201 / gfx1100）と型ごとの表 `ROUTES`（`tests/bench_kquant.py` で測った値）で決める。
* 逆量子化の式は ggml の `dequantize_row_*` と同じ。積は fp32（`d * sc` を先に掛ける順も同じ）。

## 3. 不変条件と端のケース

* 値: `decode` / `rows` の出力は、llama.cpp の逆量子化（`gguf` パッケージの `gguf.quants.dequantize`）を BF16 に丸めた値とビット単位で一致する。
* HF との一致: `LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0` のとき、全層の隠れ状態と prefill の logits が、transformers で同じ GGUF を読み込んだモデル（BF16）とビット単位で一致する。transformers は独自に逆量子化し、Q / K を並べ戻す。
* 既定（融合あり）: GEMV は重みを BF16 に丸めないので、logits は丸め誤差の範囲で一致する（相対 1e-2 程度）。llama.cpp 自身も GPU では活性化を 8 ビットに量子化するため、llama.cpp とのビット一致は求めない。
* 形の制約: 列数 k は 256 の倍数（k-quant の超ブロック）。そうでないテンソルは `import-gguf` / ロード時に拒否する。
* メモリ:
  * k-quant の線形層はマージしない（q|k|v、gate|up）。scratch は、マージしない形式では線形層 1 つ分で見積もる（`placement.scratch_numel`）。
  * ホストへのオフロード、埋め込みのホスト配置は既存の仕組みのまま動く（ホストの埋め込みは GPU 0 で行ごとに BF16 に戻してホストに置く）。
* ファイルの寿命: モデルのディレクトリは .gguf を参照するだけ。`lzllm rm <model>` はディレクトリだけを消し、.gguf は残す。.gguf を消したり動かしたりすると、そのモデルはロードできない。
* 切り替え: `LZLLM_KQ_MM=0` で融合 GEMM を使わない（M ≤ `LZLLM_FUSED_MAX_M` は GEMV、それより大きい M は decode + GEMM）。

## 4. 検証の計画と結果

| 検証 | 内容 | 基準 | 結果（2026-12-03） |
| :-- | :-- | :-- | :-- |
| `tests/test_kquant.py [--gpu N]` | ランダムなブロックで、4 つの型の decode / rows / GEMV / 融合 GEMM と、並べ替えた Q / K の行の順を、`gguf.quants.dequantize` と比べる | decode と rows はビット一致、GEMM は相対 1e-2 未満 | 両 GPU で all passed |
| `tests/test_gguf_vs_hf.py <gguf> <hf>` | Llama-3.2-1B-Instruct Q4_K_M の実ファイルで transformers と比べる | 厳密モード: 全層の隠れ状態・logits がビット一致、greedy 32 トークン一致。`--fused`: argmax 一致、greedy 16 トークン以上一致 | 両 GPU、両モードで all passed（greedy 32/32） |
| `tests/bench_kquant.py <gpu>` | 70B の形で GEMV / decode + GEMM / 融合 GEMM の時間を M ごとに測る | `ROUTES` が各 M で最速の経路を選ぶ | 表に反映済み |
| 実モデル | Llama 3.3 70B Instruct Q4_K_M を R9700 + 7900 XTX で動かす（`MemoryMax=18G`） | VRAM に収まる（ctx 4096）、日本語・英語・計算の答えが正しい、TUI でチャットできる | 収まった（26.9 / 27.1 GiB + 17.2 / 20.4 GiB）。ロード 41 秒、decode 8.2 Tok/s、prefill 157 Tok/s（734 トークン）。答えは正しく、TUI でもチャットできた |

`tests/test_kquant.py` と `tests/test_gguf_vs_hf.py` は、参照として `gguf` パッケージ（と transformers の GGUF 読み込みに要る `accelerate`）を使う。プロジェクトの依存関係には入れず、`PYTHONPATH` で渡す。

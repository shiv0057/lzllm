# 仕様 #38: gpt-oss（20B / 120B）

対象: `lzllm/kernels/kquant.py`（`mxfp4`）、`lzllm/compress.py`（チェックポイントの読み込み）、`lzllm/model.py`（`Config`、gpt-oss の attention）、`lzllm/moe.py`（router と experts）、`tests/test_gptoss.py`。計画: SPEC_32 の 3（第 2 段階）。

## 1. 目的と範囲

`openai/gpt-oss-20b`（21B、active 3.6B）と `gpt-oss-120b` を、HF のチェックポイント（experts は MXFP4、それ以外は BF16）から `lzllm pull` / `compress` で動かす。

* experts は MXFP4 のブロックをそのまま VRAM に置き、k-quant と同じくカーネルの中で展開する（GEMV、融合 GEMM、grouped GEMV）。チェックポイントのビットを変えないので、重みの損失はない。
* BF16 の部分（attention、埋め込み、`lm_head`、router、bias、sink）は既存の方式（ZN4-RS / EH v2 / raw）。
* 20B は 1 枚（約 13 GB）、120B（約 61 GB）は experts をホストに置いて動かす見込み。
* 範囲外: `lzllm export`（MXFP4 の並べ替えを元に戻す処理）、llama.cpp の GGUF の gpt-oss（MXFP4 の並びが違う）、ツール呼び出しの書式（harmony）の解釈。

## 2. 構造（HF `GptOssForCausalLM` と同じ計算）

| 部品 | 内容 | lzllm での扱い |
| :-- | :-- | :-- |
| attention | GQA（64 head / 8 kv、head_dim 64）、q/k/v/o に bias、head ごとの sink、層ごとに sliding window（128）と全体が交互 | 新しい関数。HF の eager と同じ順の演算（QK^T × scale + mask、sink を連結、最大値を引いて softmax、sink を落として V） |
| RoPE | YaRN（factor 32、`truncate: false`）、前半と後半で回す | 既存（SPEC_33） |
| router | `linear(h, W, b)`、top-4、選んだ値だけで softmax | 新しい関数 |
| experts | 32 個（120B は 128）。`gate_up = x W + b`、gate = 偶数列、up = 奇数列、`gate = min(gate, 7)`、`up = clamp(up, -7, 7)`、`(up + 1) · gate · σ(1.702 · gate)`、`down = · W + b` | 新しい関数。gate_up の行は取り込み時に gate を前、up を後ろに並べ替える（行の並べ替えなので正確） |
| norm | RMSNorm（重みを掛けてから元の型へ） | 既存 |

## 3. MXFP4 の形式

チェックポイント: `...experts.gate_up_proj_blocks` [E, N, K/32, 16] u8、`..._scales` [E, N, K/32] u8（e8m0）、`..._bias` [E, N]。要素 2i は下位 4 ビット、2i+1 は上位 4 ビット。値 = FP4_E2M1[nibble] × 2^(scale − 127)、FP4_E2M1 = [0, .5, 1, 1.5, 2, 3, 4, 6, −0, −.5, …, −6]。

lzllm の `mxfp4`（`kquant` の形式 7）: 1 行 = K/32 個のブロック、ブロック = [scale 1 B、qs 16 B]（17 B / 32 要素、256 要素あたり 136 B）。チェックポイントの blocks と scales を交互に並べるだけ（ビットはそのまま）。展開: scale は浮動小数点のビット操作で 2^(s−127) を作る（s = 0 は 2^−127 を別に扱う）。

取り込み: expert e の `gate_up_proj.weight`（[2I, H] の mxfp4）と `gate_up_proj.bias`（gate の行を前に並べ替え）、`down_proj.weight` / `.bias`。router は `mlp.router.weight` / `.bias`、sink は `self_attn.sinks`。

## 4. 不変条件

* `mxfp4` の展開は HF の `convert_moe_packed_tensors` と bit 一致。
* 既存の形式とモデルの結果は変わらない。
* `LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0` で、小さいランダムなモデルの prefill の logits・greedy が HF（eager、同じ重み）と一致する。

## 5. 検証

| 検証 | 基準 |
| :-- | :-- |
| `tests/test_kquant.py` に `mxfp4` | 展開が参照と一致、rows、GEMV / GEMM の誤差 1% 未満、grouped GEMV が expert ごとと bit 一致 |
| `tests/test_gptoss.py`: 小さいランダムな gpt-oss（experts は MXFP4 のチェックポイント形式）を compress | experts のビットが保たれる。HF との logits（`FUSED_MAX_M=0`）・greedy、sliding window をまたぐ長さ |
| 実モデル `openai/gpt-oss-20b` | 応答と `lzllm bench --ctx 4096` |

## 6. 実装の補足

* K が 256 の倍数でない（gpt-oss は 2880）: `mxfp4_pack` は行の末尾を 0 のブロックで 256 要素単位まで埋め、k-quant のカーネルは論理的な K を受け取って K 以上の列を読み書きしない（既存の形式は K が 256 の倍数なので結果は変わらない）。
* decode（M = 1）: 選んだ k 個の expert を grouped GEMV 2 回（gate_up / down）でまとめて計算し、bias を足して `weighted_seq_sum` で合計する。1 つずつの計算と同じカーネル・同じ順なので結果は一致する（実モデルの greedy 48 トークンが `LZLLM_MOE_GROUPED=0` と一致）。
* HF との一致（`FUSED_MAX_M=0`）: gfx1100 では行列の列の並びで BLAS の丸めが変わるため、gate_up の行列を HF と同じ gate / up 交互の列に並べ直して掛け、結果を戻す（並べ替えなので正確）。
* `lzllm export` は MXFP4 のモデルを拒否する（範囲外）。

## 7. 結果

| 検証 | 結果 |
| :-- | :-- |
| `tests/test_kquant.py`（K = 1024 / 2880） | 両 GPU で通過 |
| `tests/test_gptoss.py`（raw / speed / capacity） | R9700・RX 7900 XTX とも全層の hidden・logits が HF と bit 一致、greedy 24/24 |
| `openai/gpt-oss-20b`（speed、13.3 GiB、experts は MXFP4 のまま） | 東京・391・Fibonacci とも正答（harmony の analysis / final も正しい） |
| `lzllm bench --ctx 4096`（2 枚） | prefill 1676 Tok/s、decode 21.6 → 36.2 Tok/s（grouped decode） |

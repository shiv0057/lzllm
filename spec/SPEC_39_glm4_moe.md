# 仕様 #39: GLM-4.5-Air（`Glm4MoeForCausalLM`、HF と GGUF）

対象: `lzllm/kernels/kquant.py`（IQ4_NL / Q5_1）、`lzllm/gguf_qwen4.py`（ゼロコピー）、`lzllm/model.py`（`Config`、部分 RoPE）、`lzllm/moe.py`（router、shared expert、先頭の dense 層）、`lzllm/compress.py`（MTP 層を除く）、`lzllm/gguf.py`（`glm4moe` の取り込み）、`tests/test_glm4moe.py`。計画: SPEC_32 の 6（第 2 段階）。

## 1. 目的と範囲

`zai-org/GLM-4.5-Air`（106B、active 12B）を llama.cpp の GGUF（`glm4moe`）で動かす。その前提として、HF 形式の `Glm4MoeForCausalLM` をエンジンに入れる（小さいモデルで HF と bit 一致を確かめるため）。

* GLM-4.5-Air の Q4_K_M は約 73 GB で、VRAM（47 GB）に入らない。expert の一部はホストに置く（既存の仕組み）。ホストの RAM が 31 GB なので、Q2_K / Q3_K（約 45〜55 GB）が現実的な対象。
* 範囲外: MTP（`num_nextn_predict_layers` の層は読み込まない）、GLM-4.5（355B）、ツール呼び出しの書式。

## 2. 構造（HF `Glm4MoeForCausalLM` と同じ計算）

| 部品 | 内容 | lzllm での扱い |
| :-- | :-- | :-- |
| attention | GQA、q/k/v に bias（o はなし）、`use_qk_norm`（Air は false）、RoPE は head_dim の前半だけ（`partial_rotary_factor` 0.5、NeoX 式） | 既存の `Layer.forward`。`Rope` に回転する幅 `rot_dim` を足し、残りはそのまま連結 |
| 先頭の dense 層 | `first_k_dense_replace` 層まで（Air は 1）は通常の MLP（`intermediate_size`） | `LayerMoE` が dense の層では `Layer.mlp` を使う |
| router | fp32 の `linear`、sigmoid、`+ e_score_correction_bias` で選ぶ（group top-k: 各 group の上位 2 個の和で `topk_group` 個の group）、重みは bias なしの sigmoid、`norm_topk_prob` で正規化、`routed_scaling_factor` を掛ける。重みは fp32 のまま expert の出力に掛ける | 新しい関数 `route_glm` |
| experts | 128 個、top-8、SwiGLU（`moe_intermediate_size`） | 既存（`routed_experts`、Mixtral と同じく fp32 の重み） |
| shared expert | `n_shared_experts × moe_intermediate_size` の MLP、routed の和に足す | `mlp.shared_experts.*` を `Layer.mlp` と同じ形で読む |

## 3. GGUF（`glm4moe`）

テンソル名: `blk.N.attn_{q,k,v}.{weight,bias}`、`attn_output`、`attn_norm`、`post_attention_norm`、dense 層は `ffn_{gate,up,down}`、MoE 層は `ffn_gate_inp`（router、F32）、`exp_probs_b.bias`（correction bias）、`ffn_{gate,up,down}_exps`、`ffn_{gate,up,down}_shexp`。Q / K は並べ替えなし（NeoX）。MTP の層（`blk.46` 以降）は読まない。取り込みは Qwen3-MoE と同じ方式（HF の名前の safetensors に並べ直す）。

## 4. 不変条件

* 既存のモデルの結果は変わらない（`rot_dim` は既定で head_dim）。
* `LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0` で、小さいランダムな GLM-4-MoE の hidden（層ごと）・logits・greedy が HF と一致。

## 5. 検証

| 検証 | 基準 |
| :-- | :-- |
| `tests/test_glm4moe.py`: 小さいランダムな `Glm4MoeForCausalLM`（dense 1 層 + MoE、group 2、shared 1） | 層ごとの hidden・logits が HF と bit 一致、greedy |
| `tests/test_gguf_qwen3.py glm4moe`: 同じモデルを llama.cpp で GGUF（Q8_0 など）にして取り込み | logits・greedy が HF に近い |
| 実モデル GLM-4.5-Air の GGUF（Q2_K など） | 応答と `lzllm bench --ctx 4096` |

## 6. 実装の補足

* 新しい GGUF 形式: `IQ4_NL`（32 要素 18 B、IQ4_XS と同じ符号表）と `Q5_1`（32 要素 24 B、`d · q + m`）。bartowski の Q2_K は dense / expert の down に IQ4_NL、shared expert の down に Q5_1 を使う。
* K が 256 の倍数でない行（expert の down、K = 1408）: 読み込み時に 0 のブロックで 256 要素単位まで埋め、カーネルは K 以上の列を読み書きしない（MXFP4 と同じ）。
* ゼロコピーの取り込み（`LZLLM_GGUF_ZEROCOPY`、既定 1）: Qwen3-MoE / GLM-4-MoE の GGUF は、manifest の各テンソルが `.gguf` の中の位置（`src`: [ファイル、テンソル名、expert 番号]）を指すだけで、重みを書き直さない。読み込み時に expert の gate と up の行をつなぎ、必要なら行を埋める（ビットの再符号化はしない）。GLM-4.5-Air Q2_K: 取り込み 3 秒・24 MB（従来は約 46 GB の読み書き）、速度は同じ。

## 7. 結果

| 検証 | 結果 |
| :-- | :-- |
| `tests/test_glm4moe.py`（raw / speed / capacity） | R9700・RX 7900 XTX とも全層の hidden・logits が HF と bit 一致、greedy 24/24 |
| `tests/test_gguf_qwen3.py glm4_moe`（bf16 / q8_0、ゼロコピーと従来の両方） | bf16 は HF と完全一致、q8_0 は基準内 |
| `tests/test_kquant.py`（IQ4_NL / Q5_1、K = 1408） | 両 GPU で通過 |
| GLM-4.5-Air Q2_K（bartowski、43 GiB） | 東京・391・Fibonacci とも正答 |
| `lzllm bench --ctx 4096`（2 枚） | prefill 241 Tok/s、decode 16.6 Tok/s（ゼロコピー）／16.9 Tok/s（従来） |

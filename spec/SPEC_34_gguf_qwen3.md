# 仕様 #34: Qwen2 / Qwen3 / Qwen3-MoE の GGUF を取り込む

対象: `lzllm/gguf.py`、`lzllm/gguf_qwen4.py`（書き出しの共通部分）、`lzllm/moe.py`（k-quant の experts の grouped GEMV）、`tests/test_gguf_qwen3.py`。計画: SPEC_32 の 1。

## 1. 目的と範囲

llama.cpp の GGUF のうち、アーキテクチャ `qwen2`、`qwen3`、`qwen3moe`（Q4_K / Q5_K / Q6_K / Q8_0 / F16 / BF16 / F32）を `lzllm import-gguf <file> --hf <repo>` で動かす。新しい量子化形式（IQ4_XS、Q3_K、Q2_K）は別の仕様にする。

## 2. 方式

| アーキテクチャ | 方式 | 理由 |
| :-- | :-- | :-- |
| `qwen2`、`qwen3` | llama と同じ: manifest が .gguf の中を指し、ブロックをそのまま読む（コピーなし） | テンソルは 1 対 1。llama.cpp の変換は Qwen の Q / K の行を並べ替えない（`permute` は 0） |
| `qwen3moe` | Qwen4 と同じ: HF の名前・形で safetensors に書き出す（ブロックはそのまま、無損失の並べ替え） | experts は `[E, I, H]` の 3 次元で、lzllm は expert ごとの `gate_up_proj`（gate と up の行の連結）を読むので、1 対 1 にならない |

名前の対応（GGUF → HF）: `attn_q/k/v/output`、`attn_q_norm` → `self_attn.q_norm`、`attn_k_norm` → `self_attn.k_norm`、`attn_norm`、`ffn_norm`、`ffn_gate/up/down`、`ffn_gate_inp` → `mlp.gate`、`ffn_gate_exps / ffn_up_exps / ffn_down_exps` → `mlp.experts.<e>.gate_up_proj / down_proj`、`token_embd`、`output_norm`、`output`。Qwen2 の q / k / v の bias も同じ名前の `.bias`。

config.json の `architectures` は GGUF のアーキテクチャと合うものだけ受け付ける（`qwen2` → `Qwen2ForCausalLM`、`qwen3` → `Qwen3ForCausalLM`、`qwen3moe` → `Qwen3MoeForCausalLM`）。層数・hidden・head 数を GGUF のメタデータと照合する。

MoE の decode: k-quant の experts も Qwen4 と同じく行方向に連結して grouped GEMV（`LZLLM_KQ_GROUPED=0` で expert ごと）。

## 3. 不変条件

* 取り込んだ重みは .gguf のブロックのまま（量子化をやり直さない）。
* llama の取り込みは変わらない。
* `LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0` で、同じ重み（取り込んだものを展開した BF16）の HF と logits・greedy が一致する。

## 4. 検証

| 検証 | 基準 |
| :-- | :-- |
| `tests/test_gguf_qwen3.py`: 小さいランダムな Qwen2 / Qwen3 / Qwen3-MoE を llama.cpp の `convert_hf_to_gguf.py` で bf16 と q8_0 にして取り込む | bf16 は全テンソルが HF と完全一致、q8_0 は量子化誤差内。展開した重みを入れた HF と logits の top-1 が同じ、greedy の先頭 8 トークン以上が一致 |
| 実モデル（Qwen3 の Q4_K_M など、このマシンに載るもの） | 応答と `lzllm bench` |

## 5. 結果（2026-12-06）

| 検証 | 結果 |
| :-- | :-- |
| `tests/test_gguf_qwen3.py`（llama.cpp 2ed8d09 の変換、`LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0`） | qwen2 / qwen3 / qwen3_moe × bf16 / q8_0 の全部が all passed。bf16 は全テンソルと prefill の logits が HF と完全一致、greedy 16/16。q8_0 は重みの差 4.9e-3（量子化誤差）、展開した重みの HF と greedy 16/16 |
| `tests/test_gguf_vs_hf.py`（Llama-3.2-1B Q4_K_M、回帰） | 全層 bit 一致、greedy 32/32。llama の取り込みは変わらない |
| 実モデル Qwen/Qwen3-30B-A3B-GGUF `Q4_K_M`（17.3 GiB、取り込み後 18 GiB） | RX 7900 XTX に全 48 層。`lzllm bench --ctx 4096`: prefill 454 Tok/s、decode 13.3 Tok/s（`LZLLM_KQ_GROUPED=0` では 9.5）。同じモデルの ZN4-RS（speed）は 19.4 Tok/s。「日本の首都は東京です。」「391」、Fibonacci のコードも正しい |

テストの注意: HF のモデルを `.to(bfloat16)` すると RoPE の `inv_freq` も bf16 に丸まり、HF 側の数値がずれる（`test_arch_vs_hf.py` と同じく fp32 のまま戻す）。テストのモデルは一時的な `$LZLLM_HOME` に書く（`lzllm.store` は import 時に読むので、import の前に設定する）。

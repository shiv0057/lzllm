# 仕様 #33: YaRN（RoPE の拡張）

対象: `lzllm/model.py`（`yarn`、`inv_freq`、`Rope`）、`lzllm/qwen35.py`（`Config35`、`Rope35`）、`tests/test_arch_vs_hf.py`（YaRN の設定を追加）。計画: SPEC_32 の 2。

## 1. 目的と範囲

`rope_scaling` / `rope_parameters` の `rope_type: "yarn"` を持つモデル（Qwen3 の 32k 超の文脈、Qwen3-MoE、Qwen3.5 / Qwen4 で YaRN を指定したもの）を、transformers と同じ数値で動かす。今まではエラーで止めていた。

## 2. 計算（transformers `_compute_yarn_parameters` と同じ）

* `dim` = head_dim × `partial_rotary_factor`、`pos_freqs = base ** (arange(0, dim, 2).float() / dim)`
* `factor` が無ければ `max_position_embeddings / original_max_position_embeddings`
* `attention_factor` が無ければ: `mscale` と `mscale_all_dim` があれば `get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim)`、なければ `get_mscale(factor)`（`0.1·ln(factor) + 1`、factor ≤ 1 は 1）
* `beta_fast` 32、`beta_slow` 1、`truncate`（既定 true）で補正範囲 `[low, high]` を求め、ramp で外挿と内挿の `inv_freq` を混ぜる。すべて fp32（CPU）
* cos / sin は GPU で `emb.cos() * attention_factor` を計算してから bf16 にする（HF の rotary の forward と同じ順番）

## 3. 不変条件

* HF の経路（`LZLLM_FUSED_MAX_M=0`、`LZLLM_FUSED_OPS=0`）で、YaRN の設定の小さいモデルの隠れ状態と logits が transformers と bit 一致する。
* `rope_type` が default / llama3 / linear のモデルは数値が変わらない（`attention_factor` は掛けない）。
* その他の `rope_type`（`dynamic`、`longrope` など）は今までどおりエラー。

## 4. 検証

| 検証 | 基準 |
| :-- | :-- |
| `tests/test_arch_vs_hf.py` の `llama_yarn` / `qwen3_yarn` / `qwen3_yarn_ms`（`mscale` 付き）/ `qwen3_moe_yarn`（factor 4、original 32） | 隠れ状態・logits が bit 一致、greedy が一致 |
| Qwen3.5 / Qwen4 の `Rope35`（partial 0.25、factor 4 と mscale 付き factor 8） | cos / sin の表が HF の `Qwen3_5MoeTextRotaryEmbedding` と bit 一致 |
| `tests/test_arch_vs_hf.py` | 今までどおり |

## 5. 結果（2026-12-06）

| 検証 | 結果 |
| :-- | :-- |
| `tests/test_arch_vs_hf.py`（既存 9 + YaRN 4、`LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0`） | all passed。既存のアーキテクチャも変わらず |
| `Rope35` の YaRN の表 | HF と bit 一致（attention factor 1.1386 と 0.9496） |
| `tests/test_qwen4.py` | all passed（`Rope35` の変更で既定の RoPE は変わらない） |

実モデル（Qwen3 の 128k 設定など）での長文脈の確認は未実施。

# 仕様 #32: 未対応モデルへの対応計画（ロードマップ）

この文書は計画で、各項目は実装の前に個別の仕様（`spec/SPEC_<番号>_<名前>.md`）を書く。2026-12-06 時点。

## 1. 前提

* ハードウェア: R9700 32 GB + RX 7900 XTX 24 GB（VRAM 合計 約 47 GB、P2P なし）、メモリ 31 GB、ディスクの空き 約 130 GB。
* 対応済み: Dense（Qwen2 / Qwen3 / Llama / Mistral / Gemma 3 / OLMo-2 / Granite 3.x / SmolLM3）、MoE（Qwen3-MoE / Mixtral / Qwen3.5-MoE / Qwen4-MoE）、GGUF（`llama`、`qwen4exp`。Q4_K / Q5_K / Q6_K / Q8_0）。
* 同じ構造で大きさや学習が違うモデル（派生、ファインチューン）は実装の追加なしで動く。新しい部品（attention、残差、正規化、RoPE など）を持つモデルだけが実装を要する。
* 重要度 = 使われ方 × このマシンで動かせるか × 手間の小ささ。

## 2. 優先順位

| 順位 | 対象 | 理由 | 手間 | 主な作業 |
| :-- | :-- | :-- | :-- | :-- |
| 1 | GGUF の対応を広げる（Qwen3 / Qwen3-MoE / Qwen3.5 / Mistral / Gemma 3、IQ4_XS・Q3_K・Q2_K） | 配布が最も多い形式で、47 GB の VRAM に大きなモデルを載せる手段。エンジンは対応済み | 小〜中 | アーキテクチャごとの名前の対応と変換の戻し、新しい量子化形式の GEMV / 展開カーネル |
| 2 | YaRN（RoPE の拡張） | 32k を超える長文脈（Qwen3 など）の前提。多くのモデルに効く | 小 | `inv_freq` と attention の倍率（`mscale`） |
| 3 | gpt-oss（20B / 120B） | 広く使われる MoE。20B は 1 枚、120B はホスト退避で動く見込み | 中 | sink attention、sliding window の交互配置、MXFP4 の experts のカーネル（非可逆、GGUF と同じ扱い） |
| 4 | Qwen3-Next / Qwen3.5 の dense 版 | Qwen3.5-MoE の実装を使い回せる | 小 | 判定と設定、MoE なしの経路 |
| 5 | Phi-3 / Phi-4 | 小さく性能のよい dense | 小 | まとまった qkv / gate_up の分割、LongRoPE |
| 6 | GLM-4.5-Air | 人気の MoE（106B）。実用は GGUF（1 と組み合わせ） | 中 | sigmoid router（bias 付き）、partial RoPE、shared expert |
| 7 | MTP による先読み（speculative decoding） | Qwen3.5 / Qwen4 は MTP の重みを持つ。decode 1.5〜2 倍の見込み | 中〜大 | MTP 層、検証付きデコード、線形 attention の状態の巻き戻し |
| 8 | ハイブリッド SSM（Nemotron-H、Granite 4 など、Mamba2 系） | 増えている系統 | 大 | Mamba2 の scan（chunk と step）、状態 |
| 9 | 画像の入力（Qwen3.5 / Qwen4 / Gemma 3 の vision） | 需要はあるが範囲が広い | 大 | vision tower、mRoPE の位置、TUI / API の入力 |
| 10 | DeepSeek V3 / R1、Kimi K2 | 重要だが 671B〜1T、Q2 でも 200 GB 超でこのマシンでは動かない | 大 | MLA など。ハードウェアが増えるまで保留 |

## 3. 段階

| 段階 | 順番 | 目安 |
| :-- | :-- | :-- |
| 第 1 段階（既存の部品の組み合わせ） | 2 YaRN → 1 GGUF 拡張（Qwen3 / Qwen3-MoE → IQ4_XS / Q3_K / Q2_K → その他のアーキテクチャ）→ 4 → 5 | 1 項目 数日 |
| 第 2 段階 | 3 gpt-oss → 6 GLM-4.5-Air（GGUF） | 1 項目 1〜2 週 |
| 第 3 段階 | 7 MTP → 8 → 9 | 1 項目 数週 |

## 4. 各項目の共通の手順と基準

1. 個別の仕様を書く（目的と範囲、形式、不変条件、検証）。
2. 小さなランダムなモデルで HF と bit 一致するテスト（`LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0`）。GGUF は llama.cpp の `convert_hf_to_gguf.py` を通し、取り込んだ重みが一致することを確かめる。
3. 無損失の形式（ZN4-RS / EH v2）では `lzllm export --check` が元に戻る。
4. 高速化には `LZLLM_*` の切り替えスイッチを付ける。
5. 実モデル（このマシンに載るもの）で `lzllm bench --ctx >= 768` と応答を確かめ、README / README.ja / web（ja・en）に反映する。

## 5. 進み具合

| 項目 | 状態 | 仕様 |
| :-- | :-- | :-- |
| 2 YaRN | 完了（小さいモデルで HF と bit 一致） | SPEC_33_yarn_rope.md |
| 1 GGUF: Qwen2 / Qwen3 / Qwen3-MoE | 完了（Qwen3-30B-A3B Q4_K_M で確認） | SPEC_34_gguf_qwen3.md |
| 1 GGUF: Q2_K / Q3_K / IQ4_XS | 完了（Qwen3-30B-A3B IQ4_XS / Q2_K で確認） | SPEC_35_gguf_lowbit.md |
| 1 GGUF: Mistral / Gemma 3 / Qwen3.5-MoE | 完了（Mistral 7B、Gemma 3 12B、Qwen3.5-35B-A3B の Q4_K_M で応答を確認） | SPEC_36_gguf_gemma3_qwen35.md |
| 3 gpt-oss | 20B 完了（小さいモデルで HF と bit 一致、実モデルで応答と bench を確認）。120B は未確認 | SPEC_38_gpt_oss.md |

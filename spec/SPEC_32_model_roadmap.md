# 仕様 #32: 未対応モデルへの対応計画（ロードマップ）

この文書は計画で、各項目は実装の前に個別の仕様（`spec/SPEC_<番号>_<名前>.md`）を書く。2026-12-06 作成、2026-12-07 に方針を改訂（§0）。

## 0. 方針（2026-12-07 改訂）

lzllm の目的は、BF16 の重みを可逆圧縮（ZN4-RS / EH v2）したまま VRAM に置き、HF と bit 一致する結果で動かすこと。初版の計画は「47 GB の VRAM に大きなモデルを載せる」ことを優先して GGUF の拡張を第 1 段階に置いたため、llama.cpp と同じ方向（非可逆に量子化済みの重みを動かす）へずれた。これを改める。

* **中心**: 可逆圧縮の経路。新しいアーキテクチャは HF の BF16 チェックポイントから `compress` で対応し、圧縮率・圧縮したままの計算の速度・圧縮した experts のホスト退避を改善する。
* **GGUF は付属機能**: llama.cpp の量子化済みファイルを動かす互換機能として、既存の対応（下の「進み具合」の GGUF の行）は保守するが、新しい量子化形式やアーキテクチャの GGUF 対応は追加しない。無損失圧縮の対象外であることを README / web に明記する。
* **元から量子化されたチェックポイント**（gpt-oss の MXFP4 の experts）は、配布元のビットを変えずに動かすので重みの損失はないが、可逆圧縮は効かない。BF16 の部分（attention、埋め込みなど）は圧縮する。

## 1. 前提

* ハードウェア: R9700 32 GB + RX 7900 XTX 24 GB（VRAM 合計 約 47 GB、P2P なし）、メモリ 31 GB。
* 対応済み（可逆圧縮）: Dense（Qwen2 / Qwen3 / Llama / Mistral / Gemma 3 / OLMo-2 / Granite 3.x / SmolLM3 / Muse-Glimmer 1.5（テキスト、SPEC_52））、MoE（Qwen3-MoE / Mixtral / Qwen3.5-MoE / Qwen4-MoE / gpt-oss / GLM-4-MoE）。
* 付属機能（GGUF）: `llama`、`qwen2`、`qwen3`、`qwen3moe`、`gemma3`、`qwen35moe`、`qwen4exp`、`glm4moe`（Q2_K〜Q8_0、Q5_1、IQ4_XS、IQ4_NL）。保守のみ。
* 同じ構造で大きさや学習が違うモデル（派生、ファインチューン）は実装の追加なしで動く。
* 重要度 = 可逆圧縮の目的に効くか × 使われ方 × このマシンで動かせるか × 手間の小ささ。

## 2. 優先順位（改訂後）

| 順位 | 対象 | 理由 | 手間 | 主な作業 |
| :-- | :-- | :-- | :-- | :-- |
| 1 | 圧縮した experts のホスト退避の高速化 | 圧縮（BF16 の約 70%）しても VRAM に入らない MoE（Qwen3.5 / Qwen4 / gpt-oss-120b など）を実用速度にする。可逆圧縮でしか得られない「無損失で大きなモデル」の要 | 中 | 選ばれた expert の転送の重ね合わせ、ホスト側の配置、転送量の計測 |
| 2 | 圧縮率と圧縮したままの計算の速度（ZN4-RS / EH v2） | 本体の性能。全モデルに効く | 中〜大 | 符号化の改善の検討、融合 GEMM / grouped GEMV の調整 |
| 3 | Qwen3-Next / Qwen3.5 の dense 版 | Qwen3.5-MoE の実装を使い回せる | 小 | 判定と設定、MoE なしの経路 |
| 4 | Phi-3 / Phi-4 | 小さく性能のよい dense | 小 | まとまった qkv / gate_up の分割、LongRoPE |
| 5 | MTP による先読み（speculative decoding） | Qwen3.5 / Qwen4 / GLM は MTP の重みを持つ（圧縮して保存できる）。decode 1.5〜2 倍の見込み | 中〜大 | MTP 層、検証付きデコード、線形 attention の状態の巻き戻し |
| 6 | ハイブリッド SSM（Nemotron-H、Granite 4 など、Mamba2 系） | 増えている系統 | 大 | Mamba2 の scan（chunk と step）、状態 |
| 7 | 画像の入力（Qwen3.5 / Qwen4 / Gemma 3 / Muse-Glimmer の vision） | 需要はあるが範囲が広い | 大 | vision tower、mRoPE の位置、TUI / API の入力 |
| 8 | DeepSeek V3 / R1、Kimi K2 | 671B〜1T。BF16 の圧縮でもこのマシンには載らない | 大 | ハードウェアが増えるまで保留 |
| — | GGUF の新しい形式・アーキテクチャ | 方針により追加しない（既存の保守のみ） | — | — |

## 3. 段階

| 段階 | 順番 | 目安 |
| :-- | :-- | :-- |
| 第 1 段階（済み） | YaRN → GGUF 拡張 → gpt-oss → GLM-4-MoE | — |
| 第 2 段階 | 1 ホスト退避 → 2 圧縮率・速度 → 3 → 4 | 1 項目 数日〜2 週 |
| 第 3 段階 | 5 MTP → 6 → 7 | 1 項目 数週 |

モデルによらないランタイムの土台（長い文脈の attention、M = 2〜16 の GEMV、先読みの土台、複数の系列のまとめ処理、API の機能、計測）は SPEC_42_runtime_review.md で扱う。5 の MTP は、そこの先読みの土台の上に作る。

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
| GLM-4-MoE（HF・GGUF） | HF 形式は小さいモデルで HF と bit 一致。GLM-4.5-Air は BF16 で約 206 GiB のため、このマシンでは GGUF（付属機能）の Q2_K でのみ実モデルを確認 | SPEC_39_glm4_moe.md |
| gpt-oss | 20B 完了（小さいモデルで HF と bit 一致、実モデルで応答と bench を確認）。120B は未確認 | SPEC_38_gpt_oss.md |
| 1 圧縮した expert のホスト退避 | 完了（スロット形式の grouped GEMV、ゼロコピー / 一括コピーを GPU ごとに自動選択、ピン留めの確保を過不足なしに。Qwen4-35B-A3B の 8 層退避で decode 12 Tok/s ≈ 全部 VRAM） | SPEC_40_host_expert_offload.md |
| 2 圧縮したままの計算の速度: decode の CPU 負荷 | 完了（Triton の起動キャッシュ、融合経路を Gemma 3・Qwen3-MoE / Mixtral・GLM-4-MoE・gpt-oss に。decode: Qwen3-0.6B 64 → 88、Qwen3-8B `ZN4-RS` 57.9 → 61.7（RX 7900 XTX）、gpt-oss-20b 36 → 80、Gemma-3-1B 27 → 61 Tok/s。この後は起動の回数そのものを減らす、SPEC_41 §5） | SPEC_41_fast_launch.md |

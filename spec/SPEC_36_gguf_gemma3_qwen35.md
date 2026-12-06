# 仕様 #36: Mistral / Gemma 3 / Qwen3.5-MoE の GGUF

対象: `lzllm/gguf.py`、`lzllm/gguf_qwen4.py`、`lzllm/qwen35.py`（`Config35.out_vtiled`）、`tests/test_gguf_qwen3.py`。計画: SPEC_32 の 1。

## 1. 目的と範囲

llama.cpp の GGUF のうち、`llama`（Mistral）、`gemma3`、`qwen35moe` を `import-gguf` で動かす。Qwen3.5 の dense 版（`qwen35`）は、エンジンの dense 版対応（SPEC_32 の 4）の後にする。

## 2. 方式

| アーキテクチャ | 方式 | llama.cpp の変換を戻す処理 |
| :-- | :-- | :-- |
| Mistral（`llama`） | 既存（コピーなし、Q / K の行の並べ替えを戻す） | 追加なし。config の `MistralForCausalLM` を受け付ける |
| `gemma3` | コピーなし | 名前: `ffn_norm` → `pre_feedforward_layernorm`、`post_attention_norm`、`post_ffw_norm`。ノルムは `1 + w` で保存されているので、読み込み時に 1 を引く（manifest の `"shift": -1`）。埋め込みは未使用（OOV）の行が削られているので、config の `vocab_size` を合わせる。`Gemma3ForConditionalGeneration` の config（`text_config`）も受け付ける |
| `qwen35moe` | Qwen4 と同じ書き出し（`gguf_qwen4.import_qwen4` を共通化。hyper-connection・indexer・n-gram 表はあるときだけ） | ノルム `1 + w`、`A_log` = `-exp`、V ヘッドの tiled 順を grouped 順へ。`attn_qkv` / `attn_gate`、`ssm_beta` / `ssm_alpha` は別テンソル（量子化形式が違ってよい）。MTP 層（`nextn_predict_layers`）は取り込まない |

`ssm_out` の入力列（V チャネル）は tiled 順で保存されている。量子化ブロックが V ヘッド 1 つに収まる場合は、ブロック単位で grouped 順へ戻す。ブロックが V ヘッドをまたぐ場合（Q4_K: 256 > dv = 128）は、重みをそのまま保存して config に `lzllm_out_proj_vtiled` を書く。エンジンは `out_proj` の前に活性値を `[g, j, d] → [j, g, d]` と並べ替える（重みに損失はない）。`LZLLM_GGUF_OUT_TILED=1` で、取り込み時に常にこちらの方式を使う（テスト用）。

## 3. 不変条件

* 量子化ブロックはファイルのまま（量子化をやり直さない）。
* 既存のアーキテクチャ（llama、qwen2 / qwen3 / qwen3moe、qwen4exp）の取り込み結果は変わらない。
* `lzllm_out_proj_vtiled` がない config では、エンジンの計算は変わらない。

## 4. 検証と結果（2026-12-06）

| 検証 | 結果 |
| :-- | :-- |
| `tests/test_gguf_qwen3.py`（llama.cpp で変換した小さいランダムなモデル、bf16 / q8_0） | qwen2 / qwen3 / qwen3_moe / mistral / gemma3 / qwen3_5_moe すべて all passed。mistral・gemma3 は bf16 の全テンソル・prefill の logits が HF と完全一致、greedy 16/16。qwen3_5_moe は bf16 の全テンソルが一致（最大相対誤差 1.4e-7）、greedy 16/16。q8_0 は 6 トークン目で分かれたが、HF 自身の logit が同点（差 0）の位置で、テストはこれを同点として報告する。`out_proj` を tiled のまま取り込んでも結果は同じ |
| `tests/test_gguf_vs_hf.py`（Llama-3.2-1B Q4_K_M） | all passed（回帰なし） |
| `tests/test_qwen35.py` | all passed |
| `tests/test_gguf_qwen4.py` | q8_0 の greedy が 3/16 で FAIL。変更前のコード（`git stash`）でも同じなので今回の回帰ではない（未調査、bf16 は 16/16） |
| Mistral-7B-Instruct-v0.3 Q4_K_M（bartowski） | prefill 2150 Tok/s、decode 45.6 Tok/s。応答（東京、391、Fibonacci）は正しい |
| Gemma 3 12B it Q4_K_M（bartowski） | prefill 1566 Tok/s、decode 16.6 Tok/s。応答は正しい |
| Qwen3.5-35B-A3B Q4_K_M（bartowski、20.8 GiB、`ssm_out` は tiled のまま） | 応答は正しい。既定の順（RX 7900 XTX に全 40 層）で prefill 243 Tok/s、decode 20.0 Tok/s（§5 の修正前は R9700 で 60 / 12.6 Tok/s、RX 7900 XTX では VRAM 不足） |

## 5. 修正: experts の形式が gate_up と down で違うとき（2026-12-06）

症状: Qwen3.5-35B-A3B Q4_K_M を RX 7900 XTX から埋めると VRAM 不足。配置の見積もり（19.87 GiB）は実際の確保（19.40 GiB）より大きかったが、PyTorch が確保済みで未使用の領域が 0.87 GiB あり、上限（20.39 GiB）を超えた。

原因: Q4_K_M の experts は gate_up が Q4_K、down が Q6_K。experts をまとめる条件が「全 experts で形式が 1 種類」だったため、まとめずに expert ごとに VRAM に置いていた（1 層 512 個、計 2 万個の小さな確保）。これがアロケータの断片になり、decode も expert ごとの GEMV になっていた。

修正: `qwen35.can_stack`（`moe.py` も共通）。k-quant は gate_up と down それぞれで形式が 1 種類ならまとめる（`grouped_gemv` は形式をまとめたテンソルごとに持つ）。ZN4 / EH の条件は変わらない。`LZLLM_KQ_GROUPED=0` で従来どおり expert ごと。

| 検証 | 結果 |
| :-- | :-- |
| RX 7900 XTX から埋めた読み込み | 確保 19.17 GiB、確保済みで未使用の領域 0.02 GiB（修正前 0.87）。prefill の後も上限内 |
| `tests/test_grouped_gemv.py`、`tests/test_qwen35.py`、`tests/test_arch_vs_hf.py`、`tests/test_gguf_qwen3.py`（qwen3_moe、qwen3_5_moe） | all passed |
| `lzllm bench --ctx 4096`（既定の順） | Qwen3.5-35B-A3B Q4_K_M: prefill 243 Tok/s、decode 20.0 Tok/s。Qwen3-30B-A3B IQ4_XS: 384 / 19.8 Tok/s（修正前 368 / 18.3） |

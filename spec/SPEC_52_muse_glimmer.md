# 仕様 #52: Muse-Glimmer 1.5（`MuseGlimmerForConditionalGeneration`）のテキストモデル

対象: `lzllm/model.py`、`lzllm/compress.py`、`lzllm/engine.py`、`tests/test_arch_vs_hf.py`

## 1. 目的と範囲

`meta-models/Muse-Glimmer-1.5-30B`（transformers 5.15 以降の `muse_glimmer`、Apache-2.0）を、HF の BF16 チェックポイントから `compress` して動かす。

* **対象はテキストモデルだけ。** vision tower・vision adapter・vision projection は Gemma 3 の multimodal と同じく `_src/` に残す。`lzllm export` 用で、エンジンは読み込まない。画像の入力は SPEC_32 §2 の 7 番に含め、ここでは扱わない。
* **大きさ:** テキスト部分は約 27.9 B パラメータで、BF16 で 55.8 GB。ZN4-RS / EH v2 で約 37〜40 GB になり、R9700 32 GB + 7900 XTX 24 GB に収まる見込み。

## 2. 構造（HF の `modeling_muse_glimmer.py`、テキスト部分）

Gemma 3 に近い dense のデコーダー（52 層、hidden 6656、32 heads / 2 KV heads、head_dim 128、SwiGLU の中間 19968）。Gemma 3 と違う点:

| 項目 | Muse-Glimmer | 実装 |
| :-- | :-- | :-- |
| 埋め込み | 引いた直後に重みなしの RMSNorm（`x * pow(mean(x²) + eps, -0.5)`、fp32 → bf16）。√hidden 倍はしない | `embed_scale` |
| 層の norm | Gemma 3 と同じ `(1 + w)` の RMSNorm を 4 つ（前後のサンドイッチ）。attention / MLP の**後**の 2 つは eps が `post_norm_eps`（1e-8） | `gemma_norm`、eps を分ける |
| QK norm | 重みなしの RMSNorm（`pow(-0.5)` の形、head ごと）。そのあと q だけ `qk_scale_factor`（3.87）倍（bf16） | `forward_muse` |
| attention のスケール | `head_dim ** -0.5` | `attn_scale` |
| attention の出力 | `o_proj(attn * sigmoid(gate_proj(h)))`。`self_attn.gate_proj` は q_proj と同じ形の線形層 | `LAYER_KEYS["agate"]`（任意の鍵） |
| 位置 | sliding 層（窓 2048）は RoPE（θ 5e5、default）、full 層は NoPE（`layer_rope_theta[i] == 0`） | `rope_layers`、`windows` |
| 活性化 | SiLU | `Config.act` |
| 最後の norm | 重み付きだが `(1 + w)` ではなく `w`。`pow(-0.5)` の形で、重みは fp32 で掛ける | `final_norm` |
| logits | `lm_head(h) * output_multiplier`（0.196）→ `/ 20` → `tanh` → `* 20`、すべて bf16 | `logits_out` |
| 埋め込みの共有 | なし（`lm_head.weight` がある） | — |

* **丸めの順番も HF と同じにする。** HF が `pow(ms, -0.5)` を使う 3 か所（埋め込み・QK・最後の norm）は `pow`、`rsqrt` を使う 4 つの層 norm は `rsqrt` で書く。PyTorch は指数 -0.5 の `pow` を `rsqrt` で計算するので、今の版では bit は同じになる（2026-12-21 に確認）。それでも HF に合わせておく。最後の norm の重みは fp32 で掛けてから丸める。bf16 に丸めてから掛けると logits がずれる（テストで確認）。
* **マスク:** attention のマスクの作り方（sliding の窓、prefill の causal）は、HF の sdpa 経路に合わせた Gemma 3 のもの（`forward_gemma3`）を使い回す。

## 3. チェックポイントの名前

* `model.language_model.*` → `model.*`
* `lm_head.*` はそのまま
* `model.vision_tower.*`・`model.vision_adapter.*`・`model.vision_projection.*` → `_src/`（読み込まない）
* 層の鍵は既存のものに `self_attn.gate_proj` が増える。これを任意の鍵（`agate`）にして、ほかのモデルでは読み込まない。

## 4. 経路

* **パリティ経路（`LZLLM_FUSED_OPS=0 LZLLM_FUSED_MAX_M=0`）:** 隠れ状態と prefill の logits が HF と bit 一致する。greedy decode も HF の generate と一致する。
* **既定の経路:** 層の計算は fused の Triton のカーネル（`qkv_rope` など）を使わない。QK norm に重みがなく q を 3.87 倍し、NoPE 層もあるためで、`fusable()` は False を返す。線形層は既定どおり圧縮したまま計算する（`FUSED_MAX_M`）。そのため 1 つの KV スロットで交代に decode する（batched decode は fused 層が前提、SPEC_48）。fused の層は速度を測ってから別に検討する。
* **チャットテンプレート:** `chat_template.jinja`（`strftime_now`、`raise_exception`、`reasoning_effort`）を Rust のテンプレート（`chat.rs`）で描画する。`lzllm check-template` で transformers と一致することを確かめる。
* **EOS:** `generation_config.json` の `[200001, 200008]`。

## 5. 不変条件

* 圧縮は可逆: `lzllm export --check` で元の safetensors の SHA-256 と一致する（vision の重みも `_src/` から戻る）。
* ほかのアーキテクチャの経路は変えない（`agate` がなければ読み込まない。Gemma 3 の norm の eps もそのまま）。

## 6. 検証

| 検証 | 基準 |
| :-- | :-- |
| `tests/test_arch_vs_hf.py muse_glimmer`（小さい乱数のモデル、窓 16 に対して 40 トークン、sliding / full と NoPE を両方含む、vision 付き） | none / speed / capacity で、層ごとの隠れ状態・prefill の logits が bit 一致。greedy 16 トークンが HF の generate と一致 |
| `tests/test_arch_vs_hf.py`（全アーキテクチャ） | 今までどおり通る |
| 実モデル（`compress` → `lzllm run`） | 圧縮率、2 GPU への配置、意味の通る応答、decode の Tok/s |
| 実モデルの prefill logits を HF と比べる（同じ GPU、メモリが足りれば） | 一致、または差の大きさを記録 |
| `lzllm check-template Muse-Glimmer…` | 通る |
| `lzllm export --check`（実モデル） | SHA-256 が一致 |

## 7. 結果（2026-12-21）

| 検証 | 結果 |
| :-- | :-- |
| `tests/test_arch_vs_hf.py muse_glimmer` | none / speed / capacity とも、隠れ状態・prefill の logits が bit 一致し、greedy 16/16 が一致。全 14 構成も all passed |
| テストが違いを見分けるか（わざと崩す） | 最後の norm の重みを bf16 に丸めてから掛けると logits が不一致（最大 1.95e-3）。後ろの norm の eps を `rms_norm_eps` にすると隠れ状態が 19% しか一致しない。`pow` を `rsqrt` にしても bit は同じ（§2） |
| `tests/test_muse_glimmer_real.py`（実際の重み、最初の 4 層 = sliding 3 + full NoPE 1、README の 2600 トークン > 窓 2048） | speed / capacity とも、隠れ状態・prefill の logits が bit 一致し、greedy 16/16 が一致。この 4 層の圧縮率: speed 1.332×、capacity 1.447× |
| 同じテストを 1024 トークンずつ prefill した場合 | 隠れ状態の一致は 49.7%、logits の最大差 0.125 だが、argmax と greedy 16/16 は一致。GEMM（M = 1024 と 2600）と attention の形が HF の 1 回の forward と違うためで、モデルの計算の違いではない。そのためテストは 1 回の forward で prefill する |
| `lzllm check-template --dir`（tokenizer と chat_template） | 10/10 の場合で一致、detokenizer も一致 |
| `lzllm compress --policy speed`（全体、670 秒） | 1.309×、42.36 GiB（このうちエンジンがロードするテキストの重みは 38.94 GiB。vision は `_src/` に raw で保存） |
| `lzllm plan --ctx 8192` | cuda:1（7900 XTX）に 25 層 + 埋め込みで 20.2 / 20.4 GiB、cuda:0（R9700）に 27 層 + head で 21.6 / 27.1 GiB。VRAM に収まる（KV 0.41 GiB） |
| `lzllm run`（`temperature 0`、`reasoning_effort: "low"`、「日本の首都はどこですか？一文で答えてください。」） | 推論のあと「日本の首都は東京です。」。prefill 165 トークン 657 tok/s、decode 15.2 tok/s、eos で止まる |
| `lzllm bench --ctx 16384 --at 8192` | prefill 401 トークン 886 tok/s、decode 16.3 tok/s（61.5 ms/トークン）。文脈位置 8192 では 14.4 tok/s。1 トークンごとに 38.94 GiB を読むので約 680 GB/s で、2 枚のメモリ帯域にほぼ届いている。fused の層を入れても伸びしろは小さい |
| `lzllm export --check` | 12 ファイルすべての SHA-256 が元と一致 |
| `lzllm check-template meta-models--Muse-Glimmer-1.5-30B-speed` | 10/10 一致 |

## 8. 残っていること

* **出力の表示:** 出力は harmony に似た形で、推論と答えが `<|start|>assistant to=self<|message|>…<|eom|><|start|>assistant to=user<|message|>…` に分かれて出る。detokenizer は special token を落とすので、TUI / `run` / API には ` to=self…assistant to=user…` が 1 続きの文字列として出る（gpt-oss の `analysis` / `final` も今は同じ）。また会話の履歴にも、この文字列がそのまま答えとして入る。推論と答えを分ける（TUI の表示、API の `reasoning_content`、Ollama の `message.thinking`）のは、gpt-oss と共通の別の仕様にする。
* **画像の入力**（SPEC_32 §2 の 7）。

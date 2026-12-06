# 仕様 #31: Qwen4-MoE の GGUF（llama.cpp の `qwen4exp`）を取り込む

対象: 新規 `lzllm/gguf_qwen4.py`、`lzllm/gguf.py`（`import_gguf` の分岐）、`lzllm/qwen4.py`（n-gram の表を GGUF から引く）、`lzllm/serve.py`（進捗）、`tests/test_gguf_qwen4.py`

## 1. 目的
`ggml-org/Qwen4-35B-A3B-GGUF`（Q4_K_M、約 30.6 GiB、3 分割）を `lzllm import-gguf` で取り込み、Engine4 で実モデルの動作確認をする（BF16 の 114 GB をダウンロードせずに済ませる）。重みは非可逆（量子化済み）。

## 2. 変換の逆操作（llama.cpp `conversion/qwen4exp.py` + Qwen3.5 / Qwen3-Next の変換）
| GGUF 側 | 戻し方 |
| :-- | :-- |
| 零中心 RMSNorm の `1 + w`（`linear_attn.norm` 以外、PLE / indexer の norm を含む） | `w = g - 1` |
| `ssm_a = -exp(A_log)` | `A_log = log(-a)` |
| 線形 attention の V head を tiled 順に並べ替え（qkv の V、z、b / a、A_log、dt_bias、conv1d の V、out_proj の入力列） | grouped 順に戻す（量子化行列は行単位、out_proj は V head がブロック境界にそろうときだけブロック単位） |
| `attn_qkv_gate` = qkv \| z、`ssm_beta_alpha` = b \| a、`hc_*_down_inject` = down \| inject | 行で分割 |
| `indexer.q_proj` / `k_proj`、`ffn_*_exps`（3 次元） | `index_qk_proj` に連結、expert ごとの `gate_up_proj` / `down_proj` |
| conv1d の squeeze | `[C, 1, K]` |

量子化ブロックはそのまま（行の切り出し・並べ替え・連結は無損失）。モデルディレクトリには HF 名の safetensors（q4_k / q5_k / q6_k / q8_0 と raw）を書く。

## 3. n-gram の表
`per_layer_token_embd`（IQ4_NL、128 × 1.6 億行、約 10 GB）はコピーしない。manifest の `ple_gguf` に .gguf のファイル・オフセット・行数と、メタデータの定数（multipliers / offsets / sizes / eos）を記録し、`NgramTable` が mmap して使う行だけ CPU で bf16 に戻す（IQ4_NL / Q8_0 / F32 / F16 / BF16）。

## 4. 不変条件・エッジケース
* 分割 GGUF は全ファイルがそろっていないとエラー。途中で失敗したら出力ディレクトリを消す。既存のディレクトリには書かない。
* 設定とトークナイザーは HF リポジトリ（`config.json`、`tokenizer-compat/`）から取る。
* 既存の llama 系の取り込みは変えない。

## 5. 検証
| 検証 | 基準 |
| :-- | :-- |
| `tests/test_gguf_qwen4.py`（小さいランダムなモデルを llama.cpp の `convert_hf_to_gguf.py` で bf16 / q8_0 に変換して取り込む） | 全テンソルが HF と一致（bf16 は行列が完全一致、norm は丸め内。q8_0 は量子化誤差内）、logits の top-1 と greedy の先頭が HF と同じ |
| 実モデル（Q4_K_M） | `lzllm run` で意味のある応答、tok/s を記録 |

## 6. 結果
| 検証 | 結果 |
| :-- | :-- |
| `tests/test_gguf_qwen4.py`（llama.cpp 8f50b1d の変換） | bf16: 163 テンソルが HF と完全一致、logits の差 1.1e-3・top-1 一致、greedy 16/16。q8_0: 重みの差は最大 5.7e-3（量子化誤差）、同じ（量子化済みの）重みの HF と logits の差 2.2e-3・top-1 一致、greedy 16/16。all passed |
| 実モデル（ggml-org/Qwen4-35B-A3B-GGUF Q4_K_M、取り込み後 20 GiB + n-gram の表は .gguf から） | VRAM に収まる、読み込み 30 秒。「日本の首都は東京です。」、Fibonacci の Python コードも正しい。デコード 6.4 Tok/s（160 トークン、最初の実行はカーネルのコンパイルを含む）。`lzllm bench --ctx 4096 --gpus 0,1`（ゲーム終了後、R9700 に全 40 層）: prefill 401 トークン 64 Tok/s、decode 8.2 Tok/s。GPU の指定なし（RX 7900 XTX から詰める）では読み込み中に VRAM 不足（見積もりが実際より小さい）。どちらも未対応 |

q8_0 は元の bf16 の HF とは比べない（ランダムな小さいモデルは logits の差が小さく、量子化誤差で 1 位が入れ替わる）。取り込んだ重みを戻した HF と比べる。

## 7. decode の高速化（2026-12-06）

測定（cProfile と torch.profiler）では、decode は GPU の計算ではなくカーネルの起動回数で律速されていた（1 トークンで約 3,700 回）。

| 変更 | kill switch | decode |
| :-- | :-- | ---: |
| 変更前 | | 7.3 Tok/s |
| k-quant の MoE experts を grouped GEMV（`kquant.grouped_gemv`、expert を行方向に連結、選んだ 8 個を 1 回の起動で計算。expert ごとの GEMV と bit 一致） | `LZLLM_KQ_GROUPED=0` | 約 10.9 Tok/s |
| hyper-connection を Triton カーネル 4 本に（`kernels/hc.py`: group RMSNorm、down/inject の後の活性化、sigmoid·積·平均、注入）+ down と inject の行列を 1 つに連結 | `LZLLM_FUSED_OPS=0` | **13.8 Tok/s** |

`lzllm bench --ctx 4096 --gpus 0,1`、R9700。prefill は 59〜64 Tok/s で変わらず。`LZLLM_FUSED_OPS=1` では hc の RMS の和の順番が PyTorch と違うので、隠れ状態は丸めの範囲で HF と違う（`tests/test_qwen4.py` で最大 4.5e-3、greedy は raw で 24/24 一致）。`LZLLM_FUSED_OPS=0` の HF 経路は今までどおり bit 一致。`tests/test_kquant.py`、`tests/test_grouped_gemv.py` も通る。

残り: 1 トークンあたりの Triton の起動（約 880 回、Python 側のオーバーヘッドが 1 回 約 50 µs）。HIP Graphs は ROCm 7.2 の不具合で使えないため、さらに速くするには DeltaNet 層などの融合が必要。

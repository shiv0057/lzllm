# 仕様 #37: gfx12 での DeltaNet の三角求解を逆行列で置き換える

対象: `lzllm/qwen35.py`（`_solve_unit_lower`、`_unit_lower_inverse`、`_use_inverse`）。Qwen3.5-MoE / Qwen4-MoE の prefill。

## 1. 問題

DeltaNet の chunk 計算（`delta_rule_chunk`）は、chunk（64）ごとの下三角（対角 1）の方程式を `torch.linalg.solve_triangular` で解く（HF と同じ呼び出し）。ROCm 7.2 の rocBLAS の trsm は、R9700（gfx1201）では遅い。

| GPU | `solve_triangular` [32, 7, 64, 64] × [.., 64, 128] |
| :-- | --: |
| R9700（gfx1201） | 81.8 ms |
| RX 7900 XTX（gfx1100） | 0.3 ms |

Qwen3.5-35B-A3B を R9700 で prefill（401 トークン）すると、6.8 秒のうち 4.6 秒がこの呼び出しだった。

## 2. 方式

a = I + N（N は厳密な下三角で、N^64 = 0）の逆を倍々法で求める: a⁻¹ = (I − N)(I + N²)(I + N⁴)…(I + N³²)。行列積 10 回のあと b に掛ける。`unitriangular=True` と同じく、a の対角と上三角は読まない。

* 使う条件: `LZLLM_FUSED_OPS` が有効、ROCm、gfx12 の GPU、chunk が 2 のべき乗。
* `LZLLM_DN_INV=0` で常に trsm、`LZLLM_DN_INV=1` で全 GPU に使う。
* HF と一致させる経路（`LZLLM_FUSED_OPS=0`）は trsm のまま。

## 3. 不変条件

* trsm との差は fp32 の丸めの範囲（相対 3e-7）。
* gfx1100 と CUDA は変わらない。

## 4. 結果（2026-12-06）

| 検証 | 結果 |
| :-- | :-- |
| 単体（R9700、[32, 7, 64, 64]、上三角にも値のある行列） | 1.25 ms（trsm 81.8 ms）、最大相対差 3.2e-7 |
| `tests/test_qwen35.py 0`（既定、`LZLLM_DN_INV=1`） | all passed（HF と prefill の logits が一致、greedy 24/24） |
| Qwen3.5-35B-A3B Q4_K_M、`lzllm bench --ctx 4096 --gpus 0`（R9700） | prefill 62 → 200 Tok/s、decode 21.2 / 19.6 Tok/s（計測のばらつきの範囲と見ている） |
| 同 `--gpus 1,0`（RX 7900 XTX） | prefill 243 / 247 Tok/s（変わらず） |
| Qwen4-35B-A3B balanced（ZN4-RS / EH v2）、`--gpus 0,1`（R9700 から埋める） | prefill 87 → 618 Tok/s、decode 13.9 / 14.0 Tok/s |

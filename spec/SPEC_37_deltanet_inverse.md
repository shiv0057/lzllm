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

a = I + N（N は厳密な下三角）の逆をブロックごとに求め、b に掛ける（2026-12-20 に変更、§5）。

1. 16 × 16 の対角ブロックすべてを、HF の行の漸化式（前進代入: x = −N、行 i に x[i, :] @ x[:, :i] を足す）で同時に逆にする（15 回）。
2. ブロックを 2 つずつ合わせる（16 → 32 → 64）: [[A, 0], [C, B]]⁻¹ = [[A⁻¹, 0], [−B⁻¹ C A⁻¹, B⁻¹]]。
3. `delta_rule_chunk` では逆行列を 1 回だけ作り、2 つの右辺（v_beta と dk_beta）に掛ける。

`unitriangular=True` と同じく、a の対角と上三角は読まない。

* 使う条件: `LZLLM_FUSED_OPS` が有効、ROCm、gfx12 の GPU、chunk が 2 のべき乗。
* `LZLLM_DN_INV=0` で常に trsm、`LZLLM_DN_INV=1` で全 GPU に使う。
* HF と一致させる経路（`LZLLM_FUSED_OPS=0`）は trsm のまま。

## 3. 不変条件

* float64 の解との差は fp32 の丸めの範囲（相対 1e-6 以下）。似た key・遅い減衰（N の累乗が大きくなる場合）でも同じ。
* gfx1100 と CUDA は変わらない。

## 4. 結果（2026-12-06）

| 検証 | 結果 |
| :-- | :-- |
| 単体（R9700、[32, 7, 64, 64]、上三角にも値のある行列） | 1.25 ms（trsm 81.8 ms）、最大相対差 3.2e-7 |
| `tests/test_qwen35.py 0`（既定、`LZLLM_DN_INV=1`） | all passed（HF と prefill の logits が一致、greedy 24/24） |
| Qwen3.5-35B-A3B Q4_K_M、`lzllm bench --ctx 4096 --gpus 0`（R9700） | prefill 62 → 200 Tok/s、decode 21.2 / 19.6 Tok/s（計測のばらつきの範囲と見ている） |
| 同 `--gpus 1,0`（RX 7900 XTX） | prefill 243 / 247 Tok/s（変わらず） |
| Qwen4-35B-A3B balanced（ZN4-RS / EH v2）、`--gpus 0,1`（R9700 から埋める） | prefill 87 → 618 Tok/s、decode 13.9 / 14.0 Tok/s |

## 5. 倍々法の数値の破綻と置き換え（2026-12-20）

**症状**: Qwen4-35B-A3B balanced を既定の配置（R9700 から埋める）で読み込み、約 250 トークン以上のプロンプトを prefill すると、logits がすべて NaN になった。温度 0 では token 0（`!`）が続くだけだが、温度 > 0 では `torch.multinomial` の device-side assert で HSA のキューが止まり、daemon ごと落ちた（`HSA_STATUS_ERROR_EXCEPTION ... code: 0x1016`、SIGABRT）。`LZLLM_DN_INV=0` か `LZLLM_FUSED_OPS=0` で直った。

**原因**: 倍々法の積 (I − N)(I + N²)…(I + N³²) は、正確な算術では a⁻¹ と等しい。しかし、似た key が続き減衰が遅い（pair ≈ 1）実際の文章では、N の累乗の要素が組合せの数で大きくなる（~1e17）。一方 a⁻¹ の要素は O(1) にとどまるので、fp32 の打ち消しで相対誤差が 1e9〜1e10 になった。乱数の key で速く減衰する §4 の単体試験では、この誤差が出なかった。

| 64 × 64 の系 | 倍々法 | trsm | ブロック（新） |
| :-- | --: | --: | --: |
| 乱数の key、速い減衰 | 1.8e-9 | 2.0e-9 | 4.2e-9 |
| 似た key、減衰 0.9 | 1.6e9 | 3.2e-7 | 4.2e-7 |
| 似た key、減衰 1.0 | 3.4e10 | 3.2e-7 | 5.4e-7 |

（float64 の解との相対誤差の最大、CPU。）

**速度**（[32, 7, 64, 64] × [.., 64, 128]）:

| GPU | trsm | 倍々法（旧） | ブロック（新） | ブロック、右辺 2 つ |
| :-- | --: | --: | --: | --: |
| R9700 | 84.5 ms | 0.78 ms | 1.16 ms | 1.23 ms |

旧版は右辺ごとに逆行列を作っていた（0.78 × 2 = 1.56 ms）。新版は逆行列を 1 回作って 2 つの右辺に掛けるので（1.23 ms）、少し速くなった。

**あわせて**: NaN / inf の logits で daemon が落ちないようにした。`Engine.sample` と `spec.verify` は multinomial に渡す前に確率を整え（device assert を起こさない）、logits が有限かどうかを同じ host への取り出しで確かめ、`spec.NonFiniteLogits` でその要求だけを失敗させる。TUI は daemon が途中で落ちたとき、engine の log を消さずに残し、場所を表示する。

**検証**: `tests/test_dn_inverse.py`（新規。旧版では 5 件失敗し、delta rule が NaN になる）、`tests/test_spec.py` の NaN / inf の項目、Qwen4-35B-A3B の 256〜7000 トークンの prefill で logits が有限（argmax は trsm の経路と一致）、温度 0.7 の daemon で 1500〜7000 トークンと続きの会話が完走。

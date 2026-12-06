# 仕様 #35: GGUF の Q2_K / Q3_K / IQ4_XS

対象: `lzllm/kernels/kquant.py`（`_deq`、`_iq4nl`）、`lzllm/gguf.py`（`TYPES`、`KQUANT`）、`tests/test_kquant.py`。計画: SPEC_32 の 1。

## 1. 目的と範囲

llama.cpp の `Q2_K` / `Q3_K_*`（Q2_K と Q3_K のブロックを含む）/ `IQ4_XS` のファイルを、既存の k-quant と同じ経路（ブロックをそのまま VRAM に置き、カーネルの中で展開）で動かす。GEMV、融合 GEMM（`matmul_large`）、展開（decode / rows）、MoE の grouped GEMV がすべて同じ `_deq` を使うので、追加は `_deq` の 3 つの分岐だけ。

## 2. ブロックの形式（ggml の `dequantize_row_*` と同じ）

| 型 | バイト / 256 要素 | 並び | 要素 e の値 |
| :-- | --: | :-- | :-- |
| `q2_k` | 84 | scales[16]（下位 4 bit = scale、上位 4 bit = min）、qs[64]、d f16、dmin f16 | h = e/128、j = e%128/32、s = e%32/16、l = e%16: q = (qs[32h+16s+l] >> 2j) & 3、sc = scales[8h+2j+s]、w = d·(sc&15)·q − dmin·(sc>>4) |
| `q3_k` | 110 | hmask[32]、qs[64]、scales[12]（16 個の 6 bit、32 を引く）、d f16 | q は q2_k と同じ、上位ビット = (hmask[16s+l] >> (4h+j)) & 1（0 なら 4 を引く）、scale i: 下位 4 bit = (scales[i%8] >> 4·(i/8)) & 15、上位 2 bit = (scales[8+i%4] >> 2·(i/4)) & 3 |
| `iq4_xs` | 136 | d f16、scales_h u16、scales_l[4]、qs[128] | b = e/32、l = e%32: ls = ((scales_l[b/2] >> 4(b%2)) & 15) | ((scales_h >> 2b) & 3) << 4、idx = qs[16b + l%16] の下位（l<16）/ 上位の nibble、w = d·(ls−32)·kvalues_iq4nl[idx] |

`kvalues_iq4nl` の 16 値はビットで選ぶ `tl.where` の木で作る（テーブルの読み込みを追加しない）。

## 3. 不変条件

* 展開した値は llama.cpp の参照（`gguf.quants.dequantize`）を BF16 に丸めたものと完全一致。GEMV / GEMM は fp32 の参照と丸めの範囲で一致。
* 既存の形式（Q4_K / Q5_K / Q6_K / Q8_0）の結果は変わらない。
* grouped GEMV は expert ごとの GEMV と bit 一致。

## 4. 検証

| 検証 | 基準 |
| :-- | :-- |
| `tests/test_kquant.py`（両 GPU） | 7 形式すべてで decode が参照と一致、rows、GEMV（M=1、3）・`matmul_large` の誤差 1% 未満 |
| grouped GEMV（7 形式） | expert ごとの GEMV と bit 一致 |
| 実モデル bartowski/Qwen_Qwen3-30B-A3B-GGUF の `IQ4_XS`、`Q2_K` | 応答と `lzllm bench` |

## 5. 結果（2026-12-06）

| 検証 | 結果 |
| :-- | :-- |
| `tests/test_kquant.py`（R9700、RX 7900 XTX） | 両方 all passed。新しい 3 形式は decode が参照と完全一致、GEMV / GEMM の誤差 0.15〜0.34% |
| grouped GEMV | 7 形式すべてで expert ごとの GEMV と bit 一致 |
| Qwen3-30B-A3B `IQ4_XS`（15.3 GiB、iq4_xs 193 個 + q5_k / q8_0 / q6_k） | RX 7900 XTX に全層。prefill 368 Tok/s、decode 18.3 Tok/s。「日本の首都は東京です。」「391」、Fibonacci のコードも正しい |
| Qwen3-30B-A3B `Q2_K`（10.2 GiB、q2_k 169 個 + q3_k 24 個 + q4_k / q5_k / q6_k / q8_0） | prefill 353 Tok/s、decode 11.5 Tok/s。応答は同じく正しい |

Q2_K の decode が IQ4_XS より遅い理由は未調査（展開の命令数が多いことが候補）。速度の調整は未着手。

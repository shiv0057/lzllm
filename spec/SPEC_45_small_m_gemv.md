# 仕様 #45: 2〜16 token の fused GEMV

対象: `lzllm/kernels/zn4.py`（`matmul` の M = 2〜16 の経路）、`lzllm/kernels/tuning.py`（M ごとの設定）、`lzllm/qlinear.py`（`FUSED_MAX_M` の既定）、`tests/test_zn4_tiled.py`、`tests/bench_zn4_mm.py`。計画: SPEC_42 §2.2（段階 A の最後）。

## 1. 目的と範囲

先読み（speculative decoding）の検証と、複数の系列のまとめ処理（SPEC_42 §2.3、§2.4）は、2〜16 token を 1 回の forward で流す。重みを 1 回読むだけなら、時間は 1 token とほぼ同じで済むはず。ところが Qwen3-8B `ZN4-RS`（RX 7900 XTX）では T = 2〜8 の forward が T = 1 の約 2.1 倍かかる（SPEC_42 §1.3）。

層ごとに測ると（実重み、4 層を回してキャッシュに載らないようにする、GPU の時間）:

| 層 [N × K] | GPU | M = 1 | M = 2 | M = 8 | M = 16 |
| :-- | :-- | --: | --: | --: | --: |
| q_proj [4096 × 4096] | R9700 | 91.9 | 53.2 | 56.7 | 56.8 us |
| gate_proj [12288 × 4096] | R9700 | 123.9 | 136.6 | 142.6 | 140.8 us |
| down_proj [4096 × 12288] | R9700 | 124.4 | 150.7 | 153.7 | 160.8 us |
| q_proj | RX 7900 XTX | 23.7 | 62.4 | 92.0 | 58.4 us |
| gate_proj | RX 7900 XTX | 98.8 | 191.6 | 187.6 | 111.1 us |
| down_proj | RX 7900 XTX | 111.3 | 196.8 | 209.5 | 186.0 us |

M = 2〜8 は `tl.dot` の経路（MODE 2、行を 16 にそろえる）、M = 16 は prefill の経路（`matmul_large`）。RX 7900 XTX の M = 2〜8 が M = 1 の約 2 倍かかっている。

目標: M ≤ 8 で M = 1 の 1.2 倍以内、M = 16 で 1.5 倍以内（両 GPU、ZN4-RS）。

範囲外: EH v2（同じ考え方で後から）、grouped GEMV（MoE の expert、M = 1 のまま）、GGUF。

## 2. 方針

候補は 2 つ。M ごと・GPU ごとに速い方を選ぶ（§4 の計測で決める）。

1. **ベクトルの経路（MODE 1）を M 行に広げる**: 復号した重みの tile（[BN, 256]）を、M 行の activation の各行に掛けて行ごとに和を取る。M = 1 と同じループ・同じ和の順序なので、**各行の結果は M によらず M = 1 と bit 単位で同じ**（batch invariance）。積和の数は M 倍になるが、復号の負荷は同じ。
2. **`tl.dot` の経路（MODE 2）の設定を見直す**: RX 7900 XTX で BN / BK / warp を探し直す。行の結果は M = 1 と bit 単位では一致しない（和の順序が違う）。

batch invariance は、先読みの有無やまとめる相手によらず同じ token 列を出すための条件（SPEC_42 §2.2）。速さが近ければ 1 を選ぶ。

## 3. 不変条件

* parity の経路（`LZLLM_FUSED_MAX_M=0`）は変えない。
* （1 を選ぶ M があれば）`matmul(x[M行])` の各行が `matmul(x[その行])` と bit 単位で同じ。結果は 2 を選んだので、この条件はない（§5.2）。
* `LZLLM_FUSED_MAX_M` の意味（これ以下の M を fused GEMV で計算する）は変えない。既定は 8 から 16 に上げた（§5）。GGUF の k-quant は今の閾値 8 のまま（保守のみ、SPEC_32 §0）。

## 4. 検証

* `tests/test_zn4_tiled.py` / `tests/test_kernels.py` / `lzllm selftest`: M = 1〜16 で fp32 の dense との差（1 の経路を選んだ M では、各行が M = 1 と bit 単位で同じかも）。
* 速度: 実重み（Qwen3-8B の q / gate / down）で、M = 1、2、4、8、16 の GPU の時間を両 GPU で。`multitok.py` と同じ方法で forward(T) の時間。

## 5. 結果と決めたこと（2026-12-09）

### 5.1 設定の探索（実重み、GPU の時間）

MODE 1（ベクトル、MP = M）と MODE 2（`tl.dot`、MP = 16）を、BN 8〜64、BK 256〜1024、warp 4 / 8 で探した。

| 層 | GPU | M = 1 | M = 2 | M = 4 | M = 8 | M = 16 |
| :-- | :-- | --: | --: | --: | --: | --: |
| q_proj | RX 7900 XTX | 24.3 | 38.5（1） | 47.6（2） | 50.1（2） | 55.4（2） |
| gate_proj | RX 7900 XTX | 93.3 | 100.9（1） | 107.2（1） | 130.8（2） | 137.7（2） |
| down_proj | RX 7900 XTX | 105.9 | 129.3（1） | 139.3（2） | 142.7（2） | 157.5（2） |
| q_proj | R9700 | 44.5 | 48.2（2） | 46.7（2） | 47.5（2） | 72.5（2） |
| gate_proj | R9700 | 124.0 | 128.7（2） | 129.4（2） | 131.2（2） | 135.7（2） |
| down_proj | R9700 | 124.3 | 134.3（2） | 135.2（2） | 136.6（2） | 139.6（2） |

us、括弧は速かった MODE。MODE 1 は積和が M 倍になり、M ≥ 4 では MODE 2 に負ける（M = 16 で 3〜4 倍）。MODE 2 は M によらずほぼ一定で、RX 7900 XTX では BN 16 / BK 256 / 4 warp、R9700 では BN 32 / BK 256 / 4 warp が速い。今の既定（32 / 512 / 8）は RX 7900 XTX で M = 1 の約 2 倍だった。

EH v2（Qwen3-8B capacity）の MODE 2 も M = 2〜16 でほぼ一定で、今の既定（BN 32、4 warp）が両 GPU で最速。M = 16 でも decode + GEMM より速い（gate_proj: 462 対 666 us、RX 7900 XTX）。

### 5.2 決めたこと

* MODE 2 を使い、`tuning.ARCH_DEFAULTS` に GPU の系統ごとの既定を足した（gfx1100: `zn4.dot` = (16, 256, 4)、gfx1201: (32, 256, 4)）。`tuning.json`（`lzllm tune`）と `LZLLM_TUNE_ZN4_DOT` が優先する。
* `LZLLM_FUSED_MAX_M` の既定を 16 に。ただし gfx1100 の ZN4-RS は 9〜16 token で prefill の kernel（`matmul_large`）の方が速いので、`zn4.dot_max_m` = 8 として今まで通りそちらを使う。
* **batch invariance はあきらめた**（この段階では）。それを満たす MODE 1 は M ≥ 4 で遅すぎる。先読みの検証（SPEC_42 §2.3）は「検証の forward が出す logits で受理を決める」と定義し、温度 0 の出力が先読みなしと bit 単位で同じになることは約束しない（分布は保つ）。必要になったら、M 行で同じ和の順序を取る kernel を別に作る。

### 5.3 forward(T) の時間（Qwen3-8B `ZN4-RS`、位置 512、ms）

| T | RX 7900 XTX 前 | 後 | R9700 前 | 後 |
| --: | --: | --: | --: | --: |
| 1 | 16.1 | 16.1 | 20.4 | 20.4 |
| 2 | 28.5 | **23.6** | 22.9 | **21.2** |
| 4 | 29.2 | **24.1** | 23.2 | **21.4** |
| 8 | 30.3 | **25.0** | 23.5 | **21.4** |
| 16 | 25.7 | 25.8 | 29.4 | **24.6** |

「前」は `FUSED_MAX_M=8` と前の `zn4.dot` の設定。R9700 は T = 2〜8 が T = 1 の 1.05 倍で目標に届いた。RX 7900 XTX は 1.5 倍で、目標（1.2 倍）には届かない。差の大部分は、`tl.dot` の MODE 2 で小さい行列（q_proj など）が M = 1 の約 2 倍かかること。gfx1100 の WMMA に合わせた kernel（復号した tile の並べ替えを減らす）は、先読みの段階（B）で受理の長さを見てから要否を決める。

### 5.4 検証

* `tests/test_kernels.py`、`tests/test_zn4_tiled.py`、`lzllm selftest` に M = 16 を足した（fp32 の dense との差が BF16 の GEMM の 2 倍以内、row-major と tiled で同じ結果）。

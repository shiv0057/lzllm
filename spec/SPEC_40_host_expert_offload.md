# 仕様 #40: 圧縮した expert のホスト退避の高速化

対象: `lzllm/gpu.py`（ピン留めメモリ）、`lzllm/hostexperts.py`（新規）、`lzllm/kernels/eh.py` / `zn4.py`（grouped GEMV のスロット形式）、`lzllm/qwen35.py` / `lzllm/moe.py`（routed experts）、`lzllm/engine.py`（dense のピン留め）、`tests/test_host_experts.py`。計画: SPEC_32 の 1（第 2 段階）。

## 1. 目的と範囲

圧縮しても VRAM に入らない MoE では、一部の層の routed experts をホストのピン留めメモリに置く。今の decode は、選ばれた expert を 1 個ずつ、パーツごとの小さなコピー（EH で 1 行列あたり 7〜8 個）で GPU に送り、ホストとの同期を挟み、expert ごとに GEMV を起動している。grouped GEMV は使えない。

計測（Qwen4-35B-A3B balanced、`LZLLM_GPU_MEM_FRACTION=0.72` で 8 層を退避、R9700 + RX 7900 XTX、PCIe の H2D は両 GPU とも約 13 GiB/s）:

| 状態 | decode |
| :-- | :-- |
| 全部 VRAM | 12.4 Tok/s（80.9 ms/token） |
| 8 層を退避（今の方式） | 7.1 Tok/s（141.4 ms/token、退避した 1 層あたり約 7.5 ms 増） |
| 退避した 1 層の転送量の下限 | 8 expert × 約 4.1〜4.7 MiB ≈ 35 MiB → 約 2.6 ms |

もう一つの問題: ホストのメモリが約 2 倍要る。PyTorch の `pin_memory()` は確保を 2 のべき乗に切り上げる（1.14 GiB の層 → 2 GiB）。8 層の 9.1 GiB に対して物理 18.3G + スワップ 2G を使い、`MemoryMax` だけで制限した実行はスワップを使い切って systemd-oomd にデスクトップごと止められた（2026-12-07）。

目標:

* 退避した層の decode を、PCIe の帯域で決まる下限に近づける（1 層あたり約 7.5 ms → 約 3 ms）。
* ピン留めメモリを過不足なく確保する（退避した重みのバイト数 + 数 MiB）。
* 結果は今の方式・VRAM に置いた場合とビット単位で同じ。

範囲外: よく使う expert を VRAM に残すキャッシュ（後の改善、§7）、GGUF の k-quant の expert（今の方式のまま）。

## 2. ピン留めメモリ（`gpu.pinned(nbytes)`）

匿名の `mmap` で過不足なく確保し、`cudaHostRegister`（ROCm では hipHostRegister、flags = portable | mapped）でピン留めする。テンソルは `torch.frombuffer` で作り、バッファ（`mmap` のサブクラス）が解放されるときに登録を解除して unmap する。登録に失敗したら `pin_memory()` に戻る。dense の退避（`engine.py`）と expert の退避の両方がこれを使う。

## 3. スロット形式（ホストの expert の並べ方）

退避する 1 層の E 個の expert を、1 つのピン留めバッファ `[E, S]`（バイト）に並べる。

* 1 個の expert のスロット = gate_up のパーツ全部 + down のパーツ全部。各パーツの先頭は 256 B 境界。
* パーツの位置はすべてのスロットで同じ。長さが expert ごとに違うパーツ（EH の `bits`、ZN4 の `ecol` / `eexp`）は、その層の最大の長さで場所を取る（埋め草は 0）。
* パーツは expert 単体で符号化したときのまま（`rowstart` / `rowptr` は自分のパーツの先頭からの位置）。並べ直しは書き換えなしの複写だけ。
* 条件: gate_up がすべて同じ形式、down がすべて同じ形式（ZN4-RS または EH v2）。EH は `sbase` の有無（lane 長の形式）が全 expert で同じ。満たさない層は今の方式。

## 4. カーネル（grouped GEMV のスロット形式）

`eh.grouped_gemv` / `zn4.grouped_gemv` に `slot`（S バイト）を足す。`slot > 0` のとき、program (i, j) は expert `e = GI[j]` の行 `i*BN..` を計算し、すべてのパーツのポインタを `e * S / 要素サイズ` だけずらす（行番号は expert の中の位置のまま、EH の表もスロットの中）。行ごとの計算（ループ、加算の順番）は通常の起動と同じなので、結果は `matmul(x, W_e)` とビット単位で同じ。

使い方は 2 通り（どちらも同じカーネル）:

| 方式 | decode（T = 1） | 向く GPU |
| :-- | :-- | :-- |
| `zerocopy` | カーネルがホストのバッファを PCIe 越しに直接読む。`GI` = 並べ替えた top-k（GPU のまま、同期なし） | R9700: 13.2 GB/s（コピーと同じ） |
| `staged` | top-k をホストに読み（同期 1 回）、選ばれたスロットを GPU の作業領域 `[k, S]` へ 1 個 1 回でコピーし、`GI = 0..k-1` で計算 | RX 7900 XTX（直接読むと 6.9 GB/s と遅い） |

prefill（T > 1）: 使われた expert ごとにスロット 1 個を GPU にコピーし（1 回の転送）、その上のビューで今までどおりに計算する。

方式の選び方（`LZLLM_HOST_EXPERTS`）: `auto`（既定。読み込みの最後に、計算する GPU ごとに 2 方式を数回ずつ測って速い方）、`zerocopy`、`staged`、`loop`（今の方式。A/B と切り分け用）。

## 5. 不変条件

* 退避した層の出力は、どの方式でも VRAM の grouped GEMV / 今の方式とビット単位で同じ（decode・prefill とも）。
* 退避しないモデルの経路は変わらない。
* ホストの常駐メモリ ≈ 退避した重み + 埋め草（数 %）。2 のべき乗の切り上げはない。
* VRAM の作業領域は `STAGE_RESERVE`（256 MiB）の内側（k × S ≈ 40 MiB）。

## 6. 検証

| 検証 | 基準 |
| :-- | :-- |
| `tests/test_host_experts.py`: ランダムな EH / ZN4 の expert（Qwen4 の形と小さい形）。スロット形式の grouped GEMV（`zerocopy` / `staged`）と prefill 用のスロットのコピー | VRAM の `concat` + grouped GEMV、単体の `matmul` とビット単位で一致。両 GPU |
| `gpu.pinned` | 1.14 GiB の確保で RSS の増分 ≈ 1.14 GiB、解放で戻る、カーネルから読める |
| `LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0 tests/test_arch_vs_hf.py` | 変わらず通る |
| 実モデル: Qwen4-35B-A3B balanced、`LZLLM_GPU_MEM_FRACTION=0.72`（8 層退避）、`lzllm bench --ctx 4096`、`MemoryMax=20G MemorySwapMax=2G` | decode が今の 7.1 Tok/s から上がる。greedy の出力が `loop` と同じ。ホストの常駐メモリが約 9〜10 GiB |

## 7. この後の改善（別の仕様）

* よく使う expert を VRAM に残す（転送量そのものを減らす）。
* 層をまたいだ先読み（次の層の router は今の層の出力が必要なので、投機的な先読みになる）。

## 8. 結果（2026-12-08、R9700 + RX 7900 XTX、ROCm 7.2）

| 検証 | 結果 |
| :-- | :-- |
| `tests/test_host_experts.py`（EH / ZN4、小さい形と Qwen4 の形） | 両 GPU とも `zerocopy` / `staged` / prefill のスロットのコピーが VRAM の grouped GEMV・単体の matmul とビット単位で一致。`gpu.pinned` は 1.14 GiB で RSS +1178 MiB、解放で戻る |
| カーネルの既存テスト（selftest、test_kernels、test_zn4_tiled、test_ops、test_grouped_gemv） | 通過 |
| Qwen4-35B-A3B balanced、7 層退避、greedy 96 token | `auto` と `loop` で同一 |
| 1 層の expert（k = 8、スロット 4.14 MiB） | R9700: `zerocopy` 2.6 ms / `staged` 2.9 ms。RX 7900 XTX: `zerocopy` 5.7 ms / `staged` 3.2 ms（`auto` はそれぞれ前者・後者を選ぶ） |
| ホストの常駐メモリ（退避 8.1 GiB） | 8.0 GiB（新方式）、9.3 GiB（`loop`、確保の修正後）。修正前は物理 18.3G + スワップ 2G |
| `lzllm bench --ctx 4096`（`LZLLM_GPU_MEM_FRACTION=0.72`、8 層退避、計算は R9700）2 回ずつ交互 | 新方式 12.7 / 11.8 Tok/s、`loop` 10.9 / 9.9 Tok/s（全部 VRAM のとき 12.4 Tok/s）。prefill はどちらも約 600 Tok/s |

前回の計測（7.1 Tok/s）が遅かった主な原因は、ピン留めの 2 のべき乗の切り上げによるスワップだった。確保を直しただけで `loop` も 10 Tok/s 前後になり、スロット形式でさらに約 18 % 速くなる。退避した層の decode は PCIe の下限（1 層約 2.6 ms）に達しているので、この先は転送量そのものを減らす（§7）。

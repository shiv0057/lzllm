# 仕様 #26: ハードウェアを測って設定を自動で決める（`lzllm tune` / `/tune`）

対象: 新規 `lzllm/hwprofile.py`、`lzllm/selftest.py`（`tune`）、`lzllm/placement.py`、`lzllm/serve.py`、`lzllm/cli.py`、`lzllm/tui.py`、`rust/src/tui.rs`

## 1. 目的と範囲

GPU の枚数・VRAM・メモリ帯域・PCIe の速さ・ホストのメモリは PC ごとに違う。今はそれに合わせた設定（`--gpus` の順番、`LZLLM_OFFLOAD_DUAL`、圧縮方式、カーネルの起動設定）をユーザーが手で選んでいる。`lzllm tune`（TUI では `/tune`）で一度測って `$LZLLM_HOME/hardware.json` に保存し、以後は次の 3 つに使う。

1. **ロード設定:** `--gpus` を省いた `/load`・`/plan`・`lzllm run|bench|plan` で、GPU を速い順に並べる（層は並べた順に詰めるので、速い GPU に多く載る）。2 枚で同時に転送したほうが速いときだけ、オフロードを 2 枚で行う（SPEC_22）。
2. **圧縮方式の推奨:** `/estimate` の結果に、この PC での speed / balanced（SPEC_25 の自動 budget）/ capacity の decode の予測 Tok/s を並べ、一番速いものに印を付ける。
3. **カーネル設定:** 測ってある既定値（`tuning.py` の gfx1201 / gfx1100）がない GPU で、`tuning.json` にまだない GPU は、今の `lzllm tune` のカーネル探索も実行する。

実行するのはユーザーがコマンドを打ったときだけ（自動では測らない）。測っていないとき、または GPU の構成が保存したときと違うときは、今までどおりの動き（番号順、2 枚で転送、推奨なし）。

## 2. 測るもの（GPU ごと、対応している GPU だけ）

| 項目 | 測り方 | 使い道 |
| :-- | :-- | :-- |
| ZN4-RS の GEMV の速さ | `zn4.matmul`（1 トークン）、4096×12288 の BF16 を圧縮した重み、読んだ圧縮後のバイト ÷ 時間 | GPU の順番、decode の予測 |
| EH v2 の GEMV の速さ | `eh.matmul`、同じ形 | decode の予測 |
| BF16 の GEMV の速さ | `F.linear`、同じ形 | 圧縮しない（`none`）の予測 |
| PCIe（ピン留め → VRAM） | 256 MiB を GPU ごとのストリームとスレッドから送る、7 回の最速 | オフロードの予測 |
| PCIe を全 GPU に同時 | 同じものを全 GPU へ同時に（GPU ごとのスレッド） | 2 枚での転送を使うか |

ホスト: 物理メモリの合計と空き（`/proc/meminfo`）。オフロードできる量の目安として表示する。

保存（`hardware.json`）:

```json
{"version": 1, "measured": "2026-12-05T10:00:00",
 "gpus": [{"name": "...", "pci": "0000:03:00.0", "total": 34342961152,
           "zn4_gbps": 512.0, "eh_gbps": 300.0, "bf16_gbps": 580.0, "h2d_gbps": 14.4}],
 "h2d_all_gbps": 25.2, "host_total": 0, "host_available": 0}
```

GPU の構成の一致は、(名前, PCI アドレス, VRAM の合計) の組で見る。順番は問わない。

## 3. 使い方の規則

* **GPU の順番:** `zn4_gbps` の大きい順。同じなら番号順。`--gpus` を書いたときはそれに従う（自動にしない）。
* **2 枚での転送:** `h2d_all_gbps` が 2 枚の `h2d_gbps` の大きいほうの 1.2 倍以上なら使う。環境変数 `LZLLM_OFFLOAD_DUAL` を書いたときはそれに従う。
* **decode の予測:** 配置（SPEC_25 の仮のマニフェストと `make_plan`、オフロードあり、ctx 8192）から、1 トークンで読むバイトを GPU と形式ごとに足し、`zn4_gbps` / `eh_gbps` / `bf16_gbps` で割る。ホストに置いた層は、その層のバイト（MoE のエキスパートは読む割合 `top_k / E` を掛ける）を PCIe の速さで割る（2 枚での転送なら `h2d_all_gbps`）。アテンションの計算やカーネル起動の時間は入れないので、実測より速めに出る。比べる目安として使う。
* **キルスイッチ:** `LZLLM_HWPROFILE=0` で `hardware.json` を使わない（今までどおり）。

## 4. 不変条件

* 出力は変わらない（GPU の順番・転送の方式・形式の選び方だけ）。同じ GPU で計算した層どうしでビット一致するのは今までどおり。
* `tune` は重みを作って測るだけで、モデルのファイルには触らない。VRAM は測り終えたら返す。
* 構成が違う `hardware.json` は使わない（古い測定で誤った順番にしない）。

## 5. 検証

| 検証 | 基準 |
| :-- | :-- |
| `tests/test_hwprofile.py` | 仮のプロファイルで、GPU の順番・2 枚の転送の判定・構成が違うときに使わないこと・`LZLLM_HWPROFILE=0`・予測の順位（VRAM に載るとき speed が capacity より速い）が正しい |
| 実機（R9700 + 7900 XTX）で `lzllm tune` | 値が出て保存される。`/load` の既定の順番が測った速い順になる |
| 実機で、自動の順番と逆の順番の `lzllm bench` | 自動の順番のほうが遅くない |
| `cd rust && cargo test && cargo build --release` | 通る |

## 6. 結果（2026-12-05）

計測（R9700 + RX 7900 XTX、`lzllm tune`、約 30 秒）:

| GPU | ZN4-RS | EH v2 | BF16 | PCIe |
| :-- | --: | --: | --: | --: |
| cuda:0 R9700 | 599 GB/s | 179 GB/s | 469 GB/s | 14.4 GB/s |
| cuda:1 RX 7900 XTX | 712 GB/s | 123 GB/s | 670 GB/s | 14.1 GB/s |
| 2 枚へ同時 | | | | 28.1 GB/s（2 枚での転送: 使う） |

* 最初は 1 つの重み（約 75 MB）を繰り返し読んで測ったところ、R9700 の ZN4-RS が 676 GB/s と帯域の理論値（640 GB/s）を超えた（キャッシュに乗っていた）。別々の重みを 4 つ順に読む形にした。
* GPU の順番（Qwen2.5-14B `speed`、ctx 4096、`lzllm bench` を交互に 2 回ずつ）:

| 順番 | 配置 | decode（Tok/s） | prefill（Tok/s） |
| :-- | :-- | :-- | :-- |
| `1,0`（自動） | cuda:1 に 44 層、cuda:0 に 4 層 | **33.6 / 34.9** | 1559 / 1556 |
| `0,1` | cuda:0 に 48 層 | 26.8 / 26.9 | 1930 / 1917 |

  decode は +27%、prefill は −19%（prefill は計算が多く、R9700 のほうが速い）。順番は decode を優先して決める。

* `/estimate` の予測（ctx 8192）: Qwen3-0.6B・Qwen2.5-14B・Qwen3-30B-A3B のどれも speed が 1 位、capacity は 0.26〜0.28 倍（この 2 枚では EH v2 の GEMV が ZN4-RS の 1/4〜1/6）。Qwen3-30B-A3B の予測は 139 Tok/s で、実測（約 17 Tok/s）よりずっと大きい。MoE は起動の回数が多く、重みを読む時間だけでは決まらないため。そこで表示は一番速い方式に対する比にし、順位だけを使う。
* 自動の予算（SPEC_25）と予測で GPU の前提が違うと、30B で balanced が speed と同じになる不整合が出た（予測側が推定中に確保した VRAM を空きに数えていなかった）。どちらも `compress.planning_gpus()` を使うようにした。
* `tests/test_hwprofile.py`: all passed。`tests/test_auto_budget.py`、`tests/test_offload_dual.py`（`placement.OFFLOAD_DUAL` を直接指定）も通る。
* 2 枚同時の PCIe の値は、最初の測り方（1 つのスレッドから順に送る、5 回の中央値）では 13.9〜28.1 GB/s とばらつき、2 枚での転送の判定が実行ごとに変わった（ROCm ではピン留めからのコピーを積んだスレッドが、転送が終わるまで待たされることがある）。GPU ごとにストリームとスレッドを分け、7 回の最速を取るようにした。Rust の `lzllm tune` で 3 回測って 21.4〜27.8 GB/s（1 枚は 11.5〜13.5 GB/s）で、判定はどれも「使う」。

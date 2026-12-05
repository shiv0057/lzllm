# 仕様 #25: balanced 圧縮の budget を自動で決める

対象: `lzllm/compress.py`（`estimate`、`auto_budget`、`compress`）、`lzllm/cli.py`、`lzllm/tui.py`、`lzllm/serve.py`、`rust/src/tui.rs`

## 1. 目的と範囲

`balanced` で圧縮するとき、今は `--budget <GiB>` が必須で、ユーザーが `/estimate` の結果と GPU の空きを見比べて決めている。`--budget` を省いたときは、見積もり（balanced は圧縮の前に必ず `estimate` を実行している）と手元の GPU から、**全部 VRAM に載る中で最も速い（ZN4-RS が最も多い）組み合わせ**を自動で選ぶ。`--budget` を書いたときは今までどおりその値を使う。

## 2. 決め方

1. `estimate` の結果から、テンソルごとの形式と大きさの仮のマニフェスト（`fmt`、`nbytes`、`shape`）を作り、`placement.make_plan`（MoE は `qwen35.make_plan`）で配置を計算する。配置の計算は `manifest` と `config` しか使わないので、圧縮しなくても計算できる。
2. 条件: 対応している GPU 全部、ctx 8192（`/load` の既定）、オフロードなし（`allow_offload=False`）で `fits`。
3. GPU は `/load` と同じ順番（SPEC_26 の速い順）で、使える VRAM は `GPUInfo.usable` に、この プロセスが今確保している分（`torch.cuda.memory_reserved`）を足したもの。TUI で別のモデルを読み込んでいても、それを外したときの空きで決める。
4. `choose` が EH に切り替える単位（層ごとのエキスパート、または 1 つのテンソル）の順に、全部 ZN4-RS から 1 単位ずつ EH にした組み合わせを大きい方から試し、最初に載ったものを選ぶ。二分探索にしないのは、必要な VRAM が budget に対して単調でないため（q|k|v のように一緒に読む組の形式が混ざると結合されず、プレフィル用の scratch が小さくなる。二分探索では実際に 1 件外れた）。
   * speed のままで載るなら、全部 ZN4-RS（budget = speed の合計）。
   * 全部 EH にしても載らなければ、全部 EH にして「オフロードが要る」と知らせる（止めない）。
5. 選んだ budget はマニフェストの `budget_bytes` に入り（今までどおり）、`"budget_auto": true` を足す。完了の表示に `budget X GiB (auto)` を出す。

GPU がない、または対応している GPU がないときは、自動では決められないので `--budget` を求めるエラーにする。

## 3. 不変条件

* 選ぶ形式の組み合わせは、同じ budget を手で指定したときの `choose` と同じ（層ごとのエキスパートをまとめて切り替える規則もそのまま）。
* ロスレスであることは変わらない（形式の選び方だけの変更）。
* 見積もりのテンソルの大きさは、圧縮した後の大きさとわずかに違いうる。配置のずれは WORKSPACE の余裕で吸収する。

## 4. 検証

| 検証 | 基準 |
| :-- | :-- |
| `tests/test_auto_budget.py`（合成の見積もりと GPU） | 載る GPU では speed、載らない GPU では一部 EH、とても小さい GPU では全部 EH。選んだ budget で `make_plan` が fits、それより大きい候補はどれも fits でない |
| 実モデル（`/compress <source> balanced`、budget なし） | 自動の budget が表示され、できたモデルが `/load` でオフロードなしに載る |
| `cd rust && cargo test && cargo build --release` | 通る |

## 5. 結果（2026-12-04）

| 検証 | 結果 |
| :-- | :-- |
| `tests/test_auto_budget.py`（Qwen3-0.6B の実際の見積もり、使える VRAM を変えた仮の GPU 1 枚） | all passed。二分探索の版では「それより大きい候補は載らない」が 1 件外れた（2 の 4 番目） |
| `tests/test_balanced_choose.py` | all passed（`choose` を `_balanced_steps` に分けた後も同じ選び方） |
| Ornith-1.5-35B-A3B、R9700 + 7900 XTX（実際の GPU） | 見積もり 103 秒、自動の budget の計算 6.7 秒。budget 44.88 GiB（手で決めた balanced44 は 44.4 GiB で、全 40 層が VRAM に載った） |

まだ: 自動の budget で実際に圧縮して `/load` する確認（35B は圧縮に時間がかかるので未実施）。

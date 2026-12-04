# 仕様 #20: MoE の圧縮効率を上げる（EH のレーン長の圧縮、読む量で重み付けした balanced）

対象: `lzllm/kernels/eh.py`、`lzllm/compress.py`（`choose`）、`lzllm/qwen35.py`（`_expert_view`）

## 1. 目的と範囲

MoE モデル（Qwen3-30B-A3B、Ornith-1.5-35B-A3B など）では、重みの 97% がルーティングされるエキスパートです。測った値（Qwen3-30B-A3B、層 20、128 エキスパート、2026-12-04）は次のとおりです。

| 行列 | 形 | ZN4-RS | EH v2 | 指数のエントロピーから見た上限 |
| :-- | :-- | --: | --: | --: |
| gate_up | [1536, 2048] | 1.331× | 1.470× | 1.51× |
| down | [2048, 768] | 1.327× | 1.409× | 1.51× |

* EH v2 の `slen`（int16 [N, 32]、行ごとに 64 B）は、K = 768 の down では 1 重みあたり 0.667 ビット（6%）、K = 2048 でも 0.25 ビットを占める。行の中でのレーン長の差は小さい（実測で最大 59〜91 ビット）。
* `balanced` は「ZN4 → EH で縮む量」の大きい順に EH へ切り替える。MoE では毎トークン全体を読む lm_head やアテンションが先に選ばれる。一方、エキスパートは 1 トークンで top-k / E（Qwen3-30B は 8 / 128）しか読まれない。EH の GEMV は ZN4 より 2〜4 倍遅いので、同じバイト数を縮めるならエキスパートを EH にするほうが、decode の遅れが 1/16 で済む。

範囲:

1. **EH のレーン長の圧縮（EH v2 の新しいレイアウト、読み込みは旧レイアウトも可）**: `slen` を uint8 [N, 32]（行の最小値との差）にし、行の最小値を `sbase` int16 [N] に持つ。行あたり 64 B → 34 B。
2. **balanced の選び方**: 縮む量を「1 トークンで読まれる割合」で割った値の大きい順に EH へ切り替える。

## 2. 形式

EH v2 の部品に `sbase` を足す。

| 部品 | 旧 | 新（compact） |
| :-- | :-- | :-- |
| `slen` | int16 [N, 32] レーンのビット長 | uint8 [N, 32] レーンのビット長 − `sbase[row]` |
| `sbase` | なし | int16 [N] 行の 32 レーンのうち最短のビット長 |

* `sbase` があれば新形式、なければ旧形式。カーネルは constexpr `COMPACT` で読み分ける。旧形式のモデルは再圧縮なしでそのまま動く（ゼロコピーのまま、ロード時の変換はしない）。
* 行の中の差が 255 を超えるテンソルは旧形式で書く（実データでは起きないが、正しさのため）。
* `LZLLM_EH_COMPACT=0`（圧縮時）で旧形式を書く（A/B 用）。
* `concat`（MoE の積み重ね）は同じ形式どうしだけを積む。`_expert_view` は `sbase` も行で切り出す。

## 3. balanced の重み付け

* テンソル t の「読む割合」 f(t): ルーティングされるエキスパート（`.mlp.experts.<e>.`）は `num_experts_per_tok / num_experts`（Mixtral は `num_local_experts`）、それ以外は 1。
* 候補を `(zn4 − eh) / f` の大きい順に並べ、合計が `budget_bytes` 以下になるまで EH に切り替える（埋め込みは対象外のまま。行だけを読むため）。
* ルーティングされるエキスパートは、層ごとにまとめて（その層の全エキスパートの gate_up と down を一度に）切り替える。grouped GEMV（`moe.py` / `qwen35.py`）は層の全エキスパートが同じ形式のときだけ使われる。形式が混ざった層はエキスパートごとのループに落ちる（1 個ずつ切り替えた版では Ornith の decode が 18.2 → 8.9 Tok/s になった）。
* dense モデルでは f = 1 なので、今までと同じ順になる。

## 4. 不変条件

* 無損失: 新形式の EH の decode / GEMV / grouped GEMV は旧形式と同じ値（decode はビット単位で元の BF16、GEMV は同じ累積順なので旧形式と同じ出力）。
* `lzllm export --check` は元の safetensors と SHA-256 が一致する。
* 旧形式（`sbase` なし）のモデルもそのまま読める。

## 5. 検証

| 検証 | 基準 |
| :-- | :-- |
| `tests/test_kernels.py`、`tests/test_grouped_gemv.py`（新旧両方の形式） | 全部通る。新形式の出力は旧形式とビット一致 |
| `lzllm selftest`、`tests/test_zn4_tiled.py`、`tests/test_ops.py` | 全部通る |
| 実データ（Qwen3-30B-A3B 層 20 のエキスパート） | サイズが縮み、grouped GEMV の時間が悪化しない |
| `tests/test_export.py` | 通る（再構築のハッシュ一致） |
| balanced（Qwen3-30B-A3B、予算を決めて圧縮） | 選ばれるのがエキスパートで、decode Tok/s が旧順より速い |

## 6. 結果（2026-12-04）

| 検証 | 結果 |
| :-- | :-- |
| `tests/test_eh_compact.py`（両 GPU） | all passed。新旧レイアウトで decode・GEMV（M = 1, 3）・grouped GEMV がビット一致、差が 255 を超える行のある行列は int16 に戻る |
| `tests/test_kernels.py`（`LZLLM_EH_COMPACT=1` / `0`）、`tests/test_grouped_gemv.py`（同） | ALL OK / all passed |
| `lzllm selftest`、`test_zn4_tiled`、`test_ops`、`test_export`、`test_qwen35`、`test_arch_vs_hf`（厳密モード） | all passed |
| `tests/test_balanced_choose.py` | all passed |
| 実データ（Qwen3-30B-A3B 層 20、128 エキスパート） | gate_up 1.470× → 1.486×、down 1.409× → 1.449×。grouped GEMV の時間は変わらない（R9700 176 / 93 µs、7900 XTX 130 / 71 µs） |
| Qwen3-30B-A3B 全体（`estimate`、全部 EH） | 39.21 GiB（1.450×）→ 38.58 GiB（1.474×） |
| Ornith-1.5-35B-A3B（`balanced --budget-gb 43.5`） | ロードする重み 44.18 GiB で 2 枚の VRAM に収まる（ZN4-RS は 49.1 GiB で 4 層のエキスパートをホストへ）。decode 14.9 → 18.8 Tok/s、prefill 91 → 78 Tok/s。`lzllm export --check` で元の 16 ファイルの SHA-256 が一致 |

| Ornith-1.5-35B-A3B（`balanced --budget-gb 44.4`、層ごとに切り替える今の実装） | エキスパートは全部 EH、lm_head とアテンションは ZN4-RS。ロードする重み 44.44 GiB で 2 枚の VRAM に収まる。交互に測って decode 18.0 / 18.2 / 18.2 Tok/s（43.5 GiB の版）に対して 18.9 / 18.9 / 18.6 Tok/s、prefill はどちらも 78〜79 Tok/s。`lzllm export --check` で元の 16 ファイルが一致 |
| 同じ予算で 1 個ずつ切り替えた版（修正前） | 35 層で down_proj の形式が混ざり、grouped GEMV が使えず decode 8.9 Tok/s |
| Qwen3-30B-A3B（`balanced --budget-gb 41`、48 層、2 枚の GPU） | 下の表 |

注: 予算 43.5 GiB は、エキスパートだけを EH にした大きさ（見積もり 44.36 GiB）より小さい。そのため lm_head とアテンションも EH になる（全部 EH で見積もり 44.09 GiB、実測 44.18 GiB）。`_src/` を予算から外す修正の後に同じ予算で作り直しても、選ばれ方は同じだった。

### Qwen3-30B-A3B（予算 41 GiB、新しい選び方と旧い選び方）

旧い選び方は、元の実装（`ab6ce1c`）の `choose` に「埋め込みは対象外」だけを足したもの。元の実装のままでは埋め込みも EH になり、エンジンが読めない（`embedding format eh not supported`）。どちらも同じ見積もりを使って圧縮した。

| モデル | EH になったもの | ロードする重み | decode（ctx 4096） | decode（ctx 768） | prefill |
| :-- | :-- | --: | --: | --: | --: |
| speed（全部 ZN4-RS） | なし | 42.92 GiB | 17.2 / 17.2 Tok/s | — | 319〜379 Tok/s |
| 新しい選び方 | 22 層のエキスパート全部 | 40.95 GiB | 17.3 / 16.8 / 17.2 / 17.1 Tok/s | 16.8 Tok/s | 338〜349 Tok/s |
| 旧い選び方 | lm_head、アテンションの半分、エキスパート 3465 個（47 層で形式が混ざる） | 41.02 GiB | GPU 0 でメモリ不足（2 回とも） | 7.4 Tok/s | 325 Tok/s |

* 新しい選び方は、重みを 1.97 GiB 減らしても decode は speed と変わらない（差はばらつきの範囲）。
* 旧い選び方は、形式が混ざった層が grouped GEMV を使えず、decode が半分以下になる。
* 旧い選び方のメモリ不足: placement はロードする重みだけで収まると判断する。しかし、形式が混ざった層はエキスパートを 1 個ずつ別のテンソルとして持つので、その分 VRAM を余分に使うためと考えられる（未確認）。今の balanced は層の中で形式を混ぜないので、この場合は起きない。

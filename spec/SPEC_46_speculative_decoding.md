# 仕様 #46: 先読み（speculative decoding）の土台と n-gram の下書き

対象: `lzllm/engine.py`（`forward(last=)`、`generate_ids` の先読みの経路、`_spec_costs`）、`lzllm/moe.py` と `lzllm/qwen35.py`（`forward(last=)`、T = 2〜16 の expert の grouped GEMV）、`lzllm/kernels/ops.py`（`weighted_seq_sum(rows=)`）、`lzllm/spec.py`（新規: 下書き、受理、下書きの長さ）、`lzllm/serve.py`（`generate` の `speculative`、結果の数、読み込み時の計測）、`tests/test_spec.py`（新規）。計画: SPEC_42 §2.3（段階 B）。

## 1. 目的と範囲

decode は 1 token ごとに全部の重みを読む。下書きの k token を 1 回の forward（T = k + 1）でまとめて確かめれば、重みを 1 回読む間に複数の token が出る。SPEC_45 で T = 2〜8 の forward は T = 1 の 1.05 倍（R9700）〜 1.5 倍（RX 7900 XTX）になった。

範囲:

* 土台: 検証の forward、受理の規則（温度 0 と温度 > 0）、KV の位置の巻き戻し、停止の条件、統計。
* 下書き: プロンプトと出力の中の n-gram の照合（prompt lookup）。重みも VRAM も要らない。要約・コードの書き換え・RAG・長い文書への質問のように、入力を写す出力で効く。
* 対象のエンジン: `Engine`（dense）と `EngineMoE`（Qwen3-MoE / Mixtral / GLM-4-MoE / gpt-oss）。
* MoE の T = 2〜16 の expert（§3.2）: 今は expert ごとの loop（host との同期つき）で、T = 2 の forward が T = 1 の 3.7 倍かかり、先読みが使えない。

範囲外:

* **Qwen3.5 / Qwen4**（線形 attention の状態は巻き戻せない）: 状態の退避と再計算が要る。MTP の頭（SPEC_32 の 5）と一緒に行う。この 2 つでは先読みを使わない。
* **小さいモデルの下書き**（Qwen3-8B に Qwen3-0.6B など）: Qwen3-0.6B の decode は起動の負荷で約 9.4 ms/token（SPEC_42 §1.4）で、Qwen3-8B の 1 step（16〜20 ms）の半分を超える。3 token の下書き（約 28 ms）と検証（21〜24 ms）で平均 2.5 token としても 20 ms/token 前後で、先読みなしと変わらない。起動の回数を減らした後（SPEC_42 の 7）に、同じ下書きの口で足す。

## 2. 1 回の round

状態: KV は `self.tokens` の分を持ち、次に入れる token x0 は決まっている（出力済み）が KV にはない。位置 p = len(self.tokens)。

1. 下書き d = (d1..dk) を、文脈（`self.tokens` + x0）の続きとして出す。k は 0 のこともある。
2. `forward([x0, d1..dk], p, last=k+1)` で logits L0..Lk（Li は「i 番目までの後」の分布）。KV の位置 p..p+k に書かれる。
3. 受理:
   * 温度 0: Li の argmax が d(i+1) なら受理して次へ。最初に外れた i で argmax(Li) を出す。全部受理なら argmax(Lk) を出す。
   * 温度 > 0: P = probs(L)（温度・top-k・top-p は `sample` と同じ処理）。下書きは決まった token（分布は 1 点）なので、d(i+1) を確率 P_i(d(i+1)) で受理し、外れたら P_i から d(i+1) を除いて正規化した分布から 1 つ引く。全部受理なら P_k から引く。これは標準の棄却サンプリングで、出力の分布は P と同じ。
4. 出力するのは受理した下書きと最後の 1 token。KV で有効なのは x0 と受理した下書き（`self.tokens` に足す）。その先の位置は次の forward で上書きされる（decode の attention は位置 i までしか読まない）。最後の token が次の x0。

k = 0 なら今の 1 token の decode と同じ（`step`）。

### 2.1 停止

出す token を 1 つずつ、EOS / 停止の id / `max_new_tokens` / 取り消しで確かめる（今と同じ順）。下書きは残りの token 数と ctx に収まるように切る（k ≤ 残り − 1、p + k + 1 ≤ ctx）。

### 2.2 同期

検証 1 回につきホストとの同期は 1 回（受理の判定と引いた token をまとめて取り出す）。

## 3. n-gram の下書き（`spec.NGram`）

* 文脈の各位置について、長さ n（n_max から n_min）の n-gram → その直後の位置、の表を持つ（同じ n-gram は最も新しい位置で上書き）。token を足すたびに、直後の token が決まった n-gram だけを足すので、照合が自分自身に当たることはない。
* 照合: 文脈の末尾の n-gram を長い方から探し、見つかった位置から最大 k token を下書きにする。
* 1 つの `generate_ids` の中で表を作り直す（プロンプトの長さに比例、32k token で数十 ms）。

### 3.1 下書きの長さ（`spec.Policy`）

最初は「全部受理なら 2 倍、そうでなければ受理数 + 1」にしたが、自由な文章（受理 10% 前後）で 0.95 倍に落ち、コードの書き換えでは 4.0 倍まで伸びた。外れる下書きの検証の分だけ遅くなる。そこで期待値で選ぶ:

* forward の時間の比 c(T) = time(T) / time(1) をエンジンごとに 1 回測る（T = 1, 2, 4, 8、間は線形）。serve は読み込みの warm-up で測る。in-process でも最初の `generate_ids` の decode 時間の外で測る。
* token ごとの受理の率 α を、照合した n-gram の長さ n ごとに数える（減衰 0.95、一様な事前分布。使わない n は 0.5 に戻り、また試される）。
* 長さ k の下書きで出る token の期待値 E_k = 1 + α + … + α^k。E_k / c(k + 1) が最大の k を選ぶ。どの k も 1（下書きなし）を超えなければ下書きを使わない。
* 上限 `LZLLM_SPEC_K`（既定 7、forward は 8 token まで。gfx1100 の `zn4.dot_max_m` = 8 と同じ）。

### 3.2 MoE の T = 2〜16

T × k 組（token, expert）を、token ごとの入力の行で grouped GEMV（`grouped_gemv` の x [G, k]）に通す。各 token の expert の出力は T = 1 の grouped の経路と同じ kernel・同じ順序。合成は `weighted_seq_sum(rows=T)`（token ごとに expert の id の昇順で bf16 に丸めて足す、T = 1 と同じ）。

* 対象: VRAM に並べた expert（`stacked`）。host に置いた expert（offload）は今まで通り T = 1 だけ。
* HF parity の経路（`LZLLM_FUSED_MAX_M=0`）と T > 16 の prefill は今まで通り expert ごとの loop。
* 切り替え: `LZLLM_MOE_GROUPED_MAX_T`（既定 16、0 で無効）。
* 同じ expert を選んだ token が複数あっても組ごとに重みを読む。T が大きいと選ばれる expert が増えるのが本質的な限界（§6.3）。

## 4. 不変条件と切り替え

* 出力の分布は先読みなしと同じ（温度 > 0 は §2 の規則）。温度 0 の token 列は、検証の forward（T > 1）の丸めが T = 1 と違うため、僅差の位置で先読みなしと分かれることがある（SPEC_45 §5.2）。
* parity の経路（`LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0`）では先読みを使わない（HF と比べる経路を変えない）。
* `LZLLM_SPEC=0` で無効。`LZLLM_SPEC_K`（下書きの上限、既定 7）、`LZLLM_SPEC_NGRAM`（n_max,n_min、既定 4,2）。serve の `generate` に `speculative: false` で要求ごとに無効にできる。
* `lzllm bench` は先読みを使わない（1 token ずつの decode を測る）。
* 結果（serve の `done`）に `spec_drafted`、`spec_accepted`（下書きの token 数と受理した数）を足す。

## 5. 検証

* `tests/test_spec.py`:
  * NGram の照合（自分に当たらない、最も新しい位置、長い n が優先）。
  * 受理の規則: 固定の分布 P と下書きで、引いた token の頻度が P と一致する（χ² 検定）。
  * 小さいモデル（Qwen2.5-0.5B など実モデル）で、温度 0 の先読みあり・なしの token 列が同じか、分かれる位置が僅差（上位 2 つの差が小さい）であること。
  * 停止の条件（max_new_tokens、EOS、ctx）で先読みあり・なしの長さが同じ。
  * Policy: 検証が高い時は下書きなし、受理が続けば長い下書き。
* `tests/test_ops.py`: `weighted_seq_sum(rows=T)` が token ごとの呼び出しと bit 単位で同じ。
* `tests/test_gptoss.py` / `tests/test_glm4moe.py`（fused）: 8 token の forward（grouped の expert）が expert ごとの loop と 90% 以上の行で近い、decode の step とも近い。parity の経路は今まで通り HF と bit 一致。
* `tests/test_serve.py`: `generate` の結果に `spec_drafted` / `spec_accepted`。
* 速度: 作業の種類（要約、コードの書き換え、自由な文章）ごとに、先読みあり・なしの decode の Tok/s と受理の率。Qwen3-8B（両 GPU）、gpt-oss-20b。

## 6. 結果

384 token、作業ごとに先読みなし → あり（decode の Tok/s）。code = `lzllm/spec.py` に注釈を足して全部書き直す、summary = SPEC_43 を要約（主要な文を引用）、story = 自由な物語。受理の率 = 受理した下書き / 検証した下書き。

### 6.1 Qwen3-8B `ZN4-RS`

| GPU | 作業 | 温度 0 | 受理 | 温度 0.7 | 受理 |
| :-- | :-- | --: | --: | --: | --: |
| RX 7900 XTX | code | 60.1 → 215.8（3.59×） | 87% | 50.9 → 139.4（2.74×） | 76% |
| RX 7900 XTX | summary | 60.7 → 76.0（1.25×） | 31% | 59.9 → 78.2（1.31×） | 41% |
| RX 7900 XTX | story | 61.6 → 60.1（0.97×） | 3% | 60.5 → 59.2（0.98×） | 3% |
| R9700 | code | 48.1 → 235.2（4.89×） | 85% | 42.7 → 192.0（4.50×） | 81% |
| R9700 | summary | 48.5 → 68.2（1.41×） | 28% | 48.0 → 74.5（1.55×） | 35% |
| R9700 | story | 49.3 → 50.8（1.03×） | 6% | 48.8 → 48.8（1.00×） | 2% |

c(T)（RX 7900 XTX）: T = 2 / 4 / 8 で 1.46 / 1.48 / 1.53。R9700 は T = 8 まで 1.05 前後なので、受理が少なくても下書きを使い、伸びが大きい。story の 0.97〜0.98 倍は検証が外れた分（Policy は受理の率を測るため時々試す）。

温度 0 の token 列: code は 356〜384 token まで先読みなしと同じ、summary と story は 50〜269 token で分かれた（T > 1 の forward の丸め。分かれた位置の上位 2 つの差は小さい: `tests/test_spec.py`）。

### 6.2 gpt-oss-20b（R9700）

| 作業 | 温度 0 | 受理 | 温度 0.7 | 受理 |
| :-- | --: | --: | --: | --: |
| code | 68.8 → 70.6（1.03×） | 51% | 62.4 → 69.9（1.12×） | 49% |
| summary | 69.9 → 90.4（1.29×） | 80% | 69.4 → 84.1（1.21×） | 76% |
| story | 71.6 → 71.0（0.99×） | 42% | 70.6 → 69.9（0.99×） | 45% |

gpt-oss は答えの前に analysis の channel を書くので、384 token の中で入力を写す部分が少ない（code）。

### 6.3 MoE の c(T)

gpt-oss-20b（R9700）の forward の時間の比:

| T | expert ごとの loop（前） | T × k の grouped（§3.2） |
| --: | --: | --: |
| 2 | 3.68 | 1.46 |
| 4 | 4.90 | 2.34 |
| 8 | 4.87 | 4.06 |

T が増えると選ばれる expert の数が増え（top-4 / 32）、重みの読み出しが増える。dense の 1.05〜1.5 に比べて、MoE の先読みは短い下書き（k = 1〜3）が中心になる。同じ expert を選んだ token の重みを 1 回の読み出しで使う kernel（expert ごとに M 行）で T = 4〜8 は縮められる（今後）。

### 6.4 小さいモデルの下書き（見送りの根拠）

Qwen3-0.6B の decode は 1 token 約 9.4〜10.7 ms（起動の回数と Python の負荷、SPEC_42 §1.4）。Qwen3-8B の 1 step（RX 7900 XTX 16 ms、R9700 20 ms）の半分を超えるので、受理が高くても伸びは小さく、受理の低い作業では遅くなる。起動の回数を減らした後（SPEC_42 の 7）に `spec.py` の下書きの口に足す。

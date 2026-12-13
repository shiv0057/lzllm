# 仕様 #42: ランタイム全体の見直し（圧縮以外も含めた改善の計画）

2026-12-09 作成。この文書は計画で、各項目は実装の前に個別の仕様を書く（SPEC_32 §4 と同じ手順）。SPEC_32 はモデルの対応と圧縮の計画、この文書はモデルによらないランタイムの土台（attention、GEMV、decode のループ、serving、計測）を扱う。

## 0. 目的と範囲

これまでの速度の改善は「読むバイトを減らす（ZN4-RS / EH v2）」と「起動の負荷を減らす（SPEC_41）」が中心だった。実際の使われ方（長い会話、API からの複数の要求、エージェント）で何が律速しているかを計り直し、圧縮の外にある改善を洗い出して順位を付ける。

変えないこと: 可逆圧縮が中心（SPEC_32 §0）、HF parity の経路（`LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0`）、非可逆の量子化（重み・KV）を足さないこと。新しい方式はすべて「出力の分布を変えない」ものに限る。

## 1. 計測で分かったこと（2026-12-09、ROCm 7.2、マシンは空き）

### 1.1 非圧縮 BF16 の比較対象は帯域の約半分しか使っていない

`F.linear`（hipBLAS）の M = 1 の GEMV、BF16（スクリプトは §6）:

| GPU | 形 [N, K] | 時間 | 帯域 |
| :-- | :-- | --: | --: |
| R9700（ピーク 644 GB/s） | 12288 × 4096 | 243 us | 414 GB/s |
| R9700 | 24576 × 4096 | 475 us | 423 GB/s |
| RX 7900 XTX（ピーク 960 GB/s） | 12288 × 4096 | 171 us | 587 GB/s |
| RX 7900 XTX | 24576 × 4096 | 501 us | 402 GB/s |

RX 7900 XTX の 12288 × 4096 では M = 2 の方が速い（99 us）。M = 1 で効率の悪い kernel が選ばれている。Qwen3-8B BF16 の 28.3 Tok/s も同じ水準（約 460 GB/s）。一方 `ZN4-RS` は 61.7 Tok/s で、1 token に読むバイト（約 13 GiB）から見るとピーク帯域の 9 割を超えている。

**意味**: README の「BF16 の最大 2.18×」の大部分は GEMV の kernel の差で、圧縮そのものの寄与は読むバイトの比（約 1.2×）に近い。主張の誠実さのために、非圧縮の重みにも同じ品質の Triton GEMV を用意し、比較対象を「帯域を使い切った BF16」にする（§2 の 6）。

### 1.2 decode の attention が長い文脈で律速になる

`F.scaled_dot_product_attention`（decode、q 32 head、kv 8 head、hd 128）:

| L | R9700 | RX 7900 XTX | 36 層の合計（RX 7900 XTX） |
| --: | --: | --: | --: |
| 1,024 | 35 us（120 GB/s） | 91 us（46 GB/s） | 3.3 ms |
| 4,096 | 126 us（133 GB/s） | 212 us（79 GB/s） | 7.6 ms |
| 16,384 | 491 us（137 GB/s） | 537 us（125 GB/s） | 19.3 ms |
| 32,768 | 1,178 us（114 GB/s） | 1,153 us（116 GB/s） | 41.5 ms |

実モデル（Qwen3-8B `ZN4-RS`、RX 7900 XTX、文脈の位置ごとの decode）:

| 位置 | 今 | KV を帯域いっぱいで読んだ場合の見込み |
| --: | --: | --: |
| 512 | 62.4 Tok/s（16.0 ms） | 約 62 Tok/s |
| 4,096 | 48.1 Tok/s（20.8 ms） | 約 58 Tok/s |
| 8,192 | 38.9 Tok/s（25.7 ms） | 約 55 Tok/s |
| 16,384 | 27.3 Tok/s（36.6 ms） | 約 51 Tok/s |
| 32,728 | 17.9 Tok/s（56.0 ms） | 約 45 Tok/s |

見込みは、重みの 16 ms に KV の読み出し（32k で 36 層 × K/V × 8 head × 128 × 2 B × L ≈ 4.8 GB、約 0.85 TB/s）を足したもの。`lzllm bench` は短いプロンプトの直後の 256 token しか測らないので、この落ち方が README の数字には出ていない。gpt-oss の `sink_attention`（SPEC_41 §7）も 1 head に 1 program で L を順に回すため、長い文脈では同じ問題がある。

### 1.3 数 token をまとめて流すと 1 token の約 2 倍かかる

Qwen3-8B `ZN4-RS`、RX 7900 XTX、位置 512 での `forward(T token)`:

| T | 既定（`FUSED_MAX_M=8`） | `FUSED_MAX_M=1` |
| --: | --: | --: |
| 1 | 16.1 ms | 16.1 ms |
| 2 | 34.0 ms | 28.4 ms |
| 4 | 35.0 ms | 28.8 ms |
| 8 | 36.2 ms | 29.0 ms |
| 16 | 29.8 ms | 29.4 ms |

帯域で決まるなら T = 2〜16 も約 17 ms で済むはず。M = 2〜8 の fused GEMV は M = 1 の 2 倍以上かかり、T = 16 の prefill の経路より遅い。**これが先読み（speculative decoding）と複数要求のまとめ処理の前提を崩している**: 4 token の検証に 1 token の 1.8〜2.2 倍かかる。

### 1.4 小さいモデルは CPU で律速、同期とサンプリングは問題でない

| モデル | step を回すだけ | step + argmax の同期 | `generate_ids` 温度 0 | 温度 0.7 |
| :-- | --: | --: | --: | --: |
| Qwen3-0.6B `ZN4-RS` | 93.4 | 95.2 | 91.0 | 86.6 Tok/s |
| Qwen3-8B `ZN4-RS` | 63.3 | 61.5 | 62.2 | 61.2 Tok/s |

token ごとのホストとの同期やサンプリングの負荷は小さい（非同期化の効果は 2〜5% 程度）。Qwen3-0.6B は重みを読むだけなら約 1 ms/token で済むが、約 10.7 ms かかる。起動の回数と Python の負荷が残っている（SPEC_41 §5）。HIP Graphs は ROCm 7.2 の不具合で使えない（AGENTS.md §5）。

### 1.5 serving は 1 要求ずつ

* `serve.py` の GPU の作業は 1 本のキューで 1 要求ずつ。KV キャッシュは 1 本で、前回の要求との共通の先頭だけを使い回す。API で 2 人が交互に使うと、毎回プロンプトの全体を prefill し直す。
* API は `tools`、`n > 1`、`logprobs` を拒否する（`rust/src/api.rs`）。エージェントや評価の用途で使えない。
* KV は読み込み時に `ctx` 分を確保する（BF16）。複数の会話を同時に持つ仕組みがない。

## 2. 改善の候補と順位

効果 = 実際の使われ方での速度か機能 × 対象の広さ。どれも出力の分布を変えない。

| 順位 | 項目 | 効果の見込み | 手間 | 依存 |
| :-- | :-- | :-- | :-- | :-- |
| 1 | decode attention の kernel（split-K の flash decoding） | 32k で 17.9 → 約 40 Tok/s、16k で 27 → 約 48 Tok/s。全モデル | 中 | なし |
| 2 | M = 2〜16 の fused GEMV（重みを 1 回読んで M 行に使う） | T = 4 の forward 29〜35 → 約 17 ms。3 と 4 の前提 | 中 | なし |
| 3 | 先読み（speculative decoding）の土台と、重みの要らない先読み | 検証に 1 token の約 1.1 倍しかかからなければ、受理 2.5 token/step で decode 約 2.2× | 中 | 2 |
| 4 | 複数の系列のまとめ処理、ページ単位の KV、要求をまたぐ先頭のキャッシュ | API の合計の速度が系列数に近い倍率で伸びる。会話を切り替えても prefill し直さない | 大 | 2 |
| 5 | API の機能: `logprobs`、`tools`、出力の形の制約（JSON の文法） | エージェント・評価・構造化出力で使えるようになる | 中 | 4 は `n > 1` だけ |
| 6 | 計測の見直し: 文脈の長さごとの bench、帯域を使い切った BF16 の比較対象 | 数字が実際の使われ方を表す。README の倍率が誠実になる | 小 | 1 の前に入れる |
| 7 | 起動の回数を減らす（層の中の融合をさらに進める） | 小さいモデルで 2〜5×（0.6B: 91 → 200 Tok/s 以上） | 大 | SPEC_41 §5 の続き |
| 8 | KV の可逆圧縮（BF16 の K / V の指数の符号化） | 長い文脈の KV の読み出しが減る。効くかは未知 | 大（研究） | 1 |

### 2.1 decode attention（順位 1）

* L を数百〜千の区間に分け、区間ごとに部分の最大・和・p·V を出し、2 段目でまとめる（split-K）。1 つの kv head の K / V を、そこを共有する q head（GQA）でまとめて読む。
* 1 つの kernel で、通常の因果、窓（Gemma 3）、sink（gpt-oss）、softcap を定数の引数で扱う。`sink_attention` もこれに置き換える。
* T > 1 の prefill の続き（`pos0 > 0`）も、今は `T × L` の mask を作っている。同じ kernel の変種で mask を作らずに済ませる。
* 不変条件: 融合あり（`LZLLM_FUSED_OPS=1`）の経路だけを置き換え、parity の経路は SDPA のまま。切り替えは `LZLLM_DECODE_ATTN=0`。
* 検証: `tests/test_ops.py` に SDPA との比較（L = 1〜65,536、窓、sink、GQA の比）、実モデルで teacher-forced の argmax の一致と KL（SPEC_41 §7 と同じ方法）、§6 の文脈ごとの bench。

### 2.2 M = 2〜16 の fused GEMV（順位 2）

* ZN4-RS / EH v2 の tile を 1 回だけ復号し、M 行の activation に使う。M を定数の引数にして、M ごとに起動の設定を `tuning` で選ぶ。
* 目標: M ≤ 8 で M = 1 の 1.1 倍以内、M = 16 で 1.3 倍以内（帯域で決まる範囲）。
* 不変条件: **行ごとの計算の順序を M によらず同じにする**（batch invariance）。これで、同じ token 列は先読みの有無やまとめ処理の相手によらず同じ logits になり、§2.3 と §2.4 を「出力が変わらない」と言える。M = 1 の今の GEMV と bit 単位で同じにできるかを最初に確かめる。できなければ、M = 1 の経路もこちらに揃える。
* 検証: `tests/test_kernels.py` に M = 1〜16 の比較（M = 1 の結果との bit 一致）、`tests/bench_zn4_mm.py` に M ごとの時間。

### 2.3 先読み（順位 3）

* 土台: 下書きの k token を 1 回の forward で検証し、受理した長さまで KV の位置を進める。full attention の KV は位置を戻すだけでよい。DeltaNet（Qwen3.5 / Qwen4）の状態は、検証の前の状態を残しておいて戻す（SPEC_32 の 5 と共通）。
* 受理の規則: 温度 0 は argmax の一致。温度 > 0 は標準の棄却サンプリングで、目的のモデルの分布をそのまま保つ。
* 下書きの出し方（重みの要らないものから）:
  1. プロンプトと出力の n-gram の照合（prompt lookup）。コードの編集・要約・RAG で受理が多い。重みも VRAM も要らない。
  2. 同じ tokenizer の小さいモデル（Qwen3-8B に Qwen3-0.6B など）。ともに可逆圧縮で置ける。
  3. MTP の頭（Qwen3.5 / Qwen4 / GLM）。SPEC_32 の 5 はこの土台の上に作る。
* 不変条件: §2.2 の batch invariance があれば、温度 0 の出力は先読みなしと同じ token 列になる。切り替えは `LZLLM_SPEC=0`。
* 検証: 小さいランダムなモデルで、先読みあり・なしの greedy の出力が一致する。温度 > 0 では、固定の分布で受理の規則が分布を保つことを統計的に確かめる。実モデルで受理の長さと Tok/s を作業の種類ごと（会話、コード、要約）に測る。

### 2.4 複数の系列のまとめ処理（順位 4）

* KV をページ（例: 16 token）に分け、系列ごとにページの表を持つ。共通の先頭（システムプロンプト、前の会話）はページを共有する。
* decode は、動いている系列（最大 8〜16）を 1 回の forward にまとめる（§2.2 の GEMV を使う）。prefill は区切って decode の合間に入れる。
* 2 GPU の層の分割では、片方の GPU が待っている間にもう片方が別の系列を進められる（パイプラインが埋まる）。今の 1 系列では、2 GPU のどちらかが常に休んでいる。
* `serve.py` のキューを、まとめ処理の係（scheduler）に置き換える。要求ごとに乱数の生成器を持つ（今は全体の `torch.manual_seed`）。
* 検証: 同じ要求を 1 本ずつ流した場合と、まとめて流した場合で token 列が同じ（§2.2 の不変条件）。API の同時 1 / 4 / 8 要求の合計の Tok/s と、1 要求あたりの遅れ。

### 2.5 API の機能（順位 5）

* `logprobs`: logits は手元にあるので、上位 k の log_softmax を返すだけ。まとめ処理と独立にすぐ足せる。
* `tools`: chat template に tools を渡し（minijinja はすでに使っている）、モデルごとの tool call の書式（Qwen の `<tool_call>`、gpt-oss の harmony など）を Rust 側で解析して OpenAI の形にする。
* 出力の形の制約: JSON schema / 文法から、許される token の mask を Rust 側で作り、サンプリングの前に logits に掛ける。mask は分布を変える機能なので、要求で明示されたときだけ使う。
* `n > 1` はまとめ処理（§2.4）の後。

### 2.6 計測の見直し（順位 6）

* `lzllm bench` に文脈の位置を指定する引数（例: `--at 512,8192,32768`）を足す。KV の中身は速度に関係しないので、prefill なしで位置だけ進めて測る（§6 の `ctxdecode.py` と同じ方法）。
* 非圧縮の BF16 にも Triton の GEMV（M = 1〜16、§2.2 と同じ形）を使う経路を用意し、README の比較対象をそれにする。今の hipBLAS の数字は、参考として残す。
* README / web の「decode が最大 2.18×」は、改めた比較対象で測り直してから書き換える。

### 2.7 その他（順位外、記録として）

* **テンソル並列**: P2P がないため、層ごとの all-reduce がホストを経由する（1 token に 2 × 層数の往復）。batch 1 では得にならない見込み。§2.4 のパイプラインの方が先。
* **HIP Graphs**: ROCm の不具合が直るまで既定は無効のまま。直ったら §2.4 の decode（形が決まっている）に使う。
* **KV を disk に退避して戻す**: 会話を再開するときの prefill を省く。§2.4 のページ単位の KV ができれば、ページをそのまま書くだけで済む（可逆）。

## 3. 段階

| 段階 | 項目 | 目安 |
| :-- | :-- | :-- |
| A | 6 計測 → 1 attention → 2 GEMV（M = 2〜16） | 1 項目 数日〜1 週 |
| B | 3 先読み（土台 + n-gram + 小さいモデル）、5 のうち `logprobs` | 1〜2 週 |
| C | 4 まとめ処理と KV のページ化 → 5 の残り | 数週 |
| D | 7 起動の回数、8 KV の可逆圧縮（まず指数の分布を測る） | 研究を含む |

A は全モデルに効き、B と C の前提（2）を含むので最初に行う。SPEC_32 の 5（MTP）は B の土台の上に作る。

## 4. 共通の基準

* parity の経路（`LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0`）は変えない。`tests/test_arch_vs_hf.py` が通り続ける。
* 新しい経路にはすべて `LZLLM_*` の切り替えを付ける（`LZLLM_DECODE_ATTN`、`LZLLM_SPEC`、`LZLLM_BATCH` など）。
* 融合あり・なしの比較は SPEC_41 §7 と同じ方法（teacher-forced の argmax の一致と平均 KL）。
* 速度は §2.6 の文脈ごとの bench で、短い文脈と長い文脈の両方を報告する。

## 5. 効果の見込みのまとめ（Qwen3-8B `ZN4-RS`、RX 7900 XTX）

| 状況 | 今 | A の後 | B の後（受理 2.5 token/step を仮定） |
| :-- | --: | --: | --: |
| 短い文脈の decode | 62 Tok/s | 62 Tok/s | 約 130 Tok/s |
| 32k の文脈の decode | 18 Tok/s | 約 45 Tok/s | 約 90 Tok/s |
| API の同時 4 要求の合計 | 約 62 Tok/s（直列） | 同じ | C の後: 約 200 Tok/s |

B と C の数字は、§2.2 の目標（M ≤ 8 で M = 1 の 1.1 倍以内）が達成できたときの見込み。

## 6. 計測に使ったスクリプト

セッションの作業用の場所に置いた（リポジトリには入れていない）。§2.6 で bench に取り込む。

* `mb.py`: `F.linear` の M = 1〜8 と、SDPA の decode の L ごとの時間。
* `ctxdecode.py`: 実モデルで、prefill なしに位置だけ変えて `eng.step` の時間を測る（KV の中身は速度に関係しない）。
* `genvsbench.py`: step を回すだけ・argmax の同期あり・`generate_ids`（温度 0 / 0.7）の比較。
* `multitok.py`: `eng.forward(T token)` の T = 1〜16 の時間。

すべて `systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=2G` の中で実行した。

## 7. 進み具合

| 項目 | 状態 | 仕様 |
| :-- | :-- | :-- |
| 6 計測: 文脈の位置ごとの bench（`lzllm bench --at`） | 完了。BF16 の比較対象の Triton GEMV は未着手 | SPEC_43_bench_ctx.md |
| 1 decode attention（split-K、1 回の起動） | 完了。Qwen3-8B `ZN4-RS` の 32k の decode 15.8 → 36.5 Tok/s（RX 7900 XTX）、gpt-oss-20b 45 → 65、Qwen3-0.6B 29 → 100。短い文脈でも遅くならない | SPEC_44_decode_attention.md |
| 2 M = 2〜16 の fused GEMV | 一部。R9700 は T = 2〜8 の forward が T = 1 の 1.05 倍（目標達成）、RX 7900 XTX は 1.5 倍（前は 1.8〜1.9 倍、目標 1.2 倍）。batch invariance は見送り | SPEC_45_small_m_gemv.md |
| 3 先読み（土台 + n-gram の下書き） | 完了（dense と MoE。Qwen3.5 / Qwen4 は対象外）。Qwen3-8B のコードの書き換え 3.6〜4.9 倍、要約 1.25〜1.55 倍、自由な文章 0.97〜1.03 倍。gpt-oss-20b の要約 1.2〜1.3 倍。下書きの長さは計測した forward の時間と受理の率で選ぶ。MoE の T = 2〜16 は grouped GEMV に。小さいモデルの下書きは起動の負荷のため見送り | SPEC_46_speculative_decoding.md |
| 5 API の logprobs | 完了（chat / completions、stream あり / なし、上位 20 まで） | SPEC_47_logprobs.md |
| 4 複数系列のまとめた decode・KV の枠・要求をまたぐ先頭のキャッシュ | 完了（ページではなく系列ごとの KV の枠、`--seqs`、`auto` は 4 まで）。Qwen3-8B `ZN4-RS` の 8 要求の合計 342.1 Tok/s（R9700、1 要求の 6.90 倍）、289.0 Tok/s（RX 7900 XTX、4.78 倍）。4 要求では 3.16 倍 / 2.22 倍。Qwen3.5 / Qwen4 は枠 1 つ、fused 経路のない Llama 系は枠を先頭のキャッシュにだけ使う | SPEC_48_batched_decode.md |
| 5 API の n > 1・tools | 完了（n は 16 まで、要求ごとに 1 生成で batch。tools は Hermes / GLM / Mistral / harmony / Llama JSON の形式、stream あり、`tool_choice`） | SPEC_49_api_tools_n.md |
| 5 API の構造化出力（`response_format`） | 完了（json_object / json_schema。マスクはフロントエンドで GPU と重ねて作る。Qwen3-8B の decode 49.4 → 49.0 Tok/s、Qwen3-0.6B 112.3 → 104.6 Tok/s） | SPEC_50_structured_output.md |

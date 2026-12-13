# 仕様 #48: 複数の系列のまとめ処理と、系列ごとの KV（SPEC_42 §2.4、段階 C）

2026-12-13 作成。

## 0. 目的と範囲

今の `serve.py` は GPU の作業を 1 要求ずつ流し、KV キャッシュは 1 本だけ持つ。API に 2 人がつなぐと、

* 一方の生成が終わるまで他方は待つ（合計の速度が 1 系列の速度のまま）
* 交互に使うと、毎回プロンプトの全体を prefill し直す

この仕様では、

1. KV を **系列の枠（slot）** に分け、複数の会話の KV を同時に持つ（要求をまたぐ先頭のキャッシュ）
2. 動いている系列の decode を **1 回の forward にまとめる**（M = 2〜16 の fused GEMV、SPEC_45 を使う）
3. `serve.py` の GPU の係を、要求を受けて系列を出し入れする **scheduler** に置き換える

を行う。重みは 1 回読めば B 行に使えるので、decode が帯域で決まる範囲では、合計の速度が系列の数に近い倍率で伸びる。

対象: full attention の KV を持つエンジン（dense の `Engine`、MoE の `EngineMoE`: Qwen3 / Llama / Mistral / Gemma 3 / OLMo-2 / Granite / SmolLM3 / Qwen3-MoE / Mixtral / gpt-oss / GLM-4-MoE）。Qwen3.5 / Qwen4（DeltaNet の状態）は枠 1 つのまま（今と同じ動き）。

## 1. ページではなく「枠」にした理由

SPEC_42 §2.4 はページ単位の KV（16 token ごとの表）を想定していた。調べた結果、この段階では系列ごとに連続した領域（枠）にした。

* prefill の attention（SDPA、`is_causal` / mask）、HF parity の経路、Gemma 3 / gpt-oss の eager の attention、`qkv_rope` の書き込みは、どれも **連続した `[KV, ctx, hd]` の KV** を前提にしている。ページにすると、これらを全部ページの表を読む kernel に書き換えることになり、parity の経路（SDPA のまま、AGENTS.md §1）を保てない。
* 枠なら、各枠は今と同じ形・同じ stride の `[KV, ctx, hd]` の view なので、1 系列の forward（prefill、先読みの検証、bench）は **コードも数値も今と同じ**。まとめた decode の 2 つの kernel（`qkv_rope` と `decode_attention`）だけが「行ごとに枠と位置を引く」形になる。
* 共通の先頭（システムプロンプト、`n > 1` の同じプロンプト）は、ページの共有の代わりに **KV の先頭をほかの枠からコピー** する。コピーは 1 token あたり `2 × 層 × KV × hd × 2 B`（Qwen3-8B で 147 KB）で、4k token でも 1 ms 未満。

代わりに失うもの: 枠はどれも `ctx` 分を確保するので、短い会話が多いとメモリの使い方が悪い。必要になったらページ化を別の仕様で考える（記録: §7）。

## 2. KV の形と枠の選び方

* 層ごとの KV: `K, V : [S, KV, ctx, hd]`（S = 枠の数、`seqs`）。枠 s の view `K[s]` は今の `[KV, ctx, hd]` と同じ。
* 枠ごとに「KV が持っている token 列」を覚える（今の `Engine.tokens` を枠ごとに）。`Engine.tokens` / `Engine.kv` は「今使っている枠」のものを指す（`use_slot(s)`）。1 系列の API（`generate_ids`、`forward`、`bench`、テスト）は今のまま動く。
* 新しい要求の枠の選び方:
  1. 空いている枠のうち、要求の token 列と共通の先頭が最も長いもの。同じなら最後に使ったのが最も古いもの（LRU）。
  2. ほかの枠（動いているものも含む）に、選んだ枠より長い共通の先頭があれば、その分の KV を選んだ枠にコピーする。動いている枠の `[0, len(tokens))` は書き換わらない（追記と、先読みの `len(tokens)` 以降の書き直しだけ）ので、コピーしてよい。
  3. 共通の先頭は、今と同じく最後の 1 token を残す（その logits が要る）。
* `reset` はすべての枠を忘れる。
* 枠の数: `load` の引数 `seqs`（既定 1、上限 16）。`"auto"` は、枠 1 つのときと同じ置き方（host に逃がす層の数が増えない）で入る範囲で最大 4。`lzllm api` は `auto`、TUI は 1。`placement` は KV を `seqs` 倍で数える。

## 3. まとめた decode

### 3.1 forward

`Engine.forward_batch(toks, slots, pos) -> logits [B, V]`: B 系列の最後の token（系列 b は枠 `slots[b]` の位置 `pos[b]`）を 1 回の forward で流す。

* embedding、norm、線形層、MLP、MoE は行ごとの計算なので、そのまま B 行で流す（線形層は M = B の fused GEMV、MoE は T × k の grouped GEMV）。
* `Layer.forward` の `pos0` に、int の代わりに `Batch`（行ごとの位置と枠の、GPU ごとの int32 tensor）を渡す。融合あり（`forward_fused`、`forward_gemma3_fused`、`forward_gptoss_fused`）の経路だけが受け付ける。
* `ops.qkv_rope`: 行 t の位置 `POS[t]` の cos / sin、書き込み先は枠 `SLOT[t]` の位置 `POS[t]`。
* `ops.decode_attention`: grid `(KV, 分割, B)`。program `(g, s, b)` は系列 b の枠の K / V を読み、b の位置までを見る（窓・sink もそのまま）。分割の長さは B の中で最も長い系列で決め、短い系列の余った分割は何もしない（部分の和 0 として 2 段目で混ざる）。workspace と完了の数え上げは `(b, g)` ごと。
* 使える条件: `LZLLM_FUSED_OPS=1`、`LZLLM_FUSED_MAX_M > 0`、`LZLLM_DECODE_ATTN=1`、エンジンが枠に対応、`LZLLM_BATCH != 0`。条件を満たさないときは、枠は先頭のキャッシュにだけ使い、生成は 1 系列ずつ（今と同じ）。
* HIP Graphs（`LZLLM_GRAPHS=1`、既定で無効）は枠 0 の KV を捕らえるので、`seqs > 1` では使わない。

### 3.2 数値

* 1 系列の forward は今と bit 単位で同じ（枠の view は同じ形と stride）。
* まとめた forward の各行は、1 系列で流した場合と **bit 単位では一致しない**: M = B の GEMV は M = 1 と和の順序が違い（SPEC_45 §5: batch invariance は見送った）、attention の分割の長さも B の中で最長の系列で決まる。差は丸めの範囲（SPEC_41 §7 と同じ teacher-forced の比較で確かめる）。温度 0 の出力が、同時に動いている要求によって途中から変わることはある。`seed` を付けた要求も同じで、同じ条件（1 つで動く / まとめて動く、先読みの有無）なら同じ出力になるが、ほかの要求と同時に動くと、まとめた step（先読みなし、M = B）になって乱数の使い方と丸めが変わる。vLLM などと同じ性質で、README に書く。分布は変わらない。

### 3.3 先読みとの関係

動いている系列が 1 つのときは、今の先読み（SPEC_46）をそのまま使う。2 つ以上のときは、まとめた decode（1 系列 1 token）にする。系列ごとの n-gram と受理の率（`Policy`）は保つので、1 つに戻れば先読みを続ける。

## 4. scheduler（`serve.py`）

GPU の係のスレッドが、次を繰り返す。

1. 届いた要求を受け取る（動いている系列があれば待たない）。`generate` は待ち行列へ、ほかの GPU の op（`load`、`bench`、`compress` など）は「単独で動かす op」の行列へ。
2. 単独で動かす op が待っていれば、新しい `generate` は入れず、動いている系列が終わるのを待ってから、その op を動かす（届いた順を保つ）。
3. prefill 中の系列がなく、待ち行列に `generate` があり、空いた枠があれば、§2 で枠を選んで prefill を始める。prefill は `PREFILL_CHUNK`（1024 token）ずつで、その合間に動いている系列の decode を 1 回ずつ進める（長いプロンプトが来ても、ほかの系列が止まらない）。prefill が終わった系列は動いている系列に入る。
4. 動いている系列それぞれについて、出せる token を送り（停止・取り消し・長さの判定は今と同じ）、終わった系列は `done` を返して枠を空ける。
5. 残った系列を 1 回進める: 1 つなら 1 系列の step（先読みあり）、2 つ以上なら `forward_batch`。

* 系列ごとに乱数の生成器を持つ（`seed` があればそれで初期化、なければ全体の乱数から）。今の全体の `torch.manual_seed` は使わない。
* `status` の `running` は動いている要求（`generate#conn.id` をカンマでつなぐ）、`queued` は待っている要求の数。`cached_tokens` は全部の枠の合計、新しく `seqs` と `slots`（枠ごとの token 数）を返す。
* 取り消し: 待っている要求はその場で `reason: "cancel"` の `done`（今と同じ）。動いている系列は次の step の前に止まる。
* `generate` の結果（`done`）の形は今と同じ。

## 5. 不変条件

* HF parity の経路（`LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0`）は今と同じ（まとめた decode は使わない。枠は先頭のキャッシュだけ）。
* `seqs = 1` では、生成の token 列・速度・メモリが今と同じ（scheduler は 1 系列ずつ流す）。
* 枠の KV はどれも `ctx` 分を確保する。KV の位置は `ctx` を超えない（今と同じ判定）。
* 切り替え: `LZLLM_BATCH=0`（まとめた decode を使わない）。

## 6. 検証

* `tests/test_ops.py`: `qkv_rope` の batch（行ごとの位置・枠）が、1 行ずつの呼び出しと bit 単位で同じ。`decode_attention` の batch（B = 1〜8、長さの違う系列、窓、sink、GQA の比）が、系列ごとの呼び出しと丸めの範囲で一致し、分割が同じになる長さでは bit 単位で同じ。
* `tests/test_batch.py`（実モデル、Qwen2.5-0.5B など）:
  * 枠 1 で生成した token 列が、枠 0 と同じ（view の形が同じ）。
  * `forward_batch` の各行の logits が、1 系列の forward と丸めの範囲で一致（最大の差、argmax の一致）。位置と枠がばらばらの系列で。
  * 先頭のコピー: 枠 0 で prefill した KV を枠 2 にコピーし、続きを生成すると、枠 0 で生成したものと同じ token 列。
* `tests/test_serve.py`: `seqs = 3` で同時に 3 要求を流し、すべて完了し、1 本ずつ流したときと先頭の token が一致（温度 0）。交互に 2 つの会話を流すと、2 回目からは `cached_tokens` がプロンプトのほぼ全体になる。動いている要求の取り消しが、ほかの要求を止めない。
* 速度: `tests/bench_batch.py`（API を通さず serve に直接 1 / 2 / 4 / 8 要求を同時に流す）で、合計の Tok/s と 1 要求あたりの Tok/s を測る。Qwen3-8B `ZN4-RS` で 4 要求の合計が 1 要求の 3 倍以上を目標。

### 6.1 結果

すべて通過（`tests/test_ops.py` は 2 GPU とも bit 単位で同じ。`tests/test_batch.py` は Qwen2.5-0.5B・gemma-3-1b・gpt-oss-20b・Qwen3-0.6B・OLMo-2。gpt-oss の `forward_batch` の差は最大 2.5e-2 で、許容を 5e-2 に、argmax は一致）。

`tests/bench_batch.py`、Qwen3-8B `ZN4-RS`、ctx 4096、それぞれ 256 token、greedy、先読みなし。合計 = 全 token / prefill を含む経過時間:

| GPU | 1 要求 | 2 | 4 | 8 |
| :-- | --: | --: | --: | --: |
| R9700 | 49.6 | 93.1（1.88 倍） | 156.7（3.16 倍） | 342.1（6.90 倍） |
| RX 7900 XTX | 60.4 | 81.3（1.35 倍） | 134.1（2.22 倍） | 289.0（4.78 倍） |

R9700 は 4 要求で目標の 3 倍を超えた。RX 7900 XTX は M = 2〜8 の GEMV が M = 1 の約 1.5 倍かかるため（SPEC_45）2.22 倍にとどまる。

## 7. 記録（この段階でやらないこと）

* ページ単位の KV（§1）。
* 2 GPU の層の分割で、片方が待つ間にもう片方が別の系列を進める pipeline（SPEC_42 §2.4 の 3 つ目）。今のまとめた decode でも 2 GPU の両方が B 行を流すが、交互に休む点は同じ。
* まとめた decode の中での先読み（系列ごとに下書きの長さが違う、検証の行が可変）。

# 仕様 #44: decode の attention の kernel（split-K）

対象: `lzllm/kernels/ops.py`（`decode_attention`、新規）、`lzllm/model.py`（`forward_fused`、`forward_gemma3_fused`、`forward_gptoss_fused`）、`lzllm/qwen35.py`（full attention の層）、`tests/test_ops.py`。計画: SPEC_42 §2.1（段階 A）。

## 1. 目的と範囲

decode の attention は `F.scaled_dot_product_attention`（SDPA）で、帯域を 46〜137 GB/s しか使えない（SPEC_42 §1.2）。Qwen3-8B `ZN4-RS`（RX 7900 XTX）の decode は、位置 512 の 57.9 Tok/s から 32k で 13.9 Tok/s に落ちる（SPEC_43 の bench、256 token の連続）。gpt-oss の `sink_attention`（SPEC_41 §7）は 1 head に 1 program で L を順に 3 回読むので、長い文脈では同じかそれより悪い。

KV を帯域いっぱいで読む kernel に置き換え、長い文脈の decode を重みの読み出しの時間に近づける。

範囲:

* 融合あり（`LZLLM_FUSED_OPS=1`）の層: 通常（Qwen2 / Qwen3 / Llama / Mistral、Qwen3-MoE / Mixtral / GLM-4-MoE）、Gemma 3（窓、`query_pre_attn_scalar`）、gpt-oss（sink、窓）、Qwen3.5 の full attention の層（gate は kernel の外）。
* T = 1 の decode と、T × REP ≤ 64 の少ない token（先読みの検証、SPEC_42 §2.3 の前提）。
* 範囲外: 長いプロンプトの prefill（SDPA のまま）、Qwen4 の indexed attention（選択の mask が任意の形）、parity の経路（`LZLLM_FUSED_OPS=0` は SDPA / eager のまま）。

## 2. 計算

入力: `q [H, T, hd]`（`qkv_rope` の出力、RoPE と QK-norm は済み）、キャッシュ `kc, vc [KV, ctx, hd]`（この step の k / v は書き込み済み）、`pos0`、窓 `W`（0 = なし）、`scale`、sink の logit `sinks [H]`（なければ None）。出力: `o [T, H * hd]` BF16。

query t（位置 i = pos0 + t）が見る key: `max(0, i − W + 1) ≤ j ≤ i`（W = 0 なら 0 ≤ j ≤ i）。HF の Gemma 3 と gpt-oss の窓の定義と同じ。

### 2.1 split-K（1 回の起動）

grid = (KV, S)。program (g, s) は kv head g の key の区間 s を受け持ち、そこを共有する query の行（T × REP 行、REP = H / KV、行 r = t × REP + rep）をまとめて計算する。K / V の各ブロックは 1 回だけ読む。

* 行を MP = max(16, 2 のべき乗) にそろえ、`tl.dot`（BF16 の入力、fp32 の累積）で s = q kᵀ × scale。
* 行ごとの可視の範囲の外は除き、online softmax（fp32 の最大 m、和 l、累積 acc = Σ p v、p は BF16 にして `tl.dot`）。
* key が SPLIT_MIN（256）以下なら S = 1 で、その program がそのまま出力する。
* それより多ければ、program の数が約 512 になるように区間の長さ CH を選ぶ（下限 256、ブロックの倍数）。S = ⌈(key の範囲) / CH⌉。

### 2.2 まとめ（同じ起動の中）

S > 1 のとき、各 program は部分の結果 m、l [KV, S, MP] と acc [KV, S, MP, hd]（fp32）を作業用の buffer に書き、kv head ごとの計数 `CNT[g]` に atomic に 1 を足す（acq_rel、GPU の範囲）。最後に終えた program（足す前の値が S − 1）が S 個の部分をまとめ、計数を 0 に戻す。

まとめ: M = max(m_s)、den = Σ l_s e^(m_s − M)、acc = Σ e^(m_s − M) acc_s。sink があれば M' = max(M, sink)、den に e^(sink − M') を足す。o = acc / den を BF16 で書く。

起動を 2 回（区間の計算とまとめ）に分けると、CPU の負荷が 1 回の約 2 倍（50 us 対 25 us、SDPA は 24 us）になり、小さいモデルの decode（CPU で律速）が遅くなるため、1 回にした。

### 2.3 丸め

* softmax は fp32 で、eager の BF16 の途中の丸め（gpt-oss の `a = bf16(s − max)`、`p = bf16(...)`）は再現しない。区間ごとの最大で計算するため、全体の最大を使う丸めは再現できない。fp32 の方が正確で、差は teacher-forced の比較（§5）で確かめる。
* SDPA との差は fp32 の和の順序と、p を BF16 にして V に掛けることだけ（flash 系の SDPA と同じ）。

## 3. 不変条件

* parity の経路（`LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0`）は変えない。
* `LZLLM_DECODE_ATTN=0` で今の経路（SDPA と `sink_attention`）に戻る（同じ結果）。
* 作業用の buffer（fp32、KV × S × MP × (hd + 2)）と計数（int32）は GPU ごとに 1 つ持ち、足りないときだけ大きくする（decode の 1 step ごとに確保しない）。S は約 512 / KV + 1 以下なので、MP = 16、hd = 128 で約 4.5 MiB。
* 計数は 1 回の起動の中で 0 に戻るので、同じ GPU の同じ stream で順に呼ぶ限り次の呼び出しに残らない（decode は GPU ごとに 1 本の stream）。
* 位置の範囲（i ≤ ctx − 1）は呼び出し側が守る（今と同じ）。

## 4. 使う条件

`decode_attention` を使うのは、融合ありの層で T × REP ≤ 64 のとき。それ以外（長いプロンプト）は今の SDPA の経路。

## 5. 検証

* `tests/test_ops.py`: SDPA（窓は mask 付きの SDPA、sink は `Layer.attn_gptoss`）との比較。L = 1、63、64、65、1,000、4,096、32,768、REP = 1 / 4 / 8、hd = 64 / 128 / 256、T = 1 / 3 / 16、窓あり・なし、sink あり・なし、pos0 > 0。誤差の基準は BF16 の 1〜2 ulp 程度（最大の相対誤差 2e-2、平均 2e-3 以下）。
* 小さいランダムなモデル: `tests/test_gptoss.py`、`tests/test_glm4moe.py`、`tests/test_arch_vs_hf.py`（parity の経路で変わらない）、融合ありの `tests/test_qwen35.py`。
* 実モデル: teacher-forced の argmax の一致と平均 KL（SPEC_41 §7 と同じ）を、Qwen3-8B と gpt-oss-20b の長い文脈（4k 以上）で。
* 速度: `lzllm bench --ctx 32768 --at 4096,16384,32768`（SPEC_43）で、Qwen3-8B `ZN4-RS`（RX 7900 XTX / R9700）、gpt-oss-20b、Gemma-3-1B。目標は 32k で今の 2 倍以上。
* 切り替え: `LZLLM_DECODE_ATTN=0`（今の経路）、`LZLLM_DECODE_ATTN_SPLIT_MIN`（区間に分け始める key の数、既定 256）。

## 6. 結果（2026-12-09）

### 6.1 kernel 単体（GPU の時間、`torch.cuda._sleep` で GPU を止めている間に 50 回を積んで測る）

設定を GPU ごとに探した（KV のキャッシュは層ごとに別のテンソルにして、64〜96 MB の最後の段のキャッシュに載らないようにした）。

* ブロック BL: hd ≤ 64 は 32、hd 128 / 256 は 16。warp: hd 256 は 4、それ以外は 2。
* program の数は約 512、区間の下限 256（短く細かい区間は、まとめる program の負荷が増えて遅い）。

| 形（decode、T = 1） | L | SDPA | 新しい kernel |
| :-- | --: | --: | --: |
| H 32 / KV 8 / hd 128、R9700 | 32,768 | 1,176 us | 247 us（約 540 GB/s） |
| 同、RX 7900 XTX | 32,768 | 1,153 us | 250 us（約 540 GB/s） |
| H 64 / KV 8 / hd 64（gpt-oss）、R9700 | 32,768 | 826 us（`sink_attention` 643 us） | 134 us |
| H 8 / KV 1 / hd 256（Gemma 3）、RX 7900 XTX | 32,768 | — | 127 us |
| H 32 / KV 8 / hd 128、両 GPU | 128〜512 | 9〜21 us | 9〜19 us |

CPU の負荷（1 回の呼び出し）は約 25 us で SDPA（約 24 us）と同じ。起動を 2 回に分けた最初の版は約 50 us で、小さいモデルの decode が遅くなった（§2.2）。

位置 `pos0` などの整数を Triton が 16 の倍数かどうかで特殊化すると、decode が進むたびに新しい組み合わせのコンパイルが起き、最初の数百 token が遅くなった（Gemma-3-1B の bench で 59 → 40 Tok/s）。毎 step 変わる整数（`pos0`、`W`、`j_start`、`CH`、`S`）は `do_not_specialize` にした（コンパイルは 1 回）。

### 6.2 正しさ

| 検証 | 結果 |
| :-- | :-- |
| `tests/test_ops.py`（両 GPU）、fp32 の attention と比べる | 12 通り（L = 1〜32,768、T = 1〜16、REP = 1〜8、hd 64 / 128 / 256、窓あり・なし）で最大の相対差 2〜3e-3、SDPA と同じ（BF16 の出力の丸めの分） |
| 同、sink あり（gpt-oss の 6 通り） | fp32 との差 1.7〜2.6e-3。eager（`attn_gptoss`、BF16 の途中の丸め）は 3.3e-3〜6.3e-2 |
| parity の経路（`test_arch_vs_hf.py`、`test_gptoss.py`、`test_glm4moe.py`、`FUSED_OPS=0`） | 変わらず全項目が通る |
| `test_glm4moe.py`（`FUSED_OPS=1 FUSED_MAX_M=16`） | teacher-forced の 24 step がすべて融合なしと 5e-2 以内 |
| `test_gptoss.py`（同） | eager の丸めの attention（`LZLLM_DECODE_ATTN=0` と同じ）では融合なしと 100 % 一致。新しい kernel では 88〜92 %（差は全 step で約 1.5e-2、うち 3 step で expert の選択が入れ替わって 0.3〜0.4）。テストを 2 つに分けた（前者 ≥ 90 %、後者 ≥ 80 %） |
| `test_qwen35.py`（融合あり） | 全項目が通る |
| gpt-oss-20b、6,078 token のプロンプトの後の teacher-forced 128 step、parity の経路と比べる | 新: argmax 98.4 %、KL 平均 2.0e-3。旧（`LZLLM_DECODE_ATTN=0`）: 98.4 %、2.2e-3 |
| Qwen3-8B `ZN4-RS`、6,020 token、同じ方法 | 新: 99.2 %、8.2e-4。旧: 99.2 %、6.6e-4 |

`tests/test_qwen4.py` は transformers の main が要り、この環境では動かない（Qwen4 の indexed attention はこの変更の範囲外）。

### 6.3 速度（`lzllm bench --ctx 32768 --at 4096,16384,32768`、`LZLLM_DECODE_ATTN=0 / 1` を交互）

計測の途中から、別のアプリ（ゲーム、CPU 約 190 %）が動いていた。旧と新は同じ条件で交互に測ったので比は比べられるが、絶対値は空いたマシンより低い（Qwen3-8B の位置 512 は README の 61.7 に対して約 51 Tok/s）。README / web は空いたマシンで測り直してから更新する。

| モデル | GPU | 位置 512 付近 | 4,096 | 16,384 | 32,768 |
| :-- | :-- | --: | --: | --: | --: |
| Qwen3-8B `ZN4-RS` | RX 7900 XTX | 51.4 → 51.3 | 41.1 → 49.3 | 24.4 → 42.3 | 15.8 → **36.5** |
| Qwen3-8B `ZN4-RS` | R9700 | 48.5 → 48.8 | 40.0 → 47.2 | 24.7 → 40.4 | 16.4 → **34.9** |
| gpt-oss-20b `ZN4-RS` | R9700 | 66.5 → 65.6 | 66.2 → 65.9 | 56.4 → 64.6 | 45.3 → **65.0** |
| Gemma-3-1B-it `ZN4-RS` | R9700 | 60.2 → 70.7 | 57.1 → 71.3 | 55.0 → 69.6 | 56.2 → **70.7** |
| Qwen3-0.6B `ZN4-RS` | R9700 | 96.4 → 106.0 | 98.0 → 103.5 | 52.7 → 107.2 | 28.6 → **100.1** |

単位は Tok/s（旧 → 新）。32k の decode は Qwen3-8B で 2.2〜2.3 倍、Qwen3-0.6B で 3.5 倍。短い文脈でも遅くならない（Gemma 3 は窓の層の mask を作らなくなった分 1.2 倍）。

# 仕様 #41: decode の CPU 負荷を減らす（Triton の起動キャッシュ）

対象: `lzllm/kernels/launch.py`（新規）、`lzllm/kernels/{zn4,eh,ops,kquant,hc,deltanet}.py`（起動するカーネルを包む、デバイスの切り替え）、`lzllm/model.py` / `lzllm/moe.py` / `lzllm/engine.py`（融合経路を Gemma 3・MoE に広げる、§5・§7）。計画: SPEC_32 の 2（圧縮したままの計算の速度）。

## 1. 背景（計測、R9700 + RX 7900 XTX、ROCm 7.2、Triton 3.8）

decode の 1 step を「CPU がカーネルを積み終わるまで」と「その後 GPU の完了を待つ時間」に分けると、EH v2 の復号が重いモデル以外はすべて CPU が律速だった。

| モデル | 積み終わるまで | GPU 待ち |
| :-- | :-- | :-- |
| Qwen3-0.6B speed | 12.9 ms | 0.7 ms |
| Qwen3-8B speed | 18.6 ms | 2.0 ms |
| Qwen3-8B capacity | 25.8 ms | 31.1 ms |
| gpt-oss-20b speed | 29.2 ms | 1.7 ms |
| Gemma 3 1B speed | 31.4 ms | 1.1 ms |
| Qwen4-35B-A3B balanced | 70.2 ms | 1.3 ms |

Triton の `kernel[grid](...)` は 1 回で約 33 µs の CPU を使い、そのうち 17 µs が引数の特殊化の計算（binder）だった。コンパイル済みのカーネルを直接起動すれば約 6 µs。さらに各カーネルの呼び出しが毎回 `torch.cuda.device(...)` に入る（1.7 µs）。

HIP Graphs で起動をまとめる案は使えない。ROCm 7.2 + torch 2.14.1 では、hipBLAS だけでなく Triton だけのグラフでも、再生を繰り返すと落ちる（Triton の GEMV 200 個 × 3000 回、Triton と要素ごとの演算の混在 20 個 × 500 回でコアダンプ。50 個 × 500 回は通る）。`tests/repro_hipgraph_crash.py` の結論（既定で無効）は変えない。

## 2. 起動キャッシュ（`launch.fast`）

起動する Triton カーネルを `Fast` で包む（中から呼ばれる `@triton.jit` の補助関数は包まない）。呼び出し方は `kernel[grid](*args, **kw)` のまま。

* キー: 現在のデバイス、キーワード引数（constexpr と `num_warps` など、呼び出し側の順のまま）、位置引数ごとの特殊化。Triton が特殊化に使うものを全部含める:
  * テンソル: dtype、`data_ptr % 16 == 0`、記憶領域が 2 GiB 以下（AMD の buffer ops、Triton の `S`）。テンソルに属性として覚えておく（重みは毎回同じオブジェクト）。
  * 整数: `== 1`、`% 16 == 0`、32 ビットに入るか、`>= 2**63`。
  * そのほか: bool の値、float、None、値そのもの。
* 当たり: 位置引数・キーワード・既定値を Triton と同じ順に並べ、`CompiledKernel.run` で起動する。
* 外れ: Triton のふつうの経路（コンパイル、Triton 自身のキャッシュ）で起動し、結果を覚える。
* `LZLLM_FAST_LAUNCH=0`: 包む前と同じ起動。`LZLLM_FAST_LAUNCH_CHECK=1`: 毎回 Triton の経路でも引き、違うコンパイル済みカーネルになるならエラー（テスト用）。

デバイスの切り替え: `launch.on(device)` は、そのデバイスがすでに現在のデバイスなら何もしない。

## 3. 不変条件

* 起動するカーネルと引数は包む前と同じ。結果はビット単位で同じ（同じコンパイル済みカーネル、同じ引数）。
* テンソルの記憶領域を後から変える（`resize_` / `set_`）ものを起動に渡さない。

## 4. 検証

| 検証 | 基準 |
| :-- | :-- |
| `LZLLM_FAST_LAUNCH_CHECK=1` でカーネルの全テスト・`test_host_experts`・`test_kquant`・`test_offload_dual`・`test_arch_vs_hf`（`LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0`） | すべて通り、キーの衝突なし |
| 1 回の起動の CPU 時間（`zn4.matmul` 1024×1024） | 47 µs → 25 µs 前後 |
| decode の「積み終わるまで」 | 下がる。`lzllm bench` の decode が下がらない |

## 5. この後（同じ項目 2 の続き）

起動の回数そのものを減らす: Gemma 3（融合した演算を使わない経路で 1 層に約 70 回の小さな演算）、Qwen4（1 step 約 800 回の Triton と約 300 回の hipBLAS）。

## 6. 結果（2026-12-08、`lzllm bench --ctx 4096`、2 回ずつ交互）

| モデル | 変更前 | 起動キャッシュ | + 融合経路 |
| :-- | :-- | :-- | :-- |
| Qwen3-0.6B speed | 65.2 / 63.6 Tok/s | 89.2 / 87.9 | — |
| Qwen3-8B speed | 51.8 / 50.1 | 61.8 / 61.3 | — |
| gpt-oss-20b speed | 35.6 / 35.7 | 36.5 / 38.0（再計測 40.2 / 39.3） | 79.8 / 79.2 |
| Qwen4-35B-A3B balanced | 13.7 | 18.3 | — |
| Gemma-3-1B-it speed / capacity | 27.1 / 27.4 | 32.1 | 60.9 / 59.7、capacity 61.4 / 61.6 |
| Gemma-3-12B GGUF Q4_K_M | — | 19.2 | 39.2（greedy 128/128 が融合なしと同一） |
| Qwen3-30B-A3B GGUF Q2_K | — | 20.5 | 32.0 |
| GLM-4.5-Air GGUF Q2_K | — | 18.7 / 19.0 | 22.1 / 21.9（greedy 128/128 が融合なしと同一） |

* 起動キャッシュ: `LZLLM_FAST_LAUNCH_CHECK=1` でカーネルの全テスト、`test_host_experts`、`test_kquant`、`test_offload_dual`、`test_arch_vs_hf`（126 項目）が通り、キーの衝突なし。
* Gemma 3 の融合経路（`Layer.forward_gemma3_fused`）: `tests/test_ops.py` で新しいカーネル（fp32 重みの norm、sandwich、Gemma の QK-norm、`gelu_mul`）は eager とビット単位で一致（sandwich の後半の norm だけ T = 1 で 4096 要素中 1 要素が fp32 の和の順の違いで 1 bit ずれる）。greedy は融合なしと 35〜72 token 目から分かれる（既存の Qwen3-0.6B の融合経路でも 99 token 目から分かれる。HF とビット一致させる経路は `LZLLM_FUSED_OPS=0` のまま）。
* Qwen3-MoE / Mixtral の attention も融合経路（`FUSED_MOE`、MLP は routed experts）。greedy は融合なしと 67 token 目から分かれる。
* 小さい raw BF16 の GEMV を Triton にする案は、hipBLAS より速くならなかった（単体では 12〜23 µs）ので入れていない。

* gpt-oss・GLM の「起動キャッシュ」の列は `LZLLM_FUSED_OPS=0` で測った（この 2 つは融合経路を持たなかったので、変更前の経路と同じ）。gpt-oss の「再計測」と gpt-oss・GLM の融合経路は、ほかの負荷のないときに融合あり・なしを交互に 2 回ずつ測った値（`--gpus` 指定なし）。

## 7. gpt-oss と GLM-4-MoE の融合経路（2026-12-08）

`model.FUSED_MOE` に GLM-4-MoE と gpt-oss を加えた（q|k|v はホストで結合してから GPU へ送る。`LZLLM_FUSED_OPS=0` で無効）。

* GLM-4-MoE: `forward_fused` をそのまま使う。`qkv_rope` に部分 RoPE（`ROT`）を足した。各 head の先頭 ROT 次元だけを回し、残りは QK-norm の後そのまま。cos / sin の表が head より狭いと自動で使う。`tl.arange` の制約から、ROT / 2 と head_dim − ROT が 2 のべき乗のときだけ融合する（`ops.rope_fusable`。外れたら融合なし）。ROT = head_dim のときの起動は前と同じ（キーワードを渡さない）。
* gpt-oss（`Layer.forward_gptoss_fused`）: fp32 重みの norm（`rmsnorm(f32w=True)`）、bias 付きの結合 q|k|v、`qkv_rope`（QK-norm なし）、decode の attention を 1 カーネル（`ops.sink_attention`）、残差と次の norm を 1 カーネル。prompt（T > 1）の attention は eager のまま（`Layer.attn_gptoss` に切り出し、HF とビット一致させる経路と共有）。
  * `sink_attention`: 1 query head に 1 program。丸めの段は eager と同じ（s = bf16(q·k)、bf16(s · scale)、sink を加えた最大を引いて bf16、exp / 和を bf16、p·V を bf16）で、fp32 の和の順だけが違う。キーを 3 回読む（最大・和・p·V）。sliding layer は j0 = L − W から先がすべて見えるので、T = 1 では mask を作らない（eager でも mask は 0 を足すだけ）。
  * routed experts（decode の grouped GEMV の経路）: gate_up の bias・clamp・SwiGLU を 1 カーネル（`ops.gptoss_glu`）、down の bias と結合を `weighted_seq_sum(bias=, ids=)` の 1 カーネル。どちらも eager と同じ丸めの順。

| 検証 | 結果 |
| :-- | :-- |
| `tests/test_ops.py`（両 GPU） | 部分 RoPE（QK-norm の有無）・`gptoss_glu` は eager とビット単位で一致。bias 付きの `weighted_seq_sum` は「bias を足してから」と同一。`sink_attention` は 6 通り（sliding / full、L = 1〜3001）で 99.93〜100 % がビット一致、最大の相対差 1.1e-3 |
| `test_gptoss.py`・`test_glm4moe.py`（HF とビット一致させる経路） | 変わらず全項目が通る |
| 同じテストを `LZLLM_FUSED_OPS=1 LZLLM_FUSED_MAX_M=16` で | 全層が融合経路。同じ `FUSED_MAX_M` の融合なしのエンジンと比べ、prompt の hidden は全 token が 2e-2 以内（多くはビット一致）、teacher forcing の decode 24 step の logits がすべて 5e-2 以内 |
| gpt-oss-20b speed、teacher forcing 128 step を HF とビット一致させる経路と比べる | 融合: argmax 100 % 一致・KL 平均 1.7e-3。融合なし（`FUSED_OPS=0`、`FUSED_MAX_M=16`）: 99.2 %・1.6e-3。greedy は 4 token 目で分かれる（その位置の上位 2 つの差は 0.125 の僅差） |
| GLM-4.5-Air Q2_K | greedy 128 token が融合なしと同一 |

小さいランダムな gpt-oss（MXFP4 の重みが大きい）は、GEMV の丸めだけで expert の選択が入れ替わる（`FUSED_MAX_M=16` なら融合なしでも HF との差が最大 0.62）。そのため融合経路のテストは HF ではなく、融合なしのエンジンと比べる。

## 8. README / web（2026-12-08、`lzllm bench --ctx 4096`、2 回の平均）

| モデル | GPU | 変更前の表 | 今回 |
| :-- | :-- | :-- | :-- |
| Qwen3-8B 非圧縮 BF16 | RX 7900 XTX / R9700 | 28.3 / 28.9 Tok/s | 28.3 / 29.0 |
| Qwen3-8B `ZN4-RS` | RX 7900 XTX / R9700 | 57.9 / 48.6（2.05× / 1.68×） | 61.7 / 49.1（2.18× / 1.69×） |
| Qwen3-8B `EH v2` | RX 7900 XTX / R9700 | 17.0 / 16.8 | 17.1 / 16.8 |
| OLMo-2-1B `ZN4-RS` | R9700 | 62.4 | 77.6 |
| Gemma-3-1B-it `ZN4-RS` | R9700 | 29.4 | 66.1 |
| gpt-oss-20b `ZN4-RS` | R9700 | （なし） | 71.1 |

README / README.ja / web（ja・en、TUI のデモの数値も）を更新した。大きいモデルの非圧縮 BF16 と `EH v2` は GPU の帯域で決まるのでほぼ変わらない。サイズの列（Qwen3-8B の 14.2 GiB など）は変えていない（bench の配置の見積もりは今 `ZN4-RS` 13.0 GiB・`EH v2` 11.7 GiB を示すが、表の値と同じ測り方か確かめていない）。RTX 3070 の行は測り直していない。

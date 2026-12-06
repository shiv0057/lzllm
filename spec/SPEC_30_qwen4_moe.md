# 仕様 #30: Qwen4-MoE（Qwen/Qwen4-35B-A3B）に対応する

対象: 新規 `lzllm/qwen4.py`、`lzllm/qwen35.py`（判定・配置・エンジンの分岐）、`lzllm/kernels/deltanet.py`（出力ゲートの活性化）、`tests/test_qwen4.py`

参照実装: transformers main の `models/qwen4_moe/modeling_qwen4_moe.py`（`Qwen4MoeForConditionalGeneration`、config の `transformers_version` は 5.26.0.dev0）。インストール済みの 5.24.1 にある `qwen4_exp` は索引（indexer）の古い版なので、一致の確認には使わない。

## 1. 目的と範囲

`Qwen4MoeForConditionalGeneration` / `Qwen4MoeForCausalLM` のテキスト部分を、圧縮した重みで動かす。Qwen3.5-MoE（SPEC の qwen35）と共通の部分はそのまま使う。

| 部分 | Qwen3.5-MoE との違い |
| :-- | :-- |
| 層の並び、Gated DeltaNet、gated full attention、MoE（256 experts、top-8、shared expert） | 同じ。DeltaNet の出力ゲートだけ `output_gate_type`（Qwen4-35B-A3B は sigmoid、Qwen3.5 は SiLU） |
| 残差 | **hyper-connection**: 隠れ状態を `hc_count`（4）本並べた `[T, 4·H]` で持つ。各ブロックの前に `GatedResidual` で 4 本を混ぜて 1 本の入力を作り、出力を本ごとの重み（`2·sigmoid(...)`）で 4 本に足し戻す。入力は埋め込みを 4 回繰り返したもの、最後は `hyper_connection_mixer` で 1 本にまとめてそのまま `lm_head`（最終 RMSNorm はない） |
| RMSNorm | `group_size` つき（4 本それぞれを H 次元で正規化）、`x·(1+w)`、fp32 |
| PLE（`ple_layer_ids`、Qwen4-35B-A3B は 2 層目だけ） | 直前 2 トークンとの n-gram（2-gram・3-gram）をハッシュして、16 個の表（各約 1,000 万行 × 128）から 1 行ずつ引き、`key_proj` / `value_proj` → 4 本ごとの sigmoid ゲート → dilation 3・幅 4 の depthwise 畳み込み（SiLU）を足す |
| full attention の索引（QSA indexer） | 4 トークンごとのグループのキーの平均（RMSNorm、グループ先頭の位置の RoPE）と、4 head のクエリのスコア（ReLU、head の和）で、上位 `indexer_budget / 4` = 512 グループ（2,048 トークン）と未完成のグループを選び、選んだ位置だけで attention。2,048 トークンまでは全部選ばれるので通常の causal attention と同じ |
| MTP、画像 | 読み込まない（`mtp.*`、`model.visual.*` は `_src/` に保存して export で戻す。Qwen3.5 と同じ） |

## 2. n-gram の表（約 41 GB）

* 圧縮しない（`raw`）。1 トークンで 16 行（各 256 バイト）しか読まないので、GPU にもメインメモリにも載せず、圧縮済みモデルの safetensors を **mmap** して、使う行だけ読む（このマシンのメモリは 31 GB で、表は載らない）。引いた `[T, 2048]` だけを GPU に送る。
* チェックポイントの `ngram_embedding.shard_0..127.weight` は行方向に 128 分割されている（transformers も行方向に連結する）。分割のまま保存し、行番号 → (分割, 行) で引く。
* 配置（make_plan）の VRAM の計算から n-gram の表を外す。`hyper_connection_mixer` は lm_head と同じ GPU に置く。

## 3. 状態（KV キャッシュ以外）

| 状態 | 大きさ |
| :-- | :-- |
| n-gram の文脈（直前 2 トークン、最初は eos） | 2 個の id |
| PLE の畳み込み（直前 9 = (4-1)·3 ステップ、正規化後の値） | `[4·H, 9]` bf16 |
| 索引のキー（位置ごと、正規化前） | `[ctx, 128]` bf16（full attention 層ごと） |
| 索引の圧縮済みキー（グループごと） | `[ctx/4, 128]` bf16（同上） |

線形 attention と同じく巻き戻せないので、プロンプトの一部の再利用は今までどおり「続きのときだけ」。

## 4. 不変条件

* HF の経路（`LZLLM_FUSED_MAX_M=0`、`LZLLM_FUSED_OPS=0`）で、隠れ状態と prefill の logits が transformers main と bit 一致（同じ GPU）。演算の順番・丸め（bf16 / fp32）は参照実装に合わせる。
* 2,048 トークンを超える文脈では、索引のスコアの行列積の形が HF と違うので、同点の境目でだけ選ぶグループがずれうる（スコアは fp32、同点はまれ）。
* 圧縮は無損失のまま（n-gram の表と新しい小さい重みは raw）。`lzllm export --check` で元のファイルに戻る。
* DeltaNet の融合カーネルの sigmoid ゲートは、PyTorch の参照（`Layer35.deltanet` の非融合の経路）と bit 一致。`LZLLM_DELTANET_TRITON=0` で今までどおり止められる。

## 5. ディスクとメモリ

* チェックポイント 113.7 GB（BF16 56.8B パラメータ、うち n-gram の表が約 20.5B = 41 GB）。
* 圧縮後: 本体（約 35B）は Qwen3.5-35B-A3B と同程度（balanced で約 45 GiB）+ n-gram の表 41 GB（raw）。
* このマシンの空きは 173 GB なので、元のチェックポイント（114 GB）と圧縮後（約 86 GB）は同時に置けない。圧縮は空きを増やすか、ダウンロード先を別のディスクにしてから行う（ユーザーが決める）。
* `LZLLM_NGRAM_REF=1`（圧縮時）: n-gram の表をコピーせず、manifest の `ref`（元の safetensors のパスとキー）で元のファイルを mmap する。圧縮後は約 49 GB で済むが、元のチェックポイントを消すと動かない（export も元のファイルから読む）。既定は今までどおりコピー。

## 6. 検証

| 検証 | 基準 |
| :-- | :-- |
| `tests/test_qwen4.py`（小さいランダムなモデル。transformers main を別の場所に入れて参照に使う） | 層ごとの隠れ状態・prefill の logits・greedy の続き（状態を引き継いだデコード）が HF と bit 一致（raw / ZN4-RS / EH v2）。索引が働く長さ（budget を小さくした config で、budget を超える文脈）でも一致。プロンプトの延長は最初からの計算と一致 |
| `tests/test_deltanet_kernel.py`（sigmoid ゲートを追加） | 融合カーネルと参照が bit 一致 |
| `tests/test_qwen35.py` | 今までどおり（Qwen3.5 が変わらない） |
| 実モデル（Qwen4-35B-A3B） | ダウンロードと圧縮の後に `lzllm run` で動く、tok/s を記録 |

## 7. トークナイザー

Qwen4 のリポジトリの直下にあるのは tiktoken を使う独自のトークナイザー（`trust_remote_code` が必要）で、`tokenizer.json` がない。語彙は Qwen3.5 と同じで、互換用の `tokenizer-compat/`（`tokenizer.json`、Jinja のチャットテンプレート）が付いているので、圧縮時に直下に `tokenizer.json` がなければ `tokenizer-compat/` のものを使う（Rust のチャットテンプレート・トークナイザーと `AutoTokenizer` がそのまま使える）。独自のチャット形式（`encoding_qwen4.py` の `reasoning_effort` など）は Jinja のテンプレートの範囲で使う。

## 8. 結果（2026-12-05、実装まで）

| 検証 | 結果 |
| :-- | :-- |
| `tests/test_qwen4.py`（transformers 5.27.0.dev0 = main、`LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0`） | raw / ZN4-RS / EH v2 の 3 つとも all passed。埋め込み ×4 と各層の hc ストリーム 100% bit 一致、prefill の logits 一致（raw は完全一致）、greedy 24/24 トークンが HF generate と同じ。索引の budget 32 トークン・プロンプト 150 トークンで、グループの選択が働く経路も一致。プロンプトの延長、experts のホスト配置も同じトークン |
| `tests/test_deltanet_kernel.py`（SiLU と sigmoid） | 両方とも出力 100% bit 一致 |
| `tests/test_qwen35.py` | capacity（EH v2）で greedy が 5/24 トークン一致・ホスト配置の 2 件が失敗。変更前のコードでも同じ失敗（今回の変更の前からある） |
| 実モデル（Qwen4-35B-A3B、2026-12-06） | `LZLLM_NGRAM_REF=1` で balanced 圧縮（自動の予算）: 931 秒、2.208 倍、49 GiB（n-gram の表は元のファイルを参照）。RX 7900 XTX に 17 層 + 埋め込み、R9700 に 23 層 + 出力層。`lzllm bench --ctx 4096`: prefill 92 Tok/s、decode 14.3 Tok/s（同じ構成の Ornith-1.5-35B-A3B は 18.7 Tok/s）。「日本の首都は東京です。」「391」、Fibonacci のコードも正しい。圧縮の直後の 1 回目だけ 3.0 Tok/s（ページキャッシュが落ち着く前、再現せず） |

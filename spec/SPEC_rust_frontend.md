# 仕様案: Rust で外側を書き、計算の中心は Python + Triton に残す

作成: 2026-12-01（方針決定）／段階1〜3 完了: 2026-12-01

## 1. 参考にした最新の構成（2026年12月時点）

| プロジェクト | 構成 | lzllm への示唆 |
| :---- | :---- | :---- |
| vLLM（V1） | API サーバーのプロセスと EngineCore のプロセスを分け、ZeroMQ でつなぐ。GPU ごとに worker プロセス。CPU 側の処理（トークナイズ、デトークナイズ、HTTP）を GPU のループから切り離して重ねる | 外側と推論エンジンをプロセスで分ける |
| vLLM router（PR #283、2026-09 に統合） | Rust（tonic）のルーターがチャットテンプレートの展開とトークナイズを行い、**トークン ID** を gRPC `GenerateStream` で worker に送る。worker は ZMQ + MessagePack で Python の EngineCore を呼ぶ。デトークナイズと SSE も Rust 側 | 境界は「トークン ID を入れて、トークン ID が流れて返る」にする |
| SMG（PyTorch ブログ） | Rust のゲートウェイがトークナイズとデトークナイズを担い、Python のエンジンとは gRPC でつなぐ | 同上 |
| Ollama（v0.30、2026-06） | Go のサーバー・CLI・スケジューラが、上流の llama.cpp の `llama-server` を子プロセスとして起動して使う（PR #16031 で、自前の Go エンジンと cgo の runner を削除） | 外側が推論エンジンを子プロセスとして起動・監視・停止する |

## 2. 分担

```
lzllm（Rust の実行ファイル）                       lzllm-engine（Python の子プロセス）
 ├ CLI / TUI（ratatui）                           ├ Engine（torch + Triton、配置、KV キャッシュ）
 ├ HTTP API（OpenAI / Ollama 互換、axum）  ←UDS→  ├ prefill / decode / サンプリング（GPU 上）
 ├ チャットテンプレート（minijinja）              ├ compress / estimate（GPU で符号化）
 ├ トークナイズ / デトークナイズ（tokenizers）    ├ GPU の列挙、配置計画
 ├ モデルの取得（hf-hub）、~/.lzllm の管理        └ selftest / tune
 └ 子プロセスの起動・監視・停止
```

* 境界は **トークン ID**：Rust がテンプレートを展開してトークナイズし、ID を送る。エンジンは生成した ID を1つずつ流して返し、Rust が少しずつデトークナイズする。
* 通信路：Unix ドメインソケット。メッセージは長さ付きの MessagePack（Python `msgpack`、Rust `rmp-serde`）。手元の1台で使うので gRPC は使わない。複数マシンで使う必要が出たら gRPC を足す。
* エンジンのプロセスは1つ。モデルの切り替えは、同じプロセスの中でアンロード → ロードする。

## 3. プロトコル（案）

| 要求 | 応答 |
| :---- | :---- |
| `hello {version}` | `{version, backend, torch, triton}` |
| `gpus` | `[{index, name, arch, total, usable, supported, note}]` |
| `plan {model, gpus, ctx, offload}` | `{fits, message, rows, ctx, weights_bytes, kv_bytes}` |
| `load {model, gpus, ctx, offload}` | 進捗 `{i, n, msg}` を流し、最後に `{ok}` |
| `unload` / `reset` | `{ok}` |
| `generate {id, token_ids, max_new_tokens, temperature, top_p, top_k, stop_token_ids}` | `{id, token}` を流し、最後に `{id, done, prompt_tokens, new_tokens, prefill_s, decode_s, reason}` |
| `cancel {id}` | 生成を止める（Esc） |
| `compress {source, policy, budget, name}` / `estimate {source}` | 進捗を流し、最後に結果 |

## 4. 段階

1. **Python のエンジンデーモン**（`python -m lzllm.serve --socket …`）とプロトコル、Python で書いたテスト用クライアント。既存の Python の CLI と TUI は残す。
2. **Rust の CLI**（`list`、`plan`、`run`、`bench`）。テンプレートとトークナイズが Python（transformers）とトークン ID 単位で一致することを、手元の全モデルで確かめるテストを作る。
3. **Rust の TUI**：今の Python 版と同じコマンドライン型の画面。
4. **HTTP API**（OpenAI / Ollama 互換）。seed で完全に再現できることが必要なら、設計書 §7.9 のバッチ不変モード（`load {deterministic: true}`）をここで入れる。先に生成の速度を試作で測る。
5. `pull` を Rust に移し、Python の CLI と TUI を廃止する。

## 5. 注意点

* **速くはならない**：デコード1トークンの Python の負担は、エンジン側に残る。外側を Rust にして減るのは、トークナイズや HTTP、画面の処理が GPU のループを邪魔する分だけ。エンジン側の負担は、GPU のグラフ機能（ROCm の不具合が直ったら）で別に減らす。
* **配布**：実行ファイルは1つになるが、エンジンには torch の入った Python 環境が要る。Rust 側は `LZLLM_PYTHON` か `runtime/.venv` を探し、無ければ `uv sync` を案内する。
* **チャットテンプレート**：minijinja は、HF の Jinja のテンプレートを（ほぼ）そのまま扱える。ただし `raise_exception` などの関数や、`tojson` の細かい違いは補う必要がある。段階2の一致テストで確かめる。
* **環境**：この機械にはまだ Rust のツールチェーン（rustup / cargo）が入っていない。

## 6. 段階1の結果（2026-12-01）

* `lzllm/serve.py`（`lzllm serve`）：§3 のプロトコルを実装した。正式な仕様は、ファイル冒頭のコメント。§3 の案から次の点を足した。
  * `status`、`list`、`chat_template`（transformers で展開したトークン ID。Rust 側のテンプレートとトークナイザが一致するかを確かめる基準）、`shutdown`。
  * `generate` の `seed`。終了理由 `reason`（eos / stop / length / ctx / cancel）。KV キャッシュから再利用したトークン数 `cached_tokens`。
  * `load` の完了時に `eos_token_ids` を返す。Rust 側は止めるトークンを自分で判定しなくてよい。
* GPU を使う操作（load、unload、reset、generate、estimate、compress、bench）は、1つのワーカースレッドが届いた順に1つずつ実行する。それ以外の操作は、生成中でもすぐに答える（生成中の `status` は 0.3 ms）。
* `cancel` は、実行中の要求も、順番待ちの要求も止められる。中断した `compress` は、書きかけのディレクトリを消す。
* ソケットは `$LZLLM_HOME/engine.sock`、権限は 0600。古いソケットは自動で消す。別のデーモンが待ち受けていれば、起動しない。
* `--exit-with-stdin`：親が持っている標準入力のパイプが閉じたら終了する。フロントエンドが異常終了しても、GPU のメモリが解放されないまま残らない。
* `lzllm/engine.py`：`generate_ids()`（トークン ID を1つずつ返す）を分けた。文字列を返す `generate()` は、その上に載せた。bench の計測も `engine.bench()` にまとめ、CLI とデーモンの両方から呼ぶ。
* `tests/test_serve.py`：起動、即答する操作、エラー、ロード、トークンの逐次送信、`reset` 後の再現性、KV の接頭辞の再利用、実行中と順番待ちの cancel、生成中の status、2本目の接続、bench、unload、終了時のソケットの削除を確かめる。デーモンの出力が、同じ GPU 上のプロセス内のエンジンとトークン単位で一致することも確かめる。
  * Qwen2.5-0.5B-Instruct（R9700）と Qwen3-8B-speed（7900 XTX）で、すべて通った。
  * Qwen3-8B-speed のデコードは、デーモン経由で 53.6 tok/s（プロセス内で約 55 tok/s）。通信の負担は見えない。
* 見つかった既存の性質（デーモンの不具合ではない）：同じ会話を続けると、2回目以降はプロンプトの最後の1トークンだけを M=1 の融合経路で処理する。そのため、`reset` してから同じプロンプトで生成した場合と、数十トークン目から文章が分かれることがある（0.5B では30トークン目）。融合経路はビット単位の一致を求めていないので、仕様どおり。揃えたければ、接頭辞を再利用した後の残りのプロンプトも、prefill と同じ伸長してから GEMM する経路で処理すればよい。

## 7. 段階2の結果（2026-12-01、rustc 1.100.1）

* `rust/`（クレート名 `lzllm`）
  * `store.rs`：`$LZLLM_HOME` を読む。
  * `engine.rs`：デーモンの起動と接続、フレームの送受信、要求 ID ごとのイベントの受け渡し。
  * `chat.rs`：チャットテンプレート、トークナイザ、逐次のデトークナイザ。
  * `main.rs`：`list`、`gpus`、`plan`、`run`、`bench`、`check-template`。
* 依存：clap、serde / serde_json（preserve_order）、rmp-serde、minijinja 3.1（serde、preserve_order）と minijinja-contrib（pycompat）、tokenizers 0.23（onig のみ）、regex、chrono、ctrlc、libc。
* **テンプレートを transformers に合わせるために必要だったこと**
  * `trim_blocks` と `lstrip_blocks`（`SyntaxConfig` で設定）。
  * Python の文字列メソッド（pycompat）。
  * `raise_exception` と `strftime_now`。
  * Python の `json.dumps` と同じ形の `tojson`（区切りは `", "` と `": "`。`indent` を指定したときは `","` と改行）。
  * `tokenizer_config.json` の `*_token`（AddedToken の形なら `content` を取り出す）を、変数として渡す。
  * SmolLM3 などが使う transformers 独自の `{% generation %}` タグを、空白の制御を保ったまま `{% if true %}` に置き換える。
  * 展開したテキストを、特殊トークンを足さずにエンコードする。
* **デーモンへの接続**
  * 常駐している `$LZLLM_HOME/engine.sock` があれば、そこへ接続する。なければ、`$LZLLM_HOME/run/engine-<pid>.sock` で自分専用のデーモンを起動する（`--exit-with-stdin` 付き）。
  * プロトコルには `chat_template {path}` を足した。モデルとして登録していない、トークナイザのファイルだけのディレクトリでも、照合の基準を作れる。
* **確かめたこと**
  * `check-template`：手元の9モデルと公開モデル8系統の、17構成 × 10通りの会話（system、複数ターン、履歴中の `<think>`、生成プロンプトなし、絵文字・CJK・空白、本文中の特殊トークンの文字列、`enable_thinking` の true / false、長文）で、テキストとトークン ID が一致した。逐次のデトークナイザの結果も、まとめて復元した結果と一致した。
  * `run`：貪欲法の出力が Python の CLI と同じ文章になった（Qwen3-8B-speed、80トークン）。
  * 生成中の SIGINT で cancel され、続く質問では KV キャッシュの接頭辞（93トークン）を再利用した。`/bye` のあと、デーモンもソケットも残らない。
  * `bench`：Qwen3-8B-speed（7900 XTX）で、prefill 2,808 tok/s、decode 49.9 tok/s。デコードは、GPU の温度によって 49〜58 tok/s の範囲でぶれる（README の注記のとおり）。
  * 常駐デーモンへの接続：`gpus` は 58 ms、`plan` は 99 ms。
* **未対応**
  * ツール呼び出し（`tools` を渡す処理）。
  * 画像などの入力（マルチモーダル）。
  * `pull`、`compress`、`estimate` のコマンド。プロトコルにはあるので、段階3〜5で CLI に足す。
  * 会話の途中でモデルを切り替える操作。

## 8. 段階3の結果（2026-12-01）

* `rust/src/tui.rs`：ratatui 0.30 の `Viewport::Inline(3)`（下の3行だけを書き換える）と crossterm 0.29。引数なしの `lzllm`、または `lzllm tui` で起動する。
  * コマンドは Python 版の TUI と同じ。デーモンには `pull {repo}` と `import {dir, repo?}` を足した（段階5で Rust に移すまでのつなぎ。pull は途中で止められない）。
  * 生成の設定に `seed` と `template.<変数>` を足した。
* **作るときに分かったこと**
  * **代替画面で動く。** 起動時に `EnterAlternateScreen` で画面を空にし（前のコマンドのログを見せない）、終了時（エラー・panic を含む）に `LeaveAlternateScreen` でシェルの画面を元に戻す。描き方（下の数行の Inline viewport、`insert_before` でログを上に足す）は同じ。代わりに、多くの端末では実行中の代替画面にスクロールバックがなく、終了後に会話のログは残らない。`LZLLM_TUI_ALTSCREEN=0` で以前のインライン表示。
  * **代替画面のスクロール（2026-12-21）。** 代替画面にはスクロールバックがなく、多くの端末（alternate scroll mode）はホイールを `↑↓` のキーに変えて送るので、ホイールで入力の履歴が切り替わり、会話ログは見返せなかった。そこで代替画面では次のようにした。
    * **描き方:** 画面全体を使う（`Viewport::Fullscreen`）。会話ログは TUI が自分で持ち（`Transcript`: 論理行と、端末の幅で折り返した行。2 万行まで。幅が変わったら折り返し直す）、下の行（入力欄・状態）の上に下揃えで描く。
    * **ホイール:** マウスを捕捉し（`EnableMouseCapture`、SGR）、ホイール 1 段で 3 行スクロールする。`↑↓` のキーは今までどおり入力の履歴。`PgUp` / `PgDn` は 1 画面ずつスクロールする。スクロール中は最後の行に「↓ N more rows」と出し、新しい出力が来ても見ている位置は動かない。`Enter` で末尾に戻る。
    * **選択とコピー:** マウスを捕捉している間は、多くの端末で `Shift` + ドラッグになる。`LZLLM_TUI_MOUSE=0` で捕捉しない。
    * **インライン表示:** `LZLLM_TUI_ALTSCREEN=0` は今までどおりで、端末のスクロールバックを使い、マウスは捕捉しない。
    * **確認:** `tests/test_tui_scroll.py`（pty と pyte）で、ホイールで会話ログがスクロールして入力欄は変わらないこと、`↑` で履歴が出ること、`PgUp`、`Enter` で末尾に戻ること、終了時に捕捉を戻すことを確かめた。`cargo test` の `transcript_scroll` で、スクロールの上限・新しい出力で位置が動かないこと・折り返し直しを確かめた。
  * **キー入力はメインのスレッドで読む。** インライン表示は、行を挿入するたびに端末へカーソル位置を問い合わせる（`CSI 6n`）。別のスレッドが `event::read()` で待っていると、その応答を横取りしてしまい、"cursor position could not be read" で失敗する。そこで、`event::poll` を、何か実行中なら 10 ms、待機中なら 100 ms の間隔で呼び、エンジンからのイベントはチャネルで受け取る。
  * **全角文字の後ろに空白が入る問題**：ratatui の `insert_before`（スクロール領域を使わない方式）は、全角文字の後ろの隙間のセル（中身は `" "`）まで端末に書き出す。そのため、CJK の文字の間に空白が入り、行が倍の幅になってはみ出していた。隙間のセルの中身を `""` にして回避した。`scrolling-regions` の feature は、端末エミュレータでの検証で表示が崩れたので使わない。
  * 端末の初期化に失敗したら、raw モードを元に戻し、「対話できる端末が必要。パイプには `lzllm run` を使う」と表示して終わる。
* **確かめたこと**：pty の中で動かし、pyte（端末エミュレータ）で画面を組み立てて確かめた（`CSI 6n` の応答は、テストのスクリプトが返す）。
  * Tab での補完と、薄い色の候補表示。
  * `/list`、`/set`、存在しないコマンドと引数不足のエラー。
  * `/load`（配置を表示してからロード）、日本語のチャット、英語の長文のストリーミング（未完成の行は下の行に出し、完成したらスクロールバックへ流す）。
  * Esc での停止（stopped）。続く質問では、KV キャッシュの232トークンを再利用して答えた。
  * `/estimate` の進み具合のバー。
  * 端末の幅を 110 桁から 70 桁に変えたあとの、日本語の折り返し。
  * `template.enable_thinking false`、`/unload`。
  * Ctrl+D で終了コード 0。シェルの画面が起動前の状態に戻り（代替画面）、デーモン、ソケット、ログは残らない。`LZLLM_TUI_ALTSCREEN=0` ではインラインで描き、会話のログはスクロールバックに残る。
  * デコードは、0.5B（R9700）で 55 tok/s、Qwen3-0.6B（7900 XTX）で 66 tok/s。
* **未確認・未対応**
  * 実際の端末エミュレータ（kitty、GNOME Terminal、tmux など）での見た目は、まだ人が見て確かめていない。
  * 複数行の入力（貼り付けた改行は空白に置き換える）。
  * ログの表示中に端末の幅を変えた場合、すでにスクロールバックに流れた行は折り返し直さない（端末の仕様）。

# 仕様 #23: TUI 起動時のロゴ表示

対象: `lzllm/tui.py`（`on_mount`）、`rust/src/tui.rs`（`run`）、元の絵: `assets/logo.svg`

## 1. 目的と範囲

TUI を起動したとき、会話ログの先頭に `assets/logo.svg` のロゴを文字で描き、その右に名前・バージョン・データの場所・モデル数・操作のヒントを並べる。今の 2 行の案内文はこの中に入れる。Python の TUI と Rust の TUI で同じ見た目にする。

## 2. 形

```text
╭───────╮
│ ● ● ● │  lzllm 0.1.0
│ ● ● ● │  lossless-compressed LLM runtime
│ ● ● ● │  ~/.lzllm · 8 sources, 12 compressed models
╰───────╯  /help for commands · Tab completes · Esc stops generation · Ctrl+D quits
```

* 枠は角丸の罫線（`╭╮╰╯─│`）、点は `●`（どちらも幅 1 の文字）。
* 色は SVG と同じ 24 ビット色:

| 部分 | 色 |
| :-- | :-- |
| 枠 | `#525868` |
| 明るい点（左上・右上・中央・左下） | `#eceef2`（中央は太字） |
| 暗い点（上中・左中・右中・下中） | `#6a707e` |
| 右下の点 | `#7ece9c` |
| 名前 | 太字、バージョンは灰色 |
| 説明・場所・ヒント | 灰色（今の案内文と同じ） |

* 5 行固定。端末の幅が足りないときは、右側の文字だけが今までどおり折り返される。
* Python の TUI は `Text` で、Rust の TUI は `Span` で組み立てる。会話ログの最初の出力として 1 回だけ出す（`/clear` の後には出さない）。

## 3. バージョン

* Python: `importlib.metadata.version("lzllm")`。取れなければ表示しない。
* Rust: `env!("CARGO_PKG_VERSION")`。

## 4. 検証

| 検証 | 基準 |
| :-- | :-- |
| `cd rust && cargo test && cargo build --release` | 通る |
| `tests/test_tui_logo.py` | Python 側の 5 行の文字と色が上の表のとおり |
| 目で見る（Rust の TUI と `lzllm tui`） | 起動時に 5 行のロゴと案内が出て、点の色が SVG と同じ |

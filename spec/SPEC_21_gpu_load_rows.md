# 仕様 #21: TUI の GPU 負荷行（コア使用率と VRAM 使用量）

対象: `lzllm/gpustat.py`、`lzllm/tui.py`（下部のステータス行）、`rust/src/gpustat.rs`、`rust/src/tui.rs`、`lzllm/gpu.py`（`GPUInfo.pci`）

## 1. 目的と範囲

TUI の入力枠の下に、GPU ごとのコア使用率と VRAM 使用量を 1 秒ごとに表示する。マルチ GPU でどの GPU がどれだけ使われているか（モデルを載せた GPU、オフロード中の転送、他のプロセス）を、別のツール（nvtop、amd-smi）を開かずに確かめられるようにする。

* 数値はデバイス全体の値（デスクトップや他のプロセスも含む）。lzllm 自身の確保量（`torch.cuda.memory_allocated`）ではない。
* Python の TUI（`lzllm tui`）と Rust の TUI（`rust/`）で、読む元と見た目を同じにする。

## 2. 読む元

| GPU | コア使用率 | VRAM 使用量 / 総量 |
| :-- | :-- | :-- |
| AMD（amdgpu） | `/sys/bus/pci/devices/<pci>/gpu_busy_percent` | `mem_info_vram_used` / `mem_info_vram_total` |
| NVIDIA | `nvidia-smi --query-gpu=pci.bus_id,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits`（全 GPU を 1 回で） | 同じ呼び出し（MiB → バイト） |

* torch のデバイスとカードの対応は PCI アドレス（`GPUInfo.pci`、`0000:0a:00.0` の形）で取る。`CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` で番号が入れ替わっても正しいカードを読む。NVIDIA の bus id は末尾 12 文字で突き合わせる（ドメインの桁数の違いを吸収）。
* Rust 側は、デーモンの `gpus` の返事に入っている `pci` を使う。
* 読めない値は None（表示は `n/a`）。`nvidia-smi` がない、2 秒で返らない、などのときも落ちない。総量が読めないときは `GPUInfo.total` を使う。

## 3. 表示

* GPU が 4 枚以下: 1 枚 1 行。

  ```text
  gpu     cuda:0* R9700        core ▕████▌     ▏  45%   vram ▕████████▏  26.3/31.9 GiB  82%
          cuda:1  7900 XTX     core ▕          ▏   0%   vram ▕█         ▏   2.0/24.0 GiB   8%
  ```

* 5 枚以上: 1 行に複数枚を短い形で詰め、最大 4 行（`MAX_ROWS`）。`cuda:4* core  45%  vram  82%  26G`。
* `*` と太字は、読み込んだモデルの層が載っている GPU。
* バーは 10 文字で、1/8 ブロックを使う。色は 70% 未満が緑、70% 以上が黄、90% 以上が赤、`n/a` は灰色。
* 名前は `AMD Radeon ` / `AMD Instinct ` / `NVIDIA GeForce ` / `NVIDIA ` を省く。
* GPU を調べている間は `detecting…`、GPU がなければ `none`、最初の値が届くまでは `reading…`。

## 4. 不変条件

* 読み取りは UI のスレッドを止めない（Python: `@work(thread=True, exclusive=True)`、Rust: 別スレッドからイベントで送る）。
* 推論の速度に影響しない（sysfs を読むだけ。NVIDIA は 1 秒に `nvidia-smi` を 1 回）。
* 下部の行数は GPU の枚数で決まり、最大 4 行。

## 5. 検証

| 検証 | 基準 |
| :-- | :-- |
| `tests/test_gpustat.py` | バー、1 枚 1 行と詰めた行、`nvidia-smi` の出力の読み取り（PATH に置いた代わりのスクリプト）、この機械の GPU の実測値が読めること |
| `cd rust && cargo test && cargo build --release` | 通る |
| 目で見る | モデルのロード中・生成中に、載せた GPU の VRAM とコア使用率が上がり、`*` が付く |

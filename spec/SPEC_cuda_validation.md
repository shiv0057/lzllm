# 仕様: NVIDIA (CUDA) 実機検証の残課題（AMD 機での確認が必要）

検証日: 2026-11-30 / 実機: NVIDIA GeForce RTX 3070 (GA104, sm_86, 8 GiB), driver 615.78.08 (CUDA 13.4)
環境: `uv sync --extra cuda --frozen` → torch 2.14.1+cu130, triton 3.8.0, transformers 5.24.1

不具合 A〜D（RoPE の FMA 縮約、bias の丸め、ZN4 伸長の競合と tune の正しさ検証、HF テストの `repetition_penalty`）、課題 E（README への CUDA Graph の注記）、bench の不具合（ctx 不足時の範囲外書き込み、prefill の計測がクロック上昇前の 1 回だけ）は、`af28699` で修正済み。RTX 3070 で再検証して問題がなかったので、この文書から外した。
さらに、`.pyc` の追跡を外す対応（`.gitignore` を追加）と、`tests/test_vs_hf.py` の修正（HF を先に読み込み、オフロードを許して配置する。共通の接頭辞の長さを正しく数える）も済ませた。`LZLLM_GPU_MEM_FRACTION=0.35〜0.4` で Qwen3-0.6B の 7〜27 層、`0.3` で Qwen2.5-0.5B-Instruct の 11 層をホストへ移しても、HF と文章が同じになることを確認した。

以下は、AMD 機（7900 XTX / R9700）がないと進められない課題だけ。**→ 2026-11-30 に AMD 機で確認した（末尾の「AMD 機での確認結果」）。**AMD 機での手順:

```
uv sync --extra rocm
PYTHONDONTWRITEBYTECODE=1 .venv/bin/lzllm selftest --gpus 0,1      # 2・3：all passed になるか、rmsnorm / qk-norm の bit-equal の割合
.venv/bin/lzllm bench Qwen3-8B-speed --gpus 0 --ctx 4096           # 3・4：decode が落ちていないか、prefill の新しい値
.venv/bin/lzllm bench Qwen3-8B-speed --gpus 1 --ctx 4096
LZLLM_FUSED_MAX_M=0 .venv/bin/python tests/test_vs_hf.py Qwen--Qwen2.5-0.5B-Instruct-speed ~/.lzllm/hf/Qwen--Qwen2.5-0.5B-Instruct   # 不具合 B の修正で ROCm の一致が崩れていないか
```

## 1. selftest の RMSNorm / QK-norm の判定がゆるい

* 現状: `lzllm/selftest.py` の `_ops()` で、`rmsnorm+residual` と `qk-norm+rope+kv-write` の判定は「ビット単位で一致する割合が 95% 以上で、相対誤差が 1e-2 未満」。ビット単位の一致は求めていない。
* 問題: RTX 3070 では、修正後どちらも 100.00% bit-equal になる。それでも今の基準では、不具合 A のように約 14% の要素がずれる退行が起きても PASS になる。
* 対応（どちらか）:
  * ビット単位の一致（`torch.equal`）に戻す。
  * 縮約の順序の違いを許す必要がある環境（ROCm など）があるなら、その環境だけでゆるめる。CUDA では 100% を求める。または、閾値を 99.9% 程度まで上げる。
* 先に、ROCm（7900 XTX / R9700）で今の一致率がいくつになるかを確かめる。ROCm でも 100% なら、ビット単位の一致に戻すだけでよい（この修正は CUDA 機でもできるが、ROCm で FAIL するおそれがあるので、確認するまで保留にしている）。

## 2. `enable_fp_fusion=False` が ROCm に影響しないか（未確認）

* 不具合 A の修正で、`_rmsnorm_kernel`、`_qkv_rope_kernel`、`_silu_mul_kernel` に `enable_fp_fusion=False` を付けた。HIP 版の Triton にも同じオプションがあるはずだが、AMD 機ではまだ確かめていない。
* 確認すること: AMD 機で `lzllm selftest` が all passed になるか。`lzllm bench Qwen3-8B-speed` の decode が、README の値（7900 XTX で 53.6 tok/s、R9700 で 48.4〜49.2 tok/s）から落ちていないか。

## 3. AMD の prefill 速度を新しい bench で測り直す（任意）

* 古い bench は、prefill をウォームアップ直後に 1 回だけ測っていた。RTX 3070 では、GPU のクロックが上がりきる前の値になり、最大で約 3 倍遅く出ていた。今の bench は、約 1 秒 GPU を動かしてクロックを上げてから、10 回測った中央値を出す。
* README にある AMD の prefill の値も、古い方法で測ったもの。必要なら測り直す（decode は 256 ステップ測っているので影響しない）。

## 参考: 仕様どおりの差（不具合ではない）

* 既定の `LZLLM_FUSED_MAX_M=8` では、Qwen2.5-0.5B-Instruct の文章が HF と数トークン目から分かれる。融合カーネルの経路にはビット単位の一致を求めていないので、仕様どおり。`FUSED_MAX_M=0` では、Qwen2.5-0.5B-Instruct と Qwen3-0.6B の speed / capacity、`FUSED_OPS=0/1` の 8 通りすべてが HF と完全に一致する。

---

## AMD 機での確認結果（2026-11-30、R9700 gfx1201 / RX 7900 XTX gfx1100、torch 2.14.1+rocm7.2、triton 3.8.0、`f1f8169` の状態から）

| 項目 | 結果 |
| :---- | :---- |
| 2. `enable_fp_fusion=False` の ROCm への影響 | **影響なし**。両方の GPU で `lzllm selftest` が all passed（終了コード 0）。HIP 版の Triton でもオプションは受け付けられ、`True` にしても `False` にしても結果は同じだった（ROCm ではこれらの演算は FMA にまとめられない）。decode も落ちていない（Qwen3-8B-speed：R9700 48.4〜48.6 tok/s、7900 XTX 55.9〜57.9 tok/s） |
| 1. RMSNorm / QK-norm の判定 | 下記のとおり、**ビット単位の一致は求められない**ことが分かった。判定を「99.99% 以上が bit-equal」に厳しくし、入力の乱数を固定した（`lzllm/selftest.py`）。AMD の2枚では、固定した入力で不一致は0個で、all passed |
| 3. prefill の測り直し | 新しい bench で測り、README の AMD の表に prefill の列を足した（R9700 は以前と同じ水準。7900 XTX の speed は 2,421 → 約2,780 tok/s） |
| 不具合 B の修正後の HF 一致 | `LZLLM_FUSED_MAX_M=0` で、Qwen2.5-0.5B-Instruct と Qwen3-0.6B の speed / capacity × `FUSED_OPS=0/1` の8通りすべてが、両方の GPU で HF と完全に一致した（計16回） |

### 1 の詳細：ビット単位の一致に戻せない理由

* 開始時の `selftest`（入力の乱数は固定なし）では、`qk-norm+rope+kv-write` の T=7 が両方の GPU で 99.99% だった。T=1 と `rmsnorm` は 100%。
* 乱数の種を200通り変えて測った（T=7、各約570万要素）。
  * `rmsnorm+residual`：不一致 0
  * RoPE のみ：不一致 0
  * **qk-norm と RoPE：不一致 22（約 4e-6）、最大 8 ulp**
* 原因は、norm の fp32 の `sum(x^2)` の足し算の順序が PyTorch の集計カーネルと違うこと。`mean(x^2)+eps` は、D=128 の行の約25%、D=4096 の行の約37% で torch と一致しない。bf16 に丸めると、ほとんどの差は消えるが、まれに丸めの境目をまたぐ。そのずれが RoPE の打ち消し合う引き算で拡大し、最大 8 ulp になる。
  * `rsqrt` の実装を変えても（`tl.rsqrt`、`1/tl.sqrt`、`sqrt_rn`、`div_rn`）、torch とは一致しない。
  * 二乗和を半分ずつではなく1回で集計しても、不一致は 22 → 16 に減るだけ。根本原因は解決しないうえ、CUDA で確認済みの挙動を変えてしまうので、採用しなかった。
* したがって `torch.equal` にすると、正しい実装でも入力によっては FAIL する。RTX 3070 で 100% だったのも、その入力でたまたまずれが出なかった可能性がある（表示が小数2桁なので、1要素の差は 100.00% に丸まる）。
* 新しい基準（99.99%）は、T=7 の q（28,672要素）でずれを2要素まで許す。不具合 A のような約14% のずれは確実に FAIL になる。表示も小数4桁と、不一致の個数（`N of M differ`）に変えた。

### CUDA 機側に残る確認

* RTX 3070 で、新しい `selftest`（乱数を固定、基準 99.99%）が all passed になるか。表示されるのは不一致の個数なので、0 になるかも確かめる。

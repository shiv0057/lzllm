<p align="center">
  <img src="assets/logo.svg" alt="lzllm logo" width="64" height="64" />
</p>

<h1 align="center">lzllm</h1>

<p align="center">
  <strong>English</strong> | <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <strong>A lossless-compressed BF16 LLM runtime (ZN4-RS / EH v2) that keeps compressed weights directly in VRAM and decodes on the fly during inference.</strong>
</p>

<p align="center">
  <img src="assets/zn4_braille_fold.svg" alt="lzllm ZN4-RS Braille Fold lossless BF16 compression" width="880" />
</p>

With an interactive TUI and CLI, `lzllm` shrinks full BF16 models with **zero quantization loss** and speeds up memory-bandwidth-bound token generation (Decode) by up to **2.18×** over uncompressed BF16 (up to **2.65×** when reducing host offloading).

---

## Purpose

Conventional INT4 / INT8 quantization reduces VRAM usage by discarding weight precision and clipping outliers. `lzllm` is designed to eliminate that tradeoff:

* **100% Bit-Exact Lossless BF16:** Decompressed weights match original BF16 checkpoints bit-for-bit. Running `lzllm export --check` rebuilds the original safetensors files byte-for-byte and verifies their SHA-256 digests.
* **Faster Than Uncompressed BF16:** Reading fewer bytes from VRAM and decoding on the fly inside fused Triton kernels yields higher token decode throughput than running uncompressed BF16 weights.
* **Zero-Copy Loading & Smooth UX:** On-disk files share the exact memory layout used in VRAM, so loading requires no conversion. Supports both AMD (ROCm) and NVIDIA (CUDA), multi-GPU pipeline splitting, and pinned host-memory offloading.

### Supported Models

| Type | Supported Architectures | Real-Weight Verified |
| :--- | :--- | :--- |
| **Dense** | Qwen3 / Qwen2 / Llama / Mistral / Gemma 3 / OLMo-2 / Granite 3.x / SmolLM3 / Muse-Glimmer 1.5 (text, [spec](spec/SPEC_52_muse_glimmer.md)) | Qwen3 (0.6B / 4B / 8B), Qwen2.5 (0.5B / 14B), Gemma-3-1B-it, OLMo-2-1B-Instruct, Muse-Glimmer-1.5-30B |
| **MoE** | Qwen3-MoE / Qwen3.5-MoE (Gated DeltaNet + MoE) / Qwen4-MoE (+ hyper-connections, PLE, indexed attention) / Mixtral / gpt-oss (MXFP4 experts kept as is, [spec](spec/SPEC_38_gpt_oss.md)) / GLM-4-MoE ([spec](spec/SPEC_39_glm4_moe.md)) | gpt-oss-20b, Qwen3-30B-A3B, Qwen3.5-MoE (Ornith-1.5-35B-A3B), Qwen4-35B-A3B ([spec](spec/SPEC_30_qwen4_moe.md)) |
| **GGUF** (auxiliary: llama.cpp files run as is, not losslessly compressed) | Llama family incl. Mistral, Qwen2 / Qwen3 / Qwen3-MoE ([spec](spec/SPEC_34_gguf_qwen3.md)), Gemma 3, Qwen3.5-MoE ([spec](spec/SPEC_36_gguf_gemma3_qwen35.md)), Qwen4-MoE (`qwen4exp`), GLM-4-MoE (`glm4moe`, [spec](spec/SPEC_39_glm4_moe.md)) · `Q2_K` / `Q3_K` / `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` / `Q5_1` / `IQ4_XS` / `IQ4_NL` (`Q2_K`, `Q3_K_M`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `IQ4_XS` files, [spec](spec/SPEC_35_gguf_lowbit.md)) | Llama-3.2-1B-Instruct `Q4_K_M`, Llama-3.3-70B-Instruct `Q4_K_M`, Qwen4-35B-A3B `Q4_K_M` (ggml-org), Mistral-7B-Instruct-v0.3 / Gemma 3 12B it / Qwen3.5-35B-A3B `Q4_K_M`, GLM-4.5-Air `Q2_K` (bartowski) |

> **GGUF is an auxiliary compatibility feature.** lzllm's purpose is lossless compression of BF16 weights (ZN4-RS / EH v2); GGUF support is kept working but not extended with new quantization types or architectures ([roadmap](spec/SPEC_32_model_roadmap.md)). GGUF weights are already (lossily) quantized: `lzllm import-gguf` registers the file without copying it, the blocks are loaded zero-copy and unpacked inside the kernels, and the lossless invariants (`export --check`, bit-exact vs the BF16 checkpoint) do not apply. With `LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0`, hidden states and logits match `transformers` loading the same `.gguf` bit-for-bit ([spec/SPEC_19_gguf_kquant.md](spec/SPEC_19_gguf_kquant.md)). A Qwen4-MoE GGUF (split files: pass the first, `--hf Qwen/Qwen4-35B-A3B`) is re-laid out to HF order on import (~20 GiB written; the n-gram table is read from the `.gguf`), checked with `tests/test_gguf_qwen4.py` against llama.cpp's converter ([spec/SPEC_31_gguf_qwen4.md](spec/SPEC_31_gguf_qwen4.md)).
>
> Granite 3.x, SmolLM3, Mixtral, GLM-4-MoE, Gemma 3 (4B+ multimodal) and Muse-Glimmer 1.5 are verified against Hugging Face `transformers` on synthetic models (Muse-Glimmer also with its real weights on a truncated checkpoint, `tests/test_muse_glimmer_real.py`). Multimodal checkpoints (Gemma 3, Muse-Glimmer) run their text model; the vision weights are kept for `lzllm export` only. RoPE scaling supports `llama3`, `yarn` ([spec](spec/SPEC_33_yarn_rope.md)) and Gemma 3 `linear`. An OpenAI- and Ollama-compatible API is available via `lzllm api` and the TUI.

---

## How It Works

### 1. Lossless BF16 Weight Formats (`ZN4-RS` / `EH v2`)

In BF16 weights (16 bits = 1 sign + 8 exponent + 7 mantissa), exponents within each row cluster tightly in a narrow range. `lzllm` keeps **`sm` (sign 1 + mantissa 7 = 8 bits) completely untouched** and losslessly compresses only the exponents:

* **`ZN4-RS` (speed-oriented · `--policy speed`, ~1.30× weight compression)**
  Stores exponent offsets from a per-row base `rbase` as 4-bit nibbles (`nib`), while any outlier exponents outside the 15-value window are stored losslessly in a CSR escape table (`ecol` / `eexp`). Weights live in contiguous `16×256` tiles (`layout: "t16"`) with escape prefetching for high-throughput fused GEMV.
* **`EH v2` (capacity-oriented · `--policy capacity`, ~1.43× weight compression)**
  Entropy-codes exponents with length-limited canonical Huffman coding (max 12 bits) split into 32 parallel bitstreams per row for parallel GPU decoding. The 32 lane lengths of a row are stored as one `int16` row minimum plus `uint8` offsets (34 B instead of 64 B per row; older models with `int16` lane lengths load unchanged), which matters most for narrow MoE experts (`down_proj`, K = 768: `1.409× → 1.449×`).
* **Balanced Policy (`--policy balanced [--budget-gb <GiB>]`)**
  Switches tensors to `EH v2` until the loaded weights fit the budget, largest saving per byte read per token first: a routed MoE expert is read by only `top_k / E` of the tokens (8 / 256 on Qwen3.5-MoE), so experts go to `EH v2` before attention and `lm_head`, which every token reads. A layer's experts switch together, so the grouped expert GEMV (one format per layer) stays in use. Tensors the engine never loads (MTP head, vision tower; kept for `lzllm export`) are always `EH v2` and do not count against the budget. The token embedding stays `ZN4-RS`. Without a budget, it picks the fastest mix (most `ZN4-RS`) that fits the GPUs on this machine in VRAM at `ctx 8192` with no offload ([spec](spec/SPEC_25_auto_budget.md)).

### 2. Why Decode Gets Faster Despite Added Decompression

Single-batch LLM token generation (Decode) must stream every layer's weights from VRAM for every token, making **VRAM memory bandwidth a 100% bottleneck** while over 90% of GPU compute cores sit idle waiting for data.

`lzllm` runs lightweight `ZN4-RS` bit-decoding **in parallel inside those otherwise idle compute cores**. Because compute never becomes the bottleneck, decompression latency is hidden behind memory reads, and reducing transferred bytes (while reaching ~87% of theoretical VRAM bandwidth via tiled fused kernels) directly speeds up token output:

```text
Uncompressed BF16 (16.6 GiB): [████████████████████ VRAM Read (Bottleneck) ████████████████████] ~35 ms/tok
                              [▓ Compute] ← 90%+ of GPU compute cores sit idle waiting for VRAM

ZN4-RS            (14.2 GiB): [███████████ Compressed Read (-23%) ███████████]                   ~16 ms/tok
                              [▓▓ On-the-fly Decode + Fused GEMV ▓▓] ← hidden in idle cores (up to 2.18×)
```

---

## Installation

`lzllm` is one Rust command (CLI and inline TUI). It starts the GPU engine, a Python process managed with [`uv`](https://docs.astral.sh/uv/), by itself.

### Requirements

* **AMD GPU:** ROCm 7.2 (verified on RX 7900 XTX `gfx1100` and Radeon AI PRO R9700 `gfx1201`)
* **NVIDIA GPU:** Ampere or newer (`sm_80+`, required for BF16 `tl.dot`; verified on RTX 3070 `sm_86`)

### Quick Install (Linux x86_64)

```bash
bash -c "$(curl -fsSL https://raw.githubusercontent.com/shiv0057/lzllm/main/install.sh)"
```

Detects the GPU (AMD → ROCm, NVIDIA → CUDA; override with `LZLLM_GPU=rocm|cuda`), installs `uv` if missing, clones the latest `main` into `~/.local/share/lzllm`, runs `uv sync`, and downloads the prebuilt Rust frontend from the [`main-latest`](https://github.com/shiv0057/lzllm/releases/tag/main-latest) release (built by CI). Command: `lzllm` in `~/.local/bin` (if the download fails it is built with `cargo`, when installed). Run the same line again to update; `bash ~/.local/share/lzllm/install.sh --uninstall` removes it (models in `~/.lzllm` are kept). To read the script first: `curl -fsSLO https://raw.githubusercontent.com/shiv0057/lzllm/main/install.sh`, then `bash install.sh`.

### From Source

```bash
uv sync --extra rocm                 # AMD (ROCm 7.2); NVIDIA: uv sync --extra cuda
cd rust && cargo build --release && cd ..
./rust/target/release/lzllm selftest # Verify bit-exact kernel correctness (no model files needed)
./rust/target/release/lzllm tune     # Measure this machine (-> ~/.lzllm/hardware.json; kernel configs -> tuning.json)
./rust/target/release/lzllm          # Launch the inline TUI
```

The binary finds the engine environment (`.venv` + `lzllm/`) next to itself, so it can be linked anywhere on `PATH`. Its TUI opens on a clean screen (the terminal's alternate screen) and brings back the shell's screen as it was on exit; it inserts the transcript above and redraws only the bottom rows (live progress/output, input box, live GPU load & status). The engine runs as a private child process; `.venv/bin/python -m lzllm.serve &` keeps a shared one running instead (`gpus` / `plan` answer in ~0.1 s).

> On NVIDIA drivers older than R580 (no CUDA 13 support), switch the `pytorch-cuda` URL in `pyproject.toml` to `cu126`, then run `uv lock && uv sync --extra cuda`.

### Key Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LZLLM_HOME` | `~/.lzllm` | Storage root for downloaded (`hf/`) and compressed (`models/`) models |
| `LZLLM_GPU_MEM_FRACTION` | `0.85` | Usable VRAM fraction per GPU (can raise to `0.95` on headless servers) |
| `LZLLM_FUSED_MAX_M` | `16` | Set to `0` (with `LZLLM_FUSED_OPS=0`) to disable fused paths for bit-exact HF parity checks |
| `LZLLM_OFFLOAD_DUAL` | `1` | Dense models offloaded on two or more GPUs: offloaded layers take turns on the last two GPUs so both PCIe links stream at once; `0` runs them all on the last GPU. When unset, `lzllm tune` decides from the measured PCIe speed |
| `LZLLM_TUI_MOUSE` | `1` | Set to `0` not to capture the mouse on the alternate screen (plain drag selects text; the wheel no longer scrolls the transcript, `PgUp` / `PgDn` still do) |
| `LZLLM_TUI_ALTSCREEN` | `1` | Set to `0` to draw the TUI inline below the shell's output instead of on the alternate screen: the transcript then stays in the terminal's scrollback (scroll, search and copy after exit) |
| `LZLLM_HWPROFILE` | `1` | Set to `0` to ignore `~/.lzllm/hardware.json` from `lzllm tune` (GPUs in index order, no predictions) |
| `LZLLM_EH_COMPACT` | `1` | Compression time: set to `0` to write `EH v2` lane lengths as `int16` (older layout, for A/B); both layouts load |
| `LZLLM_NGRAM_REF` | `0` | Set to `1` when compressing Qwen4-MoE to reference the n-gram table (~41 GB) in the source checkpoint instead of copying it (the source must then be kept) |
| `LZLLM_KQ_GROUPED` | `1` | Set to `0` to run GGUF k-quant MoE experts one by one in decode instead of one grouped GEMV |
| `LZLLM_GGUF_ZEROCOPY` | `1` | Qwen3-MoE / GLM-4-MoE GGUF import: the manifest references the .gguf bytes (no copy, no extra disk); `0` writes re-laid-out `weights-*.safetensors` as before ([spec](spec/SPEC_39_glm4_moe.md)) |
| `LZLLM_DN_INV` | `auto` | Qwen3.5 / Qwen4 prefill: solve DeltaNet's triangular systems with a blocked inverse (forward substitution in 16 x 16 blocks, then block merges) instead of trsm. `auto`: on gfx12 only (R9700, where rocBLAS trsm is slow), `0`: always trsm, `1`: on every GPU ([spec](spec/SPEC_37_deltanet_inverse.md)) |
| `LZLLM_SPEC` | `1` | Set to `0` to disable speculative decoding with n-gram drafts (`LZLLM_SPEC_K`: most drafted tokens per step, default `7`; [spec](spec/SPEC_46_speculative_decoding.md)) |
| `LZLLM_BATCH` | `1` | Set to `0` to stop decoding concurrent requests in one batched forward (KV slots still keep each conversation's cache; [spec](spec/SPEC_48_batched_decode.md)) |
| `LZLLM_KQ_MM` | `1` | Set to `0` to disable the fused GGUF k-quant prefill GEMM (GEMV for decode, dequantize + GEMM above `LZLLM_FUSED_MAX_M`) |

---

## Usage

### Basic Workflow (TUI)

Run `lzllm` with no arguments to open the inline TUI (3×3 dot startup banner, live per-GPU utilization/VRAM status). Plain text goes to the loaded model; lines starting with `/` run commands (`Tab / →` completes, `↑↓` walks history, mouse wheel / `PgUp` `PgDn` scroll the transcript and `Enter` returns to its end, `Esc / Ctrl+C` stops generation, `Ctrl+D` exits). On the alternate screen the TUI captures the mouse so the wheel scrolls the transcript instead of arriving as `↑↓`; select text with `Shift` + drag.

```text
> /pull Qwen/Qwen3-8B
  ━━━━━━━━━━━━━━━━━━──────────  64%  9.80 GiB / 15.26 GiB  412 MiB/s
> /estimate Qwen--Qwen3-8B
> /compress Qwen--Qwen3-8B speed                     # speed (ZN4-RS) | capacity (EH v2) | none
> /compress Qwen--Qwen3-30B-A3B balanced            # fit the GPUs here (MoE experts -> EH v2 per layer; or --budget 41)
> /export Qwen--Qwen3-8B-speed --check               # Verify byte-for-byte SHA-256 match with source checkpoint
  ✓ identical to the source (sha256 verified)
> /load Qwen--Qwen3-8B-speed --gpus 1,0 --ctx 8192
  cuda:1   36 layers + embed, head          14.9 / 20.4 GiB
  ✓ loaded Qwen--Qwen3-8B-speed (12s)
> /set template.enable_thinking false
> How tall is Mount Fuji?
Mount Fuji is approximately 3,776 meters tall...
12 prompt tok @ 310 Tok/s · 45 tok @ 55.1 Tok/s
```

### TUI Commands

| Command | Description |
| :--- | :--- |
| `/list` / `/gpus` / `/help` | List sources, compressed models (policy, size, ratio, export status, ZN4/EH/RAW counts) & free disk; inspect GPUs; show help |
| `/pull <org/name>` / `/import <dir> [org/name]` | Download from Hugging Face or register a local directory (fetches missing tokenizer files) |
| `/import-gguf <file> --hf <org/name\|dir> [--name N]` | Register a GGUF file (config + tokenizer from `--hf`) |
| `/estimate <src>` | Estimate per-policy compressed sizes (`raw`, `speed`, `capacity`) and the `balanced` budget range (optional); after `/tune`, also ranks the policies by predicted decode speed on this machine |
| `/api` | The OpenAI- and Ollama-compatible API started with the TUI (default `127.0.0.1:8000`): URL, live `/health` check, requests, last error |
| `/tune [--kernels]` | Measure this machine (see [Hardware Auto-Tuning](#hardware-auto-tuning)) |
| `/compress <src> [speed\|balanced\|capacity\|none] [--budget GiB] [--name N]` | Losslessly compress a source model (`balanced` without `--budget` fits the GPUs here) |
| `/export <model> [--check] [--out DIR]` | Rebuild source safetensors byte-for-byte (`--check` verifies SHA-256 without writing) |
| `/rm <name>... [-y] [--force]` | Delete compressed or source models (shows the plan and asks once; protects non-restorable sources unless `--force`) |
| `/plan <model>` / `/load <model> [--gpus 1,0] [--ctx 8192] [--seqs 1] [--no-offload]` / `/unload` | Inspect placement plan, load GPUs in fill order (automatic dual-PCIe offload on 2+ GPUs), or unload. `--seqs N`: KV slots for API requests served at once |
| `/set [key] [value]` / `/reset` / `/clear` / `/quit` | Configure `temperature`, `max_tokens`, `top_p`, `top_k`, `seed`, `system`, `template.<var>`; reset/clear/quit |

### CLI Subcommands

```bash
lzllm                                                      # Launch the inline TUI (default; also `lzllm tui`)
lzllm pull Qwen/Qwen3-8B                                   # Download model from Hugging Face
lzllm import /path/to/model --repo Qwen/Qwen3-8B           # Register local model directory
lzllm import-gguf model-Q4_K_M.gguf --hf unsloth/Llama-3.3-70B-Instruct   # Register a GGUF (config + tokenizer from --hf)
lzllm list                                                 # Sources, compressed models, free disk (~10 ms, no engine)
lzllm gpus                                                 # GPUs and usable VRAM
lzllm estimate Qwen--Qwen3-8B                              # Compressed size per policy (+ ranking after `tune`)
lzllm compress Qwen--Qwen3-8B --policy speed               # speed (ZN4-RS) | capacity (EH v2) | none
lzllm compress Qwen--Qwen3-30B-A3B --policy balanced       # Fit the GPUs here (auto budget)
lzllm compress Qwen--Qwen3-30B-A3B --policy balanced --budget-gb 41 --name qwen3-30b-41g   # Fixed budget
lzllm export Qwen--Qwen3-8B-speed --check                  # Verify byte-for-byte SHA-256 (--out to rebuild)
lzllm rm <name>... [-y] [--force]                          # Safely remove models
lzllm plan Qwen--Qwen3-8B-speed --gpus 1,0 --ctx 8192      # Compute GPU placement & offload plan
lzllm run Qwen--Qwen3-8B-speed --prompt "..." --seed 42 --template-var enable_thinking=false
lzllm bench Qwen--Qwen3-8B-speed --gpus 0 --ctx 4096       # Prefill & 256-token decode benchmark
lzllm bench Qwen--Qwen3-8B-speed --ctx 32768 --at 8192,32768  # + decode at those context positions
lzllm selftest [--gpus 0,1]                                # Bit-exact kernel self-test
lzllm tune [--kernels] [--gpus 0] [--keys zn4.m1 eh.m1]    # Measure this machine; kernel configs where needed
lzllm check-template [model...] [--dir DIR]                # Verify the Rust chat templates vs transformers
lzllm api --model Qwen--Qwen3-8B-speed --port 8000         # OpenAI- and Ollama-compatible HTTP API (/v1/..., /api/...)
```

---

### OpenAI-Compatible API

```bash
lzllm api --model Qwen--Qwen3-8B-speed [--port 8000] [--host 127.0.0.1] [--gpus 1,0] [--ctx 8192] [--seqs auto] [--api-key KEY]
```

Serves the OpenAI API (`GET /v1/models`, `POST /v1/chat/completions` (streaming or not, `usage`, `stop`, `seed`, `stream_options.include_usage`), `POST /v1/completions`, `GET /health`) and the Ollama API (below), so the `openai` SDK, AnythingLLM, Open WebUI or editor plugins can use a compressed model ([spec](spec/SPEC_28_openai_api.md)). A request naming another compressed model loads it (one at a time). `chat_template_kwargs` passes template variables (e.g. `{"enable_thinking": false}`), `top_k` is accepted as an extension. `logprobs` (chat: `logprobs` + `top_logprobs`, completions: `logprobs`, up to 20 alternatives, streaming too) are the raw log-probabilities before temperature / top-p ([spec](spec/SPEC_47_logprobs.md)). Images are not supported (400). It listens on `127.0.0.1` only by default; set `--api-key` (or `LZLLM_API_KEY`) before using `--host 0.0.0.0`.

- **Concurrent requests** — the model gets `--seqs` KV slots (`auto`: up to 4 that fit without moving more to host memory; `1`..`16`). Each request takes a slot and the running ones decode together in one batched forward, so the total speed grows with the number of requests (Benchmarks §4). A slot keeps its conversation's KV: users who alternate do not re-prefill their history, and a prompt prefix cached in another slot (a shared system prompt, `n > 1`) is copied instead of recomputed ([spec](spec/SPEC_48_batched_decode.md)). Batched rows round differently from a lone request, so greedy or seeded output can change when other requests run at the same time (the distribution does not). Dense and MoE models; the Llama variants without a fused path (OLMo-2, Granite, SmolLM3) keep each conversation's KV but take turns instead of batching, and Qwen3.5 / Qwen4 have one slot (their linear-attention state is per sequence).
- **`n` up to 16** — one generation per choice (`seed + k` for choice k), sharing the prompt's KV and batched ([spec](spec/SPEC_49_api_tools_n.md)).
- **Tools / function calling** — `tools` (or `functions`) go to the chat template; the output is parsed into `tool_calls` (`finish_reason: "tool_calls"`, streamed as `delta.tool_calls`) for the Hermes / Qwen `<tool_call>`, GLM, Mistral `[TOOL_CALLS]`, gpt-oss harmony and Llama 3.x JSON formats. Tool results come back as `role: "tool"` messages. `tool_choice`: `auto`, `none`, `required` or a named function (forced for the Hermes format) ([spec](spec/SPEC_49_api_tools_n.md)).
- **Ollama API** — the same server also answers Ollama clients (AnythingLLM, Open WebUI's Ollama connection, Continue, the `ollama` package): `GET /api/tags`, `POST /api/show` (`context_length` = the loaded ctx, `capabilities`), `GET /api/ps`, `GET /api/version`, `POST /api/chat` and `POST /api/generate` (streamed as NDJSON by default, closing line with `eval_count` / durations), plus `GET /` → `Ollama is running`. `options` (`temperature`, `top_p`, `top_k`, `seed`, `num_predict`, `stop`), `format` (`"json"` or a schema), `tools` and `think` map to the OpenAI fields above; `num_ctx` and `keep_alive` are ignored (the ctx is set at load). In AnythingLLM pick **Ollama** with base URL `http://127.0.0.1:8000` (no trailing `/`; run with `--port 11434` to use Ollama's default), or **Generic OpenAI** with `http://127.0.0.1:8000/v1`. With `--api-key`, put the key in AnythingLLM's Ollama auth token. AnythingLLM in Docker reaches the host as `http://host.docker.internal:8000`, which needs `--host 0.0.0.0` (and `--api-key`) ([spec](spec/SPEC_51_ollama_api.md)).
- **Structured output** — `response_format: {"type": "json_object"}` or `{"type": "json_schema", ...}` masks every token the grammar does not allow, so the output always parses (object keys in schema order, `required`, types, `enum` / `const`, `anyOf`, `$ref`; `pattern` / length / range limits are not enforced). The mask is built in the front end while the GPU computes the next token: Qwen3-8B decodes at 49.0 vs 49.4 Tok/s without it ([spec](spec/SPEC_50_structured_output.md)).

The TUI starts the same API too (`lzllm` listens on `127.0.0.1:8000`; `--api-port`, `--api-host`, `--api-key`, `--no-api` or `LZLLM_TUI_API=0`). It answers with the model loaded by `/load` (another model name: 409, none loaded: 503). The status bar shows an `api` row (URL, ready / no model, requests, last request, errors) and `/api` shows details including a live `GET /health` check ([spec](spec/SPEC_29_tui_api.md)).

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Qwen--Qwen3-8B-speed", "messages": [{"role": "user", "content": "Hello"}], "stream": true}'
```

### Hardware Auto-Tuning

`lzllm tune` (TUI: `/tune`) measures this machine once and saves `~/.lzllm/hardware.json` ([spec](spec/SPEC_26_hardware_autotune.md)): per GPU, the `ZN4-RS` / `EH v2` / BF16 GEMV throughput and the PCIe speed (pinned host to VRAM), PCIe to all GPUs at once, and host memory. While the GPUs present match the measured ones:

* **GPU order:** `/load`, `/plan`, `run`, `bench` without `--gpus` put the fastest GPU (`ZN4-RS` GEMV) first, so it holds the most layers.
* **Offload streaming:** host-offloaded layers stream over two PCIe links at once only if that is measurably faster (unless `LZLLM_OFFLOAD_DUAL` is set).
* **Policy ranking:** `/estimate` ranks `speed` / `balanced` (auto budget) / `capacity` by predicted decode speed. The prediction counts only weight reads (no attention or launch overhead), so it is shown relative to the fastest.
* **Kernel configs:** GPUs without measured defaults (anything but `gfx1201` / `gfx1100`) and not yet in `tuning.json` also get the kernel launch-config search (`--kernels` forces it).

Measured on R9700 + RX 7900 XTX: GEMV `ZN4-RS` 599 / 712 GB/s, PCIe 14.4 / 14.1 GB/s (28.1 GB/s to both at once), so the 7900 XTX (`cuda:1`) goes first. Qwen2.5-14B `speed`, `ctx 4096`: decode **34.2 Tok/s** (auto order `1,0`) vs 26.9 Tok/s (`0,1`), prefill 1558 vs 1924 Tok/s (the R9700 is faster at prefill; decode is what the order optimizes). Pass `--gpus` to choose yourself; `LZLLM_HWPROFILE=0` ignores the file.

## Benchmarks

All numbers are measured with `lzllm bench` (continuous 256-token decode). Units are unified to `GiB` and `Tok/s`.

### 1. Single-GPU Comparison (Uncompressed BF16 vs `ZN4-RS`)

| Model (Config) | GPU | Format | Raw (GiB) | Compressed (GiB) | Size Ratio | Raw (Tok/s) | Compressed (Tok/s) | Tok/s Ratio |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-8B** (`ctx 4096`) | AMD RX 7900 XTX | `ZN4-RS` | 16.6 | **14.2** | 1.17× | 28.3 | **61.7** | **2.18×** |
| **Qwen3-8B** (`ctx 4096`) | AMD R9700 | `ZN4-RS` | 16.6 | **14.2** | 1.17× | 29.0 | **49.1** | **1.69×** |
| **Qwen3-4B** (`ctx 1024`, offload) | NVIDIA RTX 3070 (8 GiB) | `ZN4-RS` | 7.5 | **5.8** | 1.29× | 8.9 | **23.6** | **2.65×** |
| **Qwen3-4B** (`ctx 4096`, offload) | NVIDIA RTX 3070 (8 GiB) | `ZN4-RS` | 7.5 | **5.8** | 1.29× | 7.8 | **16.8** | **2.15×** |
| **Qwen3-0.6B** (tiny model ref.) | NVIDIA RTX 3070 (8 GiB) | `ZN4-RS` | 1.4 | **1.1** | 1.24× | 117.5 | 100.0 | 0.85× |

* Size Ratio reflects total measured VRAM including uncompressed embeddings and KV cache (weights-only `ZN4-RS` compression ratio is `1.30×` on Qwen3-8B).
* With `EH v2` (capacity-oriented), Qwen3-8B shrinks to `13.1 GiB` (`17.1 Tok/s` on RX 7900 XTX / `16.8 Tok/s` on R9700), and Qwen3-4B on RTX 3070 shrinks to `5.3 GiB` (3 offloaded layers, `15.8 Tok/s`, `1.78×`).
* **Qwen2.5-14B** (`ctx 16384`), which overflows a single R9700 uncompressed, fits on one R9700 with `ZN4-RS` at `26.7 Tok/s` (`34.8 Tok/s` across 2 GPUs at `ctx 8192`).
* The Qwen3-8B (`ZN4-RS` and `EH v2` Tok/s), OLMo-2, Gemma 3 and gpt-oss rows were re-measured on 2026-12-08 with the Triton launch cache and the fused decode paths ([spec/SPEC_41_fast_launch.md](spec/SPEC_41_fast_launch.md)); the RTX 3070 rows are earlier measurements.
* Prefill runs decompress-then-GEMM (~`0.6×` raw). Tiny 0.6B models are kernel-launch-overhead bound rather than memory-bandwidth bound, so raw BF16 is faster at that scale.

### 2. Additional Architectures & MoE Real-Model Results

| Model (Config) | GPU | Format | Compressed (GiB) | Weight Ratio | Decode (Tok/s) | Prefill (Tok/s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **OLMo-2-1B-Instruct** (16L, Dense) | AMD R9700 | `ZN4-RS` | — | 1.27× | **77.6** | 17,271 |
| **Gemma-3-1B-it** (26L, Dense) | AMD R9700 | `ZN4-RS` | — | 1.25× | **66.1** | 19,456 |
| **Muse-Glimmer-1.5-30B** (52L, Dense · text model) | R9700 + 7900 XTX | `ZN4-RS` | 38.9 | 1.31× | **16.3** | 886 |
| **gpt-oss-20b** (24L, MoE · MXFP4 experts as is) | AMD R9700 | `ZN4-RS` | 13.3 | — | **71.1** | 1,822 |
| **Qwen3-30B-A3B** (48L, MoE) | R9700 + 7900 XTX | `ZN4-RS` | 42.9 | 1.33× | **17.5** | 344 |
| **Qwen3-30B-A3B** (48L, MoE · `--budget-gb 41`) | R9700 + 7900 XTX | `balanced` (`EH v2` + `ZN4-RS`) | 41.0 | 1.39× | **17.3** | 349 |
| **Qwen3-30B-A3B** (48L, MoE) | R9700 + 7900 XTX | `EH v2` | 40.0 | 1.44× | **17.5** | 335 |
| **Qwen3.5-MoE (35B-A3B)** (40L VRAM, grouped) | R9700 + 7900 XTX | `EH v2` | — | — | **15.1** | 74 |
| **Qwen3.5-MoE (35B-A3B)** (4L offload, grouped) | R9700 + 7900 XTX | `ZN4-RS` | — | — | **12.9** | 78 |
| **Qwen3.5-MoE (35B-A3B)** (4L offload, 2026-12-04) | R9700 + 7900 XTX | `ZN4-RS` | 49.1 | 1.31× | **14.9** | 91 |
| **Qwen3.5-MoE (35B-A3B)** (all VRAM, 2026-12-04) | R9700 + 7900 XTX | `balanced` (`EH v2` experts + `ZN4-RS`) | 44.4 | 1.45× | **18.9** | 78 |

> Muse-Glimmer-1.5-30B (2026-12-21, `lzllm bench`, `ctx 16384`): the text model's weights the engine loads; 14.4 Tok/s at context position 8192; the vision tensors (kept for export) bring the model to 42.4 GiB, and `export --check` reproduces all 12 source files ([spec](spec/SPEC_52_muse_glimmer.md)).
>
> The two 2026-12-04 rows were measured with `lzllm bench` (`ctx 4096`) on the same day, in separate runs. Compressed size is the weights the engine loads (the balanced model, `--policy balanced --budget-gb 44.4`: every routed expert in `EH v2` with compact lane lengths, attention and `lm_head` in `ZN4-RS`; it also stores 1.9 GiB of MTP / vision tensors for `lzllm export`; `export --check` reproduces all 16 source files). With compact lane lengths, Qwen3-30B-A3B in `EH v2` is estimated at `38.6 GiB` (`1.474×`, previously `1.450×` for the same tensors).
>
> On Qwen3.5-MoE, grouping the 8 routed experts into a single grouped GEMV launch sped up decode by `1.93×` on `EH v2` (`7.85 → 15.1 Tok/s`) and `1.69×` on `ZN4-RS` (`7.63 → 12.9 Tok/s`). For multi-GPU host-offloaded dense models, dual-PCIe parallel streaming (`LZLLM_OFFLOAD_DUAL=1`, [spec/SPEC_22_dual_pcie_offload.md](spec/SPEC_22_dual_pcie_offload.md)) speeds up decode by **1.5×–2.0×** (Qwen2.5-14B `speed`, R9700 + RX 7900 XTX: `2.7 → 5.4 Tok/s` at 12 offloaded layers).

### 3. Speculative Decoding (n-gram drafts)

Decode verifies drafted tokens copied from the prompt / earlier output (prompt lookup) in one forward of up to 8 tokens; with sampling, rejection sampling keeps the model's distribution. How many drafted tokens to verify is chosen from the measured cost of a multi-token forward on that GPU and the running acceptance rate, so text that does not repeat its input stays at plain decode speed. Dense and MoE engines (MoE experts for 2–16 tokens run as one grouped GEMV); not Qwen3.5 / Qwen4 (their linear-attention state does not roll back). `LZLLM_SPEC=0` turns it off ([spec](spec/SPEC_46_speculative_decoding.md)). `lzllm bench` measures plain decode.

| Model | GPU | Task | Plain (Tok/s) | Speculative (Tok/s) | Ratio | Accepted |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-8B `ZN4-RS` | RX 7900 XTX | Rewrite code | 60.1 | **215.8** | 3.59× | 87% |
| Qwen3-8B `ZN4-RS` | RX 7900 XTX | Summarize with quotes | 60.7 | **76.0** | 1.25× | 31% |
| Qwen3-8B `ZN4-RS` | RX 7900 XTX | Free story | 61.6 | **60.1** | 0.97× | 3% |
| Qwen3-8B `ZN4-RS` | R9700 | Rewrite code | 48.1 | **235.2** | 4.89× | 85% |
| Qwen3-8B `ZN4-RS` | R9700 | Summarize with quotes | 48.5 | **68.2** | 1.41× | 28% |
| Qwen3-8B `ZN4-RS` | R9700 | Free story | 49.3 | **50.8** | 1.03× | 6% |
| gpt-oss-20b `ZN4-RS` | R9700 | Summarize with quotes | 69.9 | **90.4** | 1.29× | 80% |

> 384 generated tokens, temperature 0 (temperature 0.7 in the spec: e.g. 2.74× / 4.50× for the code rewrite). Greedy output can differ from plain decode after a near-tie, since the multi-token forward rounds differently.

### 4. Concurrent Requests (batched decode)

Requests that run at the same time each take a KV slot and decode together in one forward: the weights are read once for all of them (M = 2–16 fused GEMV), so the total throughput grows with the number of requests ([spec](spec/SPEC_48_batched_decode.md)). `tests/bench_batch.py`: N requests sent at once through the engine daemon, 256 new tokens each, greedy, no speculative decoding; total = all generated tokens / wall time including prefill.

| Model | GPU | Requests | Total (Tok/s) | Ratio |
| :--- | :--- | ---: | ---: | ---: |
| Qwen3-8B `ZN4-RS` | R9700 | 1 | 49.6 | 1.00× |
| Qwen3-8B `ZN4-RS` | R9700 | 2 | 93.1 | 1.88× |
| Qwen3-8B `ZN4-RS` | R9700 | 4 | 156.7 | 3.16× |
| Qwen3-8B `ZN4-RS` | R9700 | 8 | **342.1** | 6.90× |
| Qwen3-8B `ZN4-RS` | RX 7900 XTX | 1 | 60.4 | 1.00× |
| Qwen3-8B `ZN4-RS` | RX 7900 XTX | 2 | 81.3 | 1.35× |
| Qwen3-8B `ZN4-RS` | RX 7900 XTX | 4 | 134.1 | 2.22× |
| Qwen3-8B `ZN4-RS` | RX 7900 XTX | 8 | **289.0** | 4.78× |

> On the RX 7900 XTX (gfx1100) the fused GEMV for 2–8 rows still costs about 1.5× one row (spec/SPEC_45), which limits the gain at 2–4 requests.

### 5. Long-Context Quality Verification (WikiText-2 · 2,048 Tokens)

Even under default fused kernels, perplexity (PPL) and mean KL divergence stay on par with standard cross-GPU BF16 rounding variance (`HF-B`), confirming zero systematic quality loss. With `LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0`, hidden states and prefill logits match Hugging Face `transformers` bit-for-bit on the same GPU.

| Model | Configuration | PPL | Mean KL (nats) | Top-1 Match |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-8B** | HF BF16 Baseline (R9700) | 6.8693 | 0 | 100.00% |
| **Qwen3-8B** | HF BF16 Cross-GPU Ref (RX 7900 XTX) | 6.8663 | 6.40e-4 | 98.88% |
| **Qwen3-8B** | `ZN4-RS` (R9700) | **6.8610** | 8.11e-4 | **98.94%** |
| **Qwen3-8B** | `EH v2` (R9700) | **6.8636** | 6.46e-4 | **98.83%** |
| **Qwen3.5-MoE (35B-A3B)** | HF BF16 Baseline (R9700) | 4.9795 | 0 | 100.00% |
| **Qwen3.5-MoE (35B-A3B)** | HF BF16 Cross-GPU Ref (RX 7900 XTX) | 4.9997 | 1.34e-2 | 95.76% |
| **Qwen3.5-MoE (35B-A3B)** | `ZN4-RS` (2 GPUs · offload) | **4.9780** | 1.37e-2 | **96.37%** |
| **Qwen3.5-MoE (35B-A3B)** | `EH v2` (2 GPUs · all VRAM) | **4.9672** | 1.35e-2 | **95.70%** |

---

### 6. GGUF Models (auxiliary: llama.cpp k-quants run as is, not losslessly compressed)

| Model (Config) | GPU | Format | Weights (GiB) | Load (s) | Decode (Tok/s) | Prefill (Tok/s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **Llama-3.3-70B-Instruct** (80L, `ctx 4096`, all VRAM) | R9700 + RX 7900 XTX | `GGUF Q4_K_M` | 39.6 | 41 | **8.2** | 157 |
| **Qwen4-35B-A3B** (40L MoE, `ctx 4096`, all VRAM) | R9700 | `GGUF Q4_K_M` | 19.9 | 42 | **13.8** | 59 |

* Placement: 50 layers + embedding on R9700 (26.9 / 27.1 GiB), 30 layers + head on RX 7900 XTX (17.2 / 20.4 GiB); runs under `MemoryMax=18G`. Answers in Japanese and English and simple arithmetic (`17 × 23 = 391`) are correct; the TUI chats with it.
* Prefill is the 734-token prompt (time to first token 4.7 s). Decode is a GEMV that unpacks the GGUF blocks in registers (~300–450 GB/s); prefill picks GEMV, a fused dequantize + `tl.dot` GEMM, or dequantize + BF16 GEMM per GPU, type, and M (`lzllm/kernels/kquant.py`, measured with `tests/bench_kquant.py`).
* Correctness: `tests/test_kquant.py` (every type vs llama.cpp's reference dequantization) and `tests/test_gguf_vs_hf.py` (Llama-3.2-1B-Instruct `Q4_K_M` vs `transformers`: all layers bit-exact with `LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0`, 32/32 greedy tokens identical in both modes, on both GPUs).

---

## Related Docs

* [spec/SPEC_20_moe_compression.md](spec/SPEC_20_moe_compression.md) — Compact `EH v2` lane lengths & read-weighted `balanced` MoE compression
* [spec/SPEC_22_dual_pcie_offload.md](spec/SPEC_22_dual_pcie_offload.md) — Dual-GPU parallel PCIe host offload for dense models
* [spec/SPEC_19_gguf_kquant.md](spec/SPEC_19_gguf_kquant.md) — Direct GGUF k-quant execution
* [spec/SPEC_31_gguf_qwen4.md](spec/SPEC_31_gguf_qwen4.md) — Qwen4-MoE GGUF import
* [spec/SPEC_23_tui_logo.md](spec/SPEC_23_tui_logo.md) — TUI startup logo banner
* [spec/SPEC_rust_frontend.md](spec/SPEC_rust_frontend.md) — Rust CLI / inline TUI & engine daemon design
* [spec/SPEC_cuda_validation.md](spec/SPEC_cuda_validation.md) — NVIDIA CUDA validation notes
* [AGENTS.md](AGENTS.md) — Development, testing, and feature specification (`spec/`) rules

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

# AGENTS.md

Project guide and rules for AI coding agents working in the `lzllm` repository.

## 1. Project Overview & Core Invariants

`lzllm` is a lossless-compressed BF16 LLM runtime (ZN4-RS / EH v2) that keeps compressed weights directly in VRAM and decodes on the fly inside fused Triton kernels.

**Non-negotiable invariants:**
- **Zero weight loss:** Decompressed `ZN4-RS` and `EH v2` tensors must match original BF16 checkpoints bit-for-bit, and `lzllm export --check` must reproduce original safetensors files with matching SHA-256 digests.
- **HF parity path:** With `LZLLM_FUSED_MAX_M=0` and `LZLLM_FUSED_OPS=0`, hidden states and prefill logits must match Hugging Face `transformers` bit-for-bit on the same GPU architecture.
- **Lossless first:** The project's purpose is lossless BF16 compression. GGUF (llama.cpp quantized files) is an auxiliary compatibility feature: keep it working, but do not add new GGUF quantization types or architectures; support new models through HF BF16 checkpoints + `compress` (spec/SPEC_32_model_roadmap.md §0).
- **Zero-copy format:** On-disk safetensors layout (`models/<name>/`) matches VRAM layout (`layout: "t16"` for tiled ZN4-RS); do not introduce load-time re-encoding.

## 2. Repository Map

- `lzllm/kernels/` — Triton encoders & kernels (`zn4.py`, `eh.py`, `ops.py`, `tuning.py`)
- `lzllm/` — Runtime engine (`model.py`, `moe.py`, `qwen35.py`, `qlinear.py`, `compress.py`, `export.py`, `placement.py`, `engine.py`, `gpu.py`, `serve.py`, `hwprofile.py`, `selftest.py`); no user-facing commands (the Rust `lzllm` starts it as `python -m lzllm.serve`)
- `rust/` — the only user-facing command: Rust CLI & inline `ratatui` TUI talking to the engine (`lzllm/serve.py`) over Unix socket + MessagePack. New commands go here, backed by a serve op (spec/SPEC_27_rust_only_frontend.md)
- `tests/` — Kernel parity, HF bit-exact checks, long-context PPL/KL, and ROCm/CUDA repro scripts
- `web/` — Static bilingual (JP/EN) landing & docs site (monochrome black/white + green console theme, 2D Unicode quantum-dot TUI animation)
- `spec/` — Design specifications for new features (see Section 3)
- Reference docs: `README.md`, `spec/SPEC_rust_frontend.md`, `spec/SPEC_cuda_validation.md`

## 3. Feature Specification Rule (`spec/`)

Before implementing any **new feature**, create a specification file under `spec/` using the naming convention:

```text
spec/SPEC_<IssueId>_<functionName>.md
```

- Example: `spec/SPEC_42_grouped_moe_gemv.md`
- Include: goal & scope, inputs/outputs or format layout, edge cases & invariants (especially bit-exactness / memory bounds), and a verification plan (tests and benchmark criteria).
- Keep the spec updated if the design changes during implementation.

## 4. Environment, Build & Verification Commands

Use `.venv/bin/python` and `rust/target/release/lzllm` (build with `cd rust && cargo build --release`; Python managed with `uv`: `uv sync --extra rocm` on AMD ROCm 7.2, `uv sync --extra cuda` on NVIDIA Ampere `sm_80+`).

Run the relevant checks after edits:
- **Kernel changes (`lzllm/kernels/`):**
  ```bash
  ./rust/target/release/lzllm selftest
  .venv/bin/python tests/test_kernels.py
  .venv/bin/python tests/test_zn4_tiled.py
  .venv/bin/python tests/test_ops.py
  ```
- **Model / architecture changes (`model.py`, `moe.py`, `qwen35.py`):**
  ```bash
  LZLLM_FUSED_MAX_M=0 LZLLM_FUSED_OPS=0 .venv/bin/python tests/test_arch_vs_hf.py
  ```
- **MoE grouped GEMV changes:**
  ```bash
  .venv/bin/python tests/test_grouped_gemv.py
  ```
- **Rust frontend changes (`rust/`):**
  ```bash
  cd rust && cargo test && cargo build --release
  ./rust/target/release/lzllm check-template
  ```
- **Performance benchmarks:** Use `lzllm bench <model>` (256-token continuous decode; requires `--ctx >= 768`; `--at 8192,32768` adds decode at those context positions, spec/SPEC_43_bench_ctx.md).
- **Memory safety for large real-model tests:** Wrap heavy scripts (`tests/test_qwen35_real.py`, `tests/test_ppl_kl.py`, `lzllm bench`, etc.) in a memory cap to prevent system OOM. Always cap swap too: `MemoryMax` alone lets the scope fill swap until systemd-oomd kills the whole desktop session:
  ```bash
  systemd-run --user --scope -p MemoryMax=18G -p MemorySwapMax=2G .venv/bin/python tests/test_qwen35_real.py ...
  ```

## 5. Known Hardware & Numerical Pitfalls (Do Not Regress)

- **ROCm 7.2 cross-GPU copy crash:** On non-P2P mixed-arch GPUs (`gfx1201` + `gfx1100`), direct `x.to("cuda:1")` causes a segfault (exit 139) during `hsa_shut_down`. Always route cross-GPU tensor moves through `lzllm.gpu.move`.
- **ROCm 7.2 `trsm` sticky error:** Keep the `hipErrorNoBinaryForGpu` error-clearing workaround in `qwen35._solve_unit_lower`.
- **HIP Graphs:** Keep `LZLLM_GRAPHS` disabled by default on ROCm 7.2 (known host memory corruption under repeated graph replay; see `tests/repro_hipgraph_crash.py`).
- **RoPE precision & device:** Compute RoPE `inv_freq`, `cos`, and `sin` in `fp32` **on GPU** to match HF `transformers` rounding on long prompts. Do not switch to `float64` or CPU generation.
- **NVIDIA Triton correctness:** Preserve `enable_fp_fusion=False` (prevents FMA rounding drift in RoPE) and `tl.debug_barrier()` in ZN4 decode (prevents escape overwrite races).
- **Host memory leaks on compress:** Keep `.clone()` before GPU transfer (`_to_gpu`) so ROCm does not pin safetensors mmap pages into swap.
- **Never commit** model weights (`~/.lzllm`), large benchmark artifacts, or temporary logs.

## 6. Coding Conventions

- Keep implementations minimal, direct, and low-dependency across Python, Rust, and `web/`.
- When adding kernel or runtime optimizations, provide an `LZLLM_*` environment-variable kill switch for A/B correctness and speed verification (following `LZLLM_FUSED_OPS`, `LZLLM_MOE_GROUPED`, `LZLLM_ZN4_ROWMAJOR`, `LZLLM_ZN4_PREFETCH`).
- When fixing a subtle runtime or hardware bug, add a minimal reproducer or regression test under `tests/`.

## 7. Documentation & Website Sync (`README.md` & `web/`)

When adding or changing CLI/TUI commands, supported models, or verified benchmarks:
- Update `README.md` and keep `web/index.html` + `web/i18n.js` (both `ja` and `en`) in sync.
- Follow `web/` conventions:
  - Theme: Monochrome dark console (black/white + `#7ece9c` green accent); 2D quantum-dot TUI defaults to `ZN4-RS`.
  - Benchmark formatting: unify units to `GiB` and `Tok/s`, name compression formats explicitly (`ZN4-RS`, `EH v2` — not `Speed`/`Capacity`), separate size ratio and Tok/s ratio, avoid text inside numeric cells, and keep table cells `white-space: nowrap` with horizontal scroll.

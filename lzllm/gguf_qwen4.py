"""GGUF import for Qwen4-MoE (llama.cpp architecture "qwen4exp"), spec/SPEC_31_gguf_qwen4.md.

llama.cpp's converter (conversion/qwen4exp.py, on top of the Qwen3.5 / Qwen3-Next one) changes the checkpoint;
this undoes it so the engine (lzllm/qwen4.py) sees HF names, shapes and row orders:

  * zero-centred RMSNorm gammas are stored as 1 + w (all `*norm.weight` but linear_attn.norm, plus the PLE and
    indexer norms)                                                      -> w = g - 1
  * A_log is stored as -exp(A_log)                                      -> A_log = log(-a)
  * linear-attention V heads are reordered from grouped (per K head) to tiled order: V rows of in_proj_qkv,
    in_proj_z, in_proj_b / a, A_log, dt_bias, the V channels of conv1d, the input columns of out_proj
                                                                        -> back to grouped
  * merged weights [a | b]: in_proj_qkv | in_proj_z, in_proj_b | in_proj_a (linear layers),
    hc down | inject (every block)                                       -> split
  * split weights: indexer q / k projections, routed experts gate / up (stacked over experts)
                                                                         -> index_qk_proj, per-expert gate_up
  * conv1d kernels squeezed                                             -> [C, 1, K]

Quantized tensors keep their blocks (rows are independent, so row slices / permutations / concatenations and
permutations of whole blocks within a row are exact). The model directory gets safetensors with HF names
(QLinear formats q4_k / q5_k / q6_k / q8_0, F32 / BF16 small tensors as raw BF16 / F32); the n-gram table
(IQ4_NL, ~10 GB) is not copied: the manifest points at its rows in the .gguf file.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from .gguf import GGUF, KQUANT, TYPES

SHARD_BYTES = 2 << 30
# qwen3moe / glm4moe: reference the GGUF's bytes from the manifest instead of writing a re-laid-out copy
# (spec/SPEC_39_glm4_moe.md §6); 0 = write weights-*.safetensors as before
ZEROCOPY = os.environ.get("LZLLM_GGUF_ZEROCOPY", "1") != "0"


def split_files(first: Path) -> list[Path]:
    """All files of a split GGUF (name-0000i-of-0000n.gguf), or [first]."""
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", first.name)
    if not m:
        return [first]
    n = int(m.group(3))
    files = [first.with_name(f"{m.group(1)}-{i:05d}-of-{m.group(3)}.gguf") for i in range(1, n + 1)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise ValueError(f"split GGUF: missing {', '.join(missing)}")
    return files


class _Tensors:
    """GGUF tensors of all split files: name -> (GGUF, TensorInfo)."""

    def __init__(self, files: list[Path]):
        self.gs = [GGUF(f) for f in files]
        self.meta = {}
        self.t = {}
        for g in self.gs:
            self.meta.update(g.meta)
            for n, ti in g.tensors.items():
                self.t[n] = (g, ti)

    def has(self, n: str) -> bool:
        return n in self.t

    def type(self, n: str) -> str:
        return self.t[n][1].type_name

    def array(self, n: str) -> tuple[str, np.ndarray]:
        """(type name, array): float types as float32 / bf16 (uint16) [shape], block types as u8 [rows, row bytes]
        (3-D expert stacks as u8 [E, rows, row bytes])."""
        g, ti = self.t[n]
        tn = ti.type_name
        raw = g.raw(n)
        if tn == "f32":
            return tn, raw.view(np.float32).reshape(ti.shape)
        if tn == "f16":
            return "f32", raw.view(np.float16).reshape(ti.shape).astype(np.float32)
        if tn == "bf16":
            return tn, raw.view(np.uint16).reshape(ti.shape)
        if tn not in KQUANT:
            raise ValueError(f"{n}: GGUF type {tn} not supported (Q8_0, Q5_1, Q2_K..Q6_K, IQ4_XS, IQ4_NL, F32, F16, BF16)")
        _, bs, bb = next(v for v in TYPES.values() if v[0] == tn)
        k = ti.shape[-1]
        if k % bs:
            raise ValueError(f"{n}: {tn} with {k} columns: not whole blocks")     # (rows padded in _Writer.add)
        return tn, raw.reshape(*ti.shape[:-1], k // bs * bb)

    def close(self):
        import gc
        gc.collect()
        for g in self.gs:
            try:
                g.close()
            except BufferError:          # a numpy view of the mmap is still alive: the GC unmaps it later
                pass


def _vgroup(a: np.ndarray, kh: int, r: int, d: int, axis: int = 0) -> np.ndarray:
    """Tiled V-head order [r, kh, d] -> HF grouped order [kh, r, d] along `axis` (d in units of that axis)."""
    a = np.moveaxis(a, axis, 0)
    sh = a.shape
    a = a.reshape(r, kh, d, *sh[1:]).swapaxes(0, 1).reshape(sh)
    return np.ascontiguousarray(np.moveaxis(a, 0, axis))


class _Writer:
    def __init__(self, out: Path):
        self.out, self.shard, self.bytes, self.idx, self.tensors = out, {}, 0, 1, {}

    def add(self, name: str, tn: str, a: np.ndarray, shape: list[int], dtype: str | None = None) -> None:
        """tn: GGUF type name of `a` (f32 / bf16 / a block type)."""
        if tn in KQUANT:
            blk = np.array(a, copy=True).reshape(-1, a.shape[-1])
            if shape[-1] % 256:     # K not a multiple of 256 (GLM-4.5-Air experts: 1408): zero blocks up to the
                # next 256-element step, which decode to 0 (kquant._rb, the kernels mask the columns >= K)
                full = blk.shape[1] * (-(-shape[-1] // 256) * 256) // shape[-1]
                blk = np.concatenate([blk, np.zeros((blk.shape[0], full - blk.shape[1]), np.uint8)], 1)
            parts = {"blk": torch.from_numpy(blk)}
            fmt = tn
        else:
            t = torch.from_numpy(np.array(a, copy=True))
            t = t.view(torch.bfloat16) if tn == "bf16" else t
            if dtype == "bf16":
                t = t.to(torch.bfloat16)
            parts = {"w": t.reshape(shape)}
            fmt = "raw"
        fname = f"weights-{self.idx:05d}.safetensors"
        nb = 0
        for p, v in parts.items():
            self.shard[f"{name}::{p}"] = v.contiguous()
            nb += v.numel() * v.element_size()
        self.tensors[name] = {"fmt": fmt, "shape": list(shape), "dtype": "bfloat16" if fmt != "raw" else str(parts["w"].dtype).replace("torch.", ""),
                              "file": fname, "parts": list(parts), "nbytes": nb}
        self.bytes += nb
        if self.bytes >= SHARD_BYTES:
            self.flush()

    def ref(self, name: str, tn: str, src: list, shape: list[int], dtype: str | None = None) -> None:
        """Manifest entry that points into the GGUF instead of a copy: src = [[gguf file, tensor, expert or
        None], ...] (rows concatenated in that order), loaded by gguf.load_src."""
        if tn in KQUANT:
            _, bs, bb = next(v for v in TYPES.values() if v[0] == tn)
            nb = shape[0] * (-(-shape[-1] // 256) * 256) // bs * bb
            fmt, dt = tn, "bfloat16"
        else:
            dt = dtype or ("float32" if tn == "f32" else "bfloat16")
            dt = {"bf16": "bfloat16"}.get(dt, dt)
            nb = int(np.prod(shape)) * (4 if dt == "float32" else 2)
            fmt = "raw"
        self.tensors[name] = {"fmt": fmt, "shape": list(shape), "dtype": dt, "src": src, "gguf_type": tn,
                              "nbytes": nb}

    def flush(self) -> None:
        if self.shard:
            save_file(self.shard, str(self.out / f"weights-{self.idx:05d}.safetensors"))
            self.shard, self.bytes, self.idx = {}, 0, self.idx + 1


def import_qwen4(first: Path, cfg: dict, out: Path, cb=None) -> dict:
    """Write the weights of a qwen4exp GGUF (all split files) to `out`; returns the manifest (tensors + ple)."""
    files = split_files(first)
    T = _Tensors(files)
    t = cfg.get("text_config", cfg)
    H, L = t["hidden_size"], t["num_hidden_layers"]
    kh, vh = t["linear_num_key_heads"], t["linear_num_value_heads"]
    dk, dv = t["linear_key_head_dim"], t["linear_value_head_dim"]
    r = vh // kh
    E = t["num_experts"]
    arch = T.meta.get("general.architecture")
    hc_low = t.get("hc_lowrank", T.meta.get(f"{arch}.hyper_connection.low_rank"))
    ltypes = t.get("layer_types") or ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(L)]
    if arch not in ("qwen4exp", "qwen35moe"):
        raise ValueError(f"not a Qwen4 / Qwen3.5-MoE GGUF ({arch})")
    # block_count also counts the MTP (NextN) layers, which are not imported
    if T.meta.get(f"{arch}.block_count") - (T.meta.get(f"{arch}.nextn_predict_layers") or 0) != L \
            or T.meta.get(f"{arch}.embedding_length") != H:
        raise ValueError("config.json does not match the GGUF file (layers / hidden size)")
    w = _Writer(out)

    def norm(gn: str, name: str) -> None:          # stored 1 + w
        _, a = T.array(gn)
        w.add(name, "f32", (a.astype(np.float32) - 1.0), [a.shape[-1]], "bf16")

    def plain(gn: str, name: str, shape=None) -> None:
        tn, a = T.array(gn)
        w.add(name, tn, a, shape or list(T.t[gn][1].shape), "bf16" if tn == "f32" else None)

    def rows(gn: str):
        tn, a = T.array(gn)
        return tn, a, list(T.t[gn][1].shape)

    def block_cols(a: np.ndarray, tn: str, k: int) -> tuple[int, int]:
        _, bs, bb = next(v for v in TYPES.values() if v[0] == tn)
        return bs, bb

    # ssm_out's input columns are V channels in tiled order. Whole quantization blocks are moved back to grouped
    # order when a block lies inside one V head; when a block spans heads (Q4_K: 256 > dv = 128) the weights are
    # kept as they are and the engine reorders the activations instead (config `lzllm_out_proj_vtiled`)
    # (LZLLM_GGUF_OUT_TILED=1 forces the second way, to test it on any file)
    out_tiled = r > 1 and os.environ.get("LZLLM_GGUF_OUT_TILED") == "1" or r > 1 and any(
        T.type(f"blk.{i}.ssm_out.weight") in KQUANT
        and dv % next(v for v in TYPES.values() if v[0] == T.type(f"blk.{i}.ssm_out.weight"))[1]
        for i in range(L) if ltypes[i] == "linear_attention")
    total = 3 + L
    step = 0

    def report(msg):
        nonlocal step
        step += 1
        if cb: cb(step, total, msg)

    plain("token_embd.weight", "model.embed_tokens.weight")
    if T.has("output.weight"):
        plain("output.weight", "lm_head.weight")
    if T.has("output_norm.weight"):
        norm("output_norm.weight", "model.norm.weight")
    if T.has("output_hc_norm.weight"):
        norm("output_hc_norm.weight", "model.hyper_connection_mixer.hc_norm.weight")
        plain("output_hc_down.weight", "model.hyper_connection_mixer.input_mix_weight_down.weight")
        plain("output_hc_up.weight", "model.hyper_connection_mixer.input_mix_weight_up.weight")
    report("embeddings, lm_head, mixer")
    for i in range(L):
        b, p = f"blk.{i}.", f"model.layers.{i}."
        for gn, hn in (("attn_norm", "input_layernorm"), ("post_attention_norm", "post_attention_layernorm")):
            if T.has(b + gn + ".weight"):                  # Qwen3.5 (Qwen4 has hyper-connections instead)
                norm(b + gn + ".weight", p + hn + ".weight")
        for blk, hf in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
            if not T.has(b + blk + "_norm.weight"):
                continue
            norm(b + blk + "_norm.weight", p + hf + ".hc_norm.weight")
            plain(b + blk + "_up.weight", p + hf + ".input_mix_weight_up.weight")
            tn, a, sh = rows(b + blk + "_down_inject.weight")
            w.add(p + hf + ".input_mix_weight_down.weight", tn, a[:hc_low], [hc_low, sh[1]], "bf16" if tn == "f32" else None)
            w.add(p + hf + ".block_inject_weight.weight", tn, a[hc_low:], [sh[0] - hc_low, sh[1]], "bf16" if tn == "f32" else None)
        if ltypes[i] == "linear_attention":
            q = p + "linear_attn."
            qk, nv = 2 * kh * dk, vh * dv
            bf = lambda tn: "bf16" if tn == "f32" else None      # noqa: E731
            if T.has(b + "attn_qkv_gate.weight"):              # Qwen4: [qkv | z]
                tn, a, sh = rows(b + "attn_qkv_gate.weight")
                (tq, aq), (tz, az) = (tn, a[:qk + nv]), (tn, a[qk + nv:])
            else:                                               # Qwen3.5-MoE: separate (types may differ)
                tq, aq, sh = rows(b + "attn_qkv.weight")
                tz, az, _ = rows(b + "attn_gate.weight")
            w.add(q + "in_proj_qkv.weight", tq, np.concatenate([aq[:qk], _vgroup(aq[qk:], kh, r, dv)]),
                  [qk + nv, sh[1]], bf(tq))
            w.add(q + "in_proj_z.weight", tz, _vgroup(az, kh, r, dv), [nv, sh[1]], bf(tz))
            if T.has(b + "ssm_beta_alpha.weight"):              # Qwen4: [b | a]
                tn, a, sh = rows(b + "ssm_beta_alpha.weight")
                (tb, ab), (ta, aa) = (tn, a[:vh]), (tn, a[vh:])
            else:
                tb, ab, sh = rows(b + "ssm_beta.weight")
                ta, aa, _ = rows(b + "ssm_alpha.weight")
            w.add(q + "in_proj_b.weight", tb, _vgroup(ab, kh, r, 1), [vh, sh[1]], bf(tb))
            w.add(q + "in_proj_a.weight", ta, _vgroup(aa, kh, r, 1), [vh, sh[1]], bf(ta))
            tn, a, sh = rows(b + "ssm_out.weight")          # [H, vh*dv]: input columns in tiled order
            if out_tiled:                                   # kept; the engine feeds it tiled inputs
                pass
            elif tn in KQUANT:
                _, bs, bb = next(v for v in TYPES.values() if v[0] == tn)
                a = _vgroup(a, kh, r, dv // bs * bb, axis=1)
            else:
                a = _vgroup(a, kh, r, dv, axis=1)
            w.add(q + "out_proj.weight", tn, a, sh, "bf16" if tn == "f32" else None)
            _, a = T.array(b + "ssm_a")
            w.add(q + "A_log", "f32", np.log(-_vgroup(a.astype(np.float32), kh, r, 1)), [vh])
            _, a = T.array(b + "ssm_dt.bias")
            w.add(q + "dt_bias", "f32", _vgroup(a.astype(np.float32), kh, r, 1), [vh], "bf16")
            _, a = T.array(b + "ssm_conv1d.weight")         # [C, K]
            a = a.astype(np.float32)
            a = np.concatenate([a[:qk], _vgroup(a[qk:], kh, r, dv)])
            w.add(q + "conv1d.weight", "f32", a, [a.shape[0], 1, a.shape[1]], "bf16")
            plain(b + "ssm_norm.weight", q + "norm.weight", [dv])
        else:
            q = p + "self_attn."
            for gn, hn in (("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj"), ("attn_output", "o_proj")):
                plain(b + gn + ".weight", q + hn + ".weight")
            norm(b + "attn_q_norm.weight", q + "q_norm.weight")
            norm(b + "attn_k_norm.weight", q + "k_norm.weight")
            if T.has(b + "indexer.q_proj.weight"):          # Qwen4 only
                tq, aq, sq = rows(b + "indexer.q_proj.weight")
                tk, ak, sk = rows(b + "indexer.k_proj.weight")
                if tq != tk:
                    raise ValueError(f"layer {i}: indexer q / k in different types ({tq}, {tk})")
                w.add(q + "indexer.index_qk_proj.weight", tq, np.concatenate([aq, ak]), [sq[0] + sk[0], sq[1]],
                      "bf16" if tq == "f32" else None)
                norm(b + "indexer.q_norm.weight", q + "indexer.q_layernorm.weight")
                norm(b + "indexer.k_norm.weight", q + "indexer.k_layernorm.weight")
        # MoE
        m = p + "mlp."
        plain(b + "ffn_gate_inp.weight", m + "gate.weight")
        _, a = T.array(b + "ffn_gate_inp_shexp.weight")
        w.add(m + "shared_expert_gate.weight", "f32", a.reshape(1, -1), [1, a.shape[-1]], "bf16")
        for gn, hn in (("ffn_gate_shexp", "gate_proj"), ("ffn_up_shexp", "up_proj"), ("ffn_down_shexp", "down_proj")):
            plain(b + gn + ".weight", m + "shared_expert." + hn + ".weight")
        td, ad, sd = rows(b + "ffn_down_exps.weight")        # [E, H, I]
        if T.has(b + "ffn_gate_up_exps.weight"):              # already merged [E, 2I, H]
            tg, agu, sgu = rows(b + "ffn_gate_up_exps.weight")
            gu = lambda e: agu[e]                               # noqa: E731
            gshape = [sgu[1], sgu[2]]
        else:
            tg, ag, sg = rows(b + "ffn_gate_exps.weight")    # [E, I, H]
            tu, au, _ = rows(b + "ffn_up_exps.weight")
            if tg != tu:
                raise ValueError(f"layer {i}: expert gate / up in different types ({tg}, {tu})")
            gu = lambda e: np.concatenate([ag[e], au[e]])     # noqa: E731
            gshape = [2 * sg[1], sg[2]]
        for e in range(E):
            w.add(f"{m}experts.{e}.gate_up_proj.weight", tg, gu(e), gshape, "bf16" if tg == "f32" else None)
            w.add(f"{m}experts.{e}.down_proj.weight", td, ad[e], [sd[1], sd[2]], "bf16" if td == "f32" else None)
        # PLE
        if T.has(b + "ple_key.weight"):
            e_ = p + "ple."
            plain(b + "ple_key.weight", e_ + "key_proj.weight")
            plain(b + "ple_value.weight", e_ + "value_proj.weight")
            for k in ("norm_key", "norm_query", "norm_conv"):
                norm(b + f"ple_{k}.weight", e_ + k + ".weight")
            _, a = T.array(b + "ple_conv1d.weight")
            a = a.view(np.uint16) if a.dtype == np.uint16 else a
            tn = T.type(b + "ple_conv1d.weight")
            w.add(e_ + "conv1d.weight", tn, a.reshape(a.shape[0], 1, a.shape[1]), [a.shape[0], 1, a.shape[1]],
                  "bf16" if tn == "f32" else None)
        report(f"layer {i}")
    w.flush()
    if not T.has("per_layer_token_embd.weight"):       # Qwen3.5: no n-gram table
        T.close()
        report("done")
        return {"tensors": w.tensors, "gguf_files": [str(f) for f in files], "out_proj_vtiled": out_tiled}
    # the n-gram table stays in the .gguf file
    g, ti = T.t["per_layer_token_embd.weight"]
    if ti.type_name not in ("iq4_nl", "q8_0", "f32", "f16", "bf16"):
        raise ValueError(f"n-gram table in {ti.type_name}: supported IQ4_NL, Q8_0, F32, F16, BF16")
    pre = "qwen4exp.ple."
    ple = {"file": str(g.path), "offset": ti.offset, "rows": ti.shape[0], "dim": ti.shape[1], "type": ti.type_name,
           "layers": T.meta.get(pre + "layers"), "eos": T.meta.get(pre + "eos_token_id"),
           "multipliers": T.meta.get(pre + "layer_multipliers"), "offsets": T.meta.get(pre + "head_offsets"),
           "sizes": T.meta.get(pre + "head_vocab_sizes")}
    T.close()
    report("done")
    return {"tensors": w.tensors, "ple_gguf": ple, "gguf_files": [str(f) for f in files], "out_proj_vtiled": out_tiled}


# ---------------------------------------------------------------------- Qwen3-MoE (spec/SPEC_34_gguf_qwen3.md)
_MOE_LAYER = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
              "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
              "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm", "ffn_gate_inp": "mlp.gate"}
# GLM-4-MoE (glm4moe): post-attention norm named as in Gemma, dense MLP in the first layers, shared expert,
# router correction bias (F32 in the file and in HF: kept fp32)
_GLM_LAYER = {**{k: v for k, v in _MOE_LAYER.items() if k != "ffn_norm"},
              "post_attention_norm": "post_attention_layernorm", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
              "ffn_down": "mlp.down_proj", "ffn_gate_shexp": "mlp.shared_experts.gate_proj",
              "ffn_up_shexp": "mlp.shared_experts.up_proj", "ffn_down_shexp": "mlp.shared_experts.down_proj",
              "exp_probs_b": "mlp.gate.e_score_correction"}
_MOE_TOP = {"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight",
            "output.weight": "lm_head.weight"}


def import_moe(first: Path, cfg: dict, out: Path, cb=None, arch: str = "qwen3moe") -> dict:
    """Write the weights of a qwen3moe / glm4moe GGUF to `out` with HF names; experts split per expert, gate | up
    rows concatenated into gate_up_proj. Blocks are kept as they are (no re-quantization). glm4moe: the MTP layers
    after num_hidden_layers are not written (skipped)."""
    files = split_files(first)
    T = _Tensors(files)
    L, E = cfg["num_hidden_layers"], cfg.get("num_experts") or cfg.get("num_local_experts") or cfg.get("n_routed_experts")
    names = _GLM_LAYER if arch == "glm4moe" else _MOE_LAYER
    w = _Writer(out)
    done = set()

    def src(gn: str, e=None) -> list:
        return [str(T.t[gn][0].path), gn, e]

    def put(gn: str, hn: str) -> None:
        hn = hn.replace("e_score_correction.bias", "e_score_correction_bias")      # exp_probs_b.bias
        f32 = hn.endswith("e_score_correction_bias")
        if ZEROCOPY:
            tn = T.type(gn)
            w.ref(hn, tn, [src(gn)], list(T.t[gn][1].shape), "float32" if f32 else None)
            done.add(gn)
            return
        tn, a = T.array(gn)
        w.add(hn, tn, a, list(T.t[gn][1].shape), "bf16" if tn in ("f32", "f16") and not f32 else None)
        done.add(gn)

    for gn, hn in _MOE_TOP.items():
        if T.has(gn):
            put(gn, hn)
    for i in range(L):
        b, p = f"blk.{i}.", f"model.layers.{i}."
        for g, h in names.items():
            for suf in ("weight", "bias"):
                if T.has(f"{b}{g}.{suf}"):
                    put(f"{b}{g}.{suf}", f"{p}{h}.{suf}")
        if not T.has(b + "ffn_gate_exps.weight"):        # GLM-4-MoE: dense layer
            if cb: cb(i + 1, L, f"layer {i}")
            continue
        if ZEROCOPY:
            gs, ds = T.t[b + "ffn_gate_exps.weight"][1].shape, T.t[b + "ffn_down_exps.weight"][1].shape
            tg, tu, td = (T.type(b + f"ffn_{x}_exps.weight") for x in ("gate", "up", "down"))
            if tg != tu:
                raise ValueError(f"layer {i}: expert gate / up in different types ({tg}, {tu})")
            for e in range(E):
                w.ref(f"{p}mlp.experts.{e}.gate_up_proj.weight", tg,
                      [src(b + "ffn_gate_exps.weight", e), src(b + "ffn_up_exps.weight", e)], [2 * gs[1], gs[2]])
                w.ref(f"{p}mlp.experts.{e}.down_proj.weight", td, [src(b + "ffn_down_exps.weight", e)], [ds[1], ds[2]])
            done |= {b + "ffn_gate_exps.weight", b + "ffn_up_exps.weight", b + "ffn_down_exps.weight"}
            if cb: cb(i + 1, L, f"layer {i}")
            continue
        tg, ag = T.array(b + "ffn_gate_exps.weight")
        tu, au = T.array(b + "ffn_up_exps.weight")
        td, ad = T.array(b + "ffn_down_exps.weight")
        sg, sd = T.t[b + "ffn_gate_exps.weight"][1].shape, T.t[b + "ffn_down_exps.weight"][1].shape
        if tg != tu:
            raise ValueError(f"layer {i}: expert gate / up in different types ({tg}, {tu})")
        for e in range(E):
            w.add(f"{p}mlp.experts.{e}.gate_up_proj.weight", tg, np.concatenate([ag[e], au[e]]), [2 * sg[1], sg[2]],
                  "bf16" if tg in ("f32", "f16") else None)
            w.add(f"{p}mlp.experts.{e}.down_proj.weight", td, ad[e], [sd[1], sd[2]], "bf16" if td in ("f32", "f16") else None)
        done |= {b + "ffn_gate_exps.weight", b + "ffn_up_exps.weight", b + "ffn_down_exps.weight"}
        if cb: cb(i + 1, L, f"layer {i}")
    w.flush()
    skipped = sorted(set(T.t) - done)
    T.close()
    return {"tensors": w.tensors, "gguf_files": [str(f) for f in files], "skipped": skipped}

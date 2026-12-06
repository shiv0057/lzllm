"""Qwen4-MoE text model (Qwen4MoeForConditionalGeneration / Qwen4MoeForCausalLM, e.g. Qwen/Qwen4-35B-A3B).

spec/SPEC_30_qwen4_moe.md. Mirrors transformers' models/qwen4_moe/modeling_qwen4_moe.py op for op (shapes and
rounding points included, so the HF parity path is bit-exact). Built on qwen35.py (same Gated DeltaNet, gated
attention and MoE, same checkpoint layout and placement); what is new:

  * hyper-connections: the residual stream is hc_count copies [T, hc*H]; before each block a GatedResidual
    mixes them into one input, after it the output is injected back into every copy with its own weight.
    The last layer's streams go through `hyper_connection_mixer` straight into lm_head (no final norm).
  * PLE (layers in ple_layer_ids): hashed 2- and 3-gram embeddings (16 tables of ~10M rows each) gate a value
    per stream, plus a dilated depthwise conv. The tables (~41 GB) stay on disk: mmap, only the looked-up rows
    are read.
  * QSA indexer on the full-attention layers: 4-token groups of indexer keys, a top-512-group selection per
    query plus the unfinished group. Up to 2048 tokens every group is selected, i.e. plain causal attention.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from . import gpu
from .qwen35 import Config35, Engine35, Layer35, delta_rule_chunk, zc_rms_norm  # noqa: F401
from .engine import FUSED_OPS
from .kernels import hc as hck
from .kernels import kquant
from .qlinear import QLinear
from .store import CompressedModel


@dataclass
class Config4(Config35):
    hc: int = 4
    hc_lowrank: int = 256
    ple_layers: list = field(default_factory=list)       # 0-based layer indices with a PLE block
    ngram: int = 3
    heads_per_ngram: int = 8
    ple_dim: int = 2048
    ple_conv_k: int = 4
    eos: int = 0
    idx_heads: int = 4
    idx_dim: int = 128
    idx_budget: int = 2048
    idx_group: int = 4

    @staticmethod
    def from_hf(c: dict) -> "Config4":
        b = Config35.from_hf(c)
        b.layer_types = ["full_attention" if x == "indexed_attention" else x for x in b.layer_types]
        t = c.get("text_config", c)
        eos = t.get("eos_token_id", c.get("eos_token_id"))
        eos = eos[0] if isinstance(eos, list) else eos
        if t.get("indexer_kv_heads", 1) != 1:
            raise ValueError("Qwen4 indexer with more than one key head is not supported")
        return Config4(**b.__dict__ | dict(
            gate_act=t.get("output_gate_type") or t.get("hidden_act", "silu"),
            hc=t.get("hc_count", 4), hc_lowrank=t.get("hc_lowrank", 320),
            ple_layers=[j - 1 for j in t.get("ple_layer_ids") or []],
            ngram=t.get("ngram_size", 3), heads_per_ngram=t.get("heads_per_ngram", 8),
            ple_dim=t.get("ple_embed_dim", b.hidden), ple_conv_k=t.get("ple_conv_kernel_size", 4), eos=eos,
            idx_heads=t.get("indexer_n_heads", 4), idx_dim=t.get("indexer_head_dim", 256),
            idx_budget=t.get("indexer_budget", 2048), idx_group=t.get("indexer_compress_ratio", 4)))

    @property
    def ple_state(self) -> int:
        return (self.ple_conv_k - 1) * self.ngram          # dilated conv history, in steps

    def layer_state_bytes(self, i: int, ctx: int) -> int:
        n = super().layer_state_bytes(i, ctx)
        if self.layer_types[i] == "full_attention":
            n += (ctx + ctx // self.idx_group + 1) * self.idx_dim * 2      # indexer keys + group keys
        if i in self.ple_layers:
            n += self.hc * self.hidden * self.ple_state * 2
        return n


# ---------------------------------------------------------------------------------------------- math
def group_norm(x: torch.Tensor, w: torch.Tensor, eps: float, group: int) -> torch.Tensor:
    """Qwen4MoeTextRMSNorm with group_size: fp32 RMS norm of every `group` channels, times (1 + w), cast back."""
    xf = x.float()
    g = xf.reshape(*xf.shape[:-1], -1, group)
    g = g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + eps)
    return (g.flatten(-2) * (1.0 + w.float())).type_as(x)


def gated_residual(x: torch.Tensor, w: dict, p: str, c: Config4, combine: bool = True):
    """Qwen4MoeTextGatedResidual: returns (block input [T, H], streams x, injection weights [T, hc]) or, without
    combine (the final mixer), the block input only."""
    if FUSED_OPS and x.is_cuda:
        return _gated_residual_fused(x, w, p, c, combine)
    xn = group_norm(x, w[p + "norm"], c.eps, c.hidden)
    m = F.silu(w[p + "down"](xn) / c.hc)
    m = torch.sigmoid(w[p + "up"](m)).unflatten(-1, (c.hc, c.hidden))
    mixed = (m * xn.unflatten(-1, (c.hc, c.hidden))).mean(dim=-2)
    if not combine:
        return mixed
    return mixed, x, 2 * torch.sigmoid(w[p + "inject"](xn) / c.hc)


def _gated_residual_fused(x, w, p, c, combine):
    """gated_residual with the Triton kernels of kernels/hc.py; down and inject in one GEMV when merged."""
    xn = hck.hc_norm(x, w[p + "norm"], c.eps, c.hidden)
    if not combine:
        y, low = w[p + "down"](xn), None
    elif p + "down_inject" in w:
        y, low = w[p + "down_inject"](xn), w[p + "down"].n
    else:
        y, low = torch.cat([w[p + "down"](xn), w[p + "inject"](xn)], -1), w[p + "down"].n
    m, wi = hck.hc_gates(y, y.shape[-1] if low is None else low, c.hc)
    mixed = hck.hc_mix(w[p + "up"](m), xn, c.hidden, c.hc)
    return mixed if not combine else (mixed, x, wi)


def merge_rows(a: QLinear, b: QLinear) -> QLinear | None:
    """[a; b] as one QLinear (raw or the same GGUF k-quant type: rows concatenate exactly), else None."""
    if a.fmt != b.fmt or a.k != b.k:
        return None
    if a.fmt == "raw":
        return QLinear("raw", (a.n + b.n, a.k), {"w": torch.cat([a.parts["w"], b.parts["w"]])})
    if a.fmt in kquant.FMT_ID and not a.parts.get("_perm") and not b.parts.get("_perm"):
        return QLinear(a.fmt, (a.n + b.n, a.k), {"blk": torch.cat([a.parts["blk"], b.parts["blk"]])})
    return None


def inject(streams: torch.Tensor, h: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    if FUSED_OPS and h.is_cuda:
        return hck.hc_inject(streams, h, weights)
    return streams + (h.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


def rope_at(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """HF apply_rotary_pos_emb on the first cos.shape[-1] dims; x [..., n, d], cos/sin broadcastable [..., rd]."""
    rd = cos.shape[-1]
    xr, xp = x[..., :rd], x[..., rd:]
    h = rd // 2
    rot = torch.cat([-xr[..., h:], xr[..., :h]], -1)
    return torch.cat([xr * cos + rot * sin, xp], -1)


def shift_right_ignore_eos(tok: torch.Tensor, shift: int, eos: int) -> torch.Tensor:
    """Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos (batch 1, no packing): tok [1, L] int64."""
    if shift == 0:
        return tok
    L = tok.shape[1]
    pos = torch.arange(L, dtype=torch.long)
    eos_pos = torch.where(tok == eos, pos, -1)
    prev_incl = torch.cummax(eos_pos, dim=1).values
    prev = torch.cat([eos_pos.new_full((1, 1), -1), prev_incl[:, :-1]], dim=1)
    in_seg = pos.unsqueeze(0) - (prev + 1)
    src = pos - shift
    shifted = tok.gather(1, src.clamp_min(0).unsqueeze(0))
    valid = (in_seg >= shift) & (src.unsqueeze(0) >= 0)
    return torch.where(valid, shifted, tok.new_full((), eos))


class NgramTable:
    """The n-gram embedding of one PLE layer: `split` row shards on disk (mmap), looked up row by row."""

    def __init__(self, cm: CompressedModel, pre: str, c: Config4):
        T = cm.manifest["tensors"]
        e = pre + "ple.ple_embedding."
        self.c = c
        self.ctx = torch.full((1, c.ngram - 1), c.eos, dtype=torch.long)     # previous ngram-1 tokens
        g = cm.manifest.get("ple_gguf")
        if g:            # GGUF import (gguf_qwen4.py): IQ4_NL rows in the .gguf file, constants from its metadata
            self.mult = torch.tensor(g["multipliers"], dtype=torch.long)
            self.sizes = torch.tensor(g["sizes"], dtype=torch.long)
            self.offsets = torch.tensor(g["offsets"], dtype=torch.long)
            self.dim = g["dim"]
            self.rows = g["rows"]
            self.gtype = g["type"]
            self.iq4 = np.memmap(g["file"], dtype=np.uint8, mode="r", offset=g["offset"],
                                 shape=(g["rows"], g["dim"] * GGUF_ROW[self.gtype][1] // GGUF_ROW[self.gtype][0]))
            self.shards = None
            return
        self.iq4 = None
        self.mult = _small(cm, e + "layer_multipliers")
        self.sizes = _small(cm, e + "ngram_heads_vocab_sizes")
        self.offsets = _small(cm, e + "ngram_heads_offsets")
        names = sorted((k for k in T if k.startswith(e + "ngram_embedding.shard_")),
                       key=lambda k: int(k.rsplit("shard_", 1)[1].split(".")[0]))
        self.shards = [_mmap(cm, k) for k in names]
        self.rows = self.shards[0].shape[0]
        if any(s.shape[0] != self.rows for s in self.shards):
            raise ValueError("n-gram embedding shards of different sizes")
        self.dim = self.shards[0].shape[1]

    def reset(self) -> None:
        self.ctx = torch.full((1, self.c.ngram - 1), self.c.eos, dtype=torch.long)

    def ids(self, ids: torch.Tensor) -> torch.Tensor:
        """Hashed row ids [T, ngram_heads] for new tokens ids [1, T] (updates the token context)."""
        c = self.c
        hist = torch.cat([self.ctx, ids], dim=-1)
        self.ctx = hist[:, -(c.ngram - 1):].clone()
        sh = [shift_right_ignore_eos(hist, s, c.eos) for s in range(c.ngram)]
        blocks = []
        for n in range(2, c.ngram + 1):
            a = (n - 2) * c.heads_per_ngram
            b = a + c.heads_per_ngram
            mixed = sh[0] * self.mult[0]
            for p in range(1, n):
                mixed = torch.bitwise_xor(mixed, sh[p] * self.mult[p])
            blocks.append(torch.remainder(mixed.unsqueeze(-1), self.sizes[a:b].view(1, 1, -1))
                          + self.offsets[a:b].view(1, 1, -1))
        return torch.cat(blocks, dim=-1)[0, -ids.shape[1]:]

    def lookup(self, rows: torch.Tensor) -> torch.Tensor:
        """Embedding rows [T, heads] -> [T, heads * dim] bf16 (host)."""
        flat = rows.reshape(-1).numpy()
        if self.iq4 is not None:
            return torch.from_numpy(gguf_rows(self.gtype, self.iq4[flat], self.dim)).to(torch.bfloat16).view(*rows.shape[:-1], -1)
        out = np.empty((flat.size, self.dim), dtype=np.int16)
        shard = flat // self.rows
        for s in np.unique(shard):
            m = shard == s
            out[m] = self.shards[int(s)][flat[m] - int(s) * self.rows]
        return torch.from_numpy(out).view(torch.bfloat16).view(*rows.shape[:-1], -1)


IQ4_NL_VALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)


def iq4_nl_rows(b: np.ndarray, dim: int) -> np.ndarray:
    """ggml IQ4_NL rows -> float32 [n, dim]: blocks of 32 = fp16 scale d + 16 bytes; element j < 16 is the low
    nibble of byte j, element 16 + j the high nibble; value d * kvalues[nibble]."""
    n = b.shape[0]
    blk = b.reshape(n, dim // 32, 18)
    d = blk[..., :2].copy().view(np.float16).astype(np.float32)          # [n, nb, 1]
    q = blk[..., 2:]
    idx = np.concatenate([q & 0x0F, q >> 4], axis=-1)                    # [n, nb, 32]
    return (d * IQ4_NL_VALUES[idx]).reshape(n, dim)


GGUF_ROW = {"iq4_nl": (32, 18), "q8_0": (32, 34), "f32": (1, 4), "f16": (1, 2), "bf16": (1, 2)}   # elems, bytes


def gguf_rows(t: str, b: np.ndarray, dim: int) -> np.ndarray:
    """Rows of a GGUF n-gram table (u8 [n, row bytes]) -> float32 [n, dim]."""
    if t == "iq4_nl":
        return iq4_nl_rows(b, dim)
    if t == "q8_0":
        blk = b.reshape(b.shape[0], dim // 32, 34)
        d = blk[..., :2].copy().view(np.float16).astype(np.float32)
        return (d * blk[..., 2:].view(np.int8).astype(np.float32)).reshape(-1, dim)
    if t == "bf16":
        return (b.copy().view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(-1, dim)
    return b.copy().view({"f32": np.float32, "f16": np.float16}[t]).astype(np.float32).reshape(-1, dim)


def _small(cm: CompressedModel, name: str) -> torch.Tensor:
    from safetensors import safe_open
    meta = cm.manifest["tensors"][name]
    with safe_open(str(cm.path / meta["file"]), framework="pt") as f:
        return f.get_tensor(f"{name}::w").clone()


def _mmap(cm: CompressedModel, name: str) -> np.memmap:
    """A raw BF16 tensor of the compressed model as a read-only memmap (int16 view): nothing is read up front."""
    meta = cm.manifest["tensors"][name]
    ref = meta.get("ref")          # LZLLM_NGRAM_REF=1 at compression: the tensor in the source checkpoint
    path = ref["file"] if ref else cm.path / meta["file"]
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        h = json.loads(fh.read(n))[ref["key"] if ref else f"{name}::w"]
    if h["dtype"] != "BF16":
        raise ValueError(f"{name}: n-gram embedding stored as {h['dtype']}, expected BF16")
    a, b = h["data_offsets"]
    rows, dim = h["shape"]
    return np.memmap(path, dtype=np.int16, mode="r", offset=8 + n + a, shape=(rows, dim))


# ---------------------------------------------------------------------------------------------- layer
class Layer4(Layer35):
    """State: linear attention [conv, recurrent] (+ PLE); full attention {"kv": (k, v), "ik": indexer keys
    [ctx, d], "ck": group keys [ctx/group, d]} (+ PLE). The PLE state sits in self.ple (conv history)."""

    table: NgramTable | None = None
    ple_conv: torch.Tensor | None = None

    # ---- PLE
    def ple(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        c, w = self.cfg, self.w
        T = x.shape[0]
        H, hc = c.hidden, c.hc
        key = group_norm(w["ple_key"](emb), w["ple_norm_key"], c.eps, H).unflatten(-1, (hc, H))
        value = w["ple_value"](emb)
        query = group_norm(x, w["ple_norm_query"], c.eps, H).unflatten(-1, (hc, H))
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(H)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = torch.sigmoid(gate) * value.unsqueeze(-2)
        gvn = group_norm(gv.flatten(-2), w["ple_norm_conv"], c.eps, H)
        gv = gv.flatten(-2)
        # HF _short_conv with the cache's conv state (kernel_size = (K-1)*dilation history steps)
        xs = gvn.transpose(0, 1)[None]                                   # [1, C, T]
        n = c.ple_state
        if self.ple_conv is None:
            full = xs if T >= n else F.pad(xs, (n - T, 0), value=0)
        else:
            full = torch.cat([self.ple_conv, xs], dim=-1)
        self.ple_conv = full[..., -n:].clone()
        wc = w["ple_conv"]                                               # [C, 1, K]
        y = F.conv1d(full.to(wc.dtype), wc, None, padding=(wc.shape[-1] - 1) * c.ngram, groups=wc.shape[0],
                     dilation=c.ngram)[:, :, :full.shape[-1]]
        y = F.silu(y).to(xs.dtype)[:, :, -T:]
        return gv + y[0].transpose(0, 1)

    # ---- indexed (QSA) attention
    def _groups(self, st: dict, g0: int, g1: int, rope) -> None:
        """Group keys g0..g1-1 (complete groups) from the indexer keys: mean -> norm -> RoPE at the group start."""
        if g1 <= g0:
            return
        c, w = self.cfg, self.w
        G = c.idx_group
        keys = st["ik"][g0 * G: g1 * G].reshape(g1 - g0, G, c.idx_dim)
        k = (keys + 0).float().mean(dim=1).to(keys.dtype)       # (+0: HF scatters into a zero window: -0 -> +0)
        k = zc_rms_norm(k, w["idx_k_norm"], c.eps)
        pos = torch.arange(g0, g1, device=k.device) * G
        st["ck"][g0:g1] = rope_at(k.unsqueeze(1), rope.cos[pos].unsqueeze(1), rope.sin[pos].unsqueeze(1)).squeeze(1)

    def _select(self, h: torch.Tensor, pos0: int, st: dict, rope) -> torch.Tensor:
        """Boolean mask [T, L] of the keys each query attends to (HF Qwen4MoeTextQSAIndexer + select_compression_indices)."""
        c, w = self.cfg, self.w
        T = h.shape[0]
        L = pos0 + T
        G = c.idx_group
        qk = w["idx_qk"](h)
        q, k = qk[:, :c.idx_heads * c.idx_dim], qk[:, c.idx_heads * c.idx_dim:]
        st["ik"][pos0:L] = k
        self._groups(st, pos0 // G, L // G, rope)
        qpos = torch.arange(pos0, L, device=h.device)
        j = torch.arange(L, device=h.device)
        causal = j[None, :] <= qpos[:, None]
        budget = c.idx_budget // G
        if L // G <= budget:            # every complete group of every query is selected: the causal mask
            return causal
        q = zc_rms_norm(q.view(T, c.idx_heads, c.idx_dim), w["idx_q_norm"], c.eps)
        q = rope_at(q, rope.cos[pos0:L].unsqueeze(1), rope.sin[pos0:L].unsqueeze(1))
        ng = L // G
        ck = st["ck"][:ng]
        complete = (qpos + 1) // G                                       # complete groups visible to each query
        mask = torch.zeros(T, L, dtype=torch.bool, device=h.device)
        step = 256
        for a in range(0, T, step):
            b = min(T, a + step)
            sc = torch.matmul(q[a:b][None].float(), ck[None].transpose(-1, -2).float().unsqueeze(1))[0]   # [t, heads, ng]
            sc = sc.relu().sum(dim=-2) / math.sqrt(c.idx_dim)
            sc = sc.masked_fill(torch.arange(ng, device=h.device)[None, :] >= complete[a:b, None], float("-inf"))
            k_ = min(budget, ng)
            top_v, top_g = sc.topk(k_, dim=-1)
            top_g = top_g.masked_fill(top_v == float("-inf"), -1)
            gsel = torch.zeros(b - a, ng + 1, dtype=torch.bool, device=h.device)
            gsel.scatter_(1, torch.where(top_g < 0, ng, top_g), True)
            m = gsel[:, :ng].repeat_interleave(G, dim=1)                 # [t, ng*G]
            mask[a:b, :ng * G] = m
        tail = (j[None, :] >= (complete * G)[:, None]) & causal          # the unfinished group, outside the budget
        return mask | tail

    def attention(self, h, pos0, st, rope):
        c, w = self.cfg, self.w
        T = h.shape[0]
        qg = w["q"](h).view(T, c.heads, 2 * c.head_dim)
        q, gate = qg[..., :c.head_dim], qg[..., c.head_dim:]
        gate = gate.reshape(T, -1)
        q = zc_rms_norm(q, w["q_norm"], c.eps).transpose(0, 1)
        k = zc_rms_norm(w["k"](h).view(T, c.kv_heads, c.head_dim), w["k_norm"], c.eps).transpose(0, 1)
        v = w["v"](h).view(T, c.kv_heads, c.head_dim).transpose(0, 1)
        q, k = rope.apply(q, pos0), rope.apply(k, pos0)
        kc, vc = st["kv"]
        kc[:, pos0: pos0 + T] = k
        vc[:, pos0: pos0 + T] = v
        L = pos0 + T
        mask = self._select(h, pos0, st, rope)[None, None]               # [1, 1, T, L]
        rep = c.heads // c.kv_heads
        kk, vv = kc[None, :, :L], vc[None, :, :L]
        if T == 1:      # HF sdpa with a mask: pack the query heads per KV head (pack_gqa)
            o = F.scaled_dot_product_attention(q[None].reshape(1, c.kv_heads, rep, c.head_dim), kk, vv,
                                               attn_mask=mask, scale=c.head_dim ** -0.5)
            o = o.reshape(1, c.heads, 1, c.head_dim)
        else:           # ... else repeat_kv
            kk = kk[:, :, None].expand(1, c.kv_heads, rep, L, c.head_dim).reshape(1, c.heads, L, c.head_dim)
            vv = vv[:, :, None].expand(1, c.kv_heads, rep, L, c.head_dim).reshape(1, c.heads, L, c.head_dim)
            o = F.scaled_dot_product_attention(q[None], kk, vv, attn_mask=mask, scale=c.head_dim ** -0.5)
        o = o[0].transpose(0, 1).reshape(T, c.heads * c.head_dim)
        return w["o"](o * torch.sigmoid(gate))

    def forward(self, x, pos0, state, rope, emb=None):
        w = self.w
        if emb is not None:
            x = x + self.ple(x, emb)
        h, streams, wi = gated_residual(x, w, "ahc_", self.cfg)
        h = self.attention(h, pos0, state, rope) if self.kind == "full_attention" else self.deltanet(h, state)
        x = inject(streams, h, wi)
        h, streams, wi = gated_residual(x, w, "mhc_", self.cfg)
        return inject(streams, self.moe(h), wi)


HC = {"down": "input_mix_weight_down.weight", "up": "input_mix_weight_up.weight",
      "inject": "block_inject_weight.weight"}


# ---------------------------------------------------------------------------------------------- engine
class Engine4(Engine35):
    CFG = Config4
    LAYER = Layer4

    def _extra(self, i: int, pre: str, run: str, linear, raw) -> dict:
        T = self.cm.manifest["tensors"]
        w = {}
        for p, blk in (("ahc_", "attn_hyper_connection."), ("mhc_", "mlp_hyper_connection.")):
            w[p + "norm"] = raw(pre + blk + "hc_norm.weight", run)
            for k, s in HC.items():
                w[p + k] = linear(pre + blk + s, run)
            if FUSED_OPS:
                mg = merge_rows(w[p + "down"], w[p + "inject"])
                if mg is not None:
                    w[p + "down_inject"] = mg
        a = pre + "self_attn.indexer."
        if a + "index_qk_proj.weight" in T:
            w["idx_qk"] = linear(a + "index_qk_proj.weight", run)
            w["idx_q_norm"] = raw(a + "q_layernorm.weight", run)
            w["idx_k_norm"] = raw(a + "k_layernorm.weight", run)
        if i in self.cfg.ple_layers:
            e = pre + "ple."
            w["ple_key"] = linear(e + "key_proj.weight", run)
            w["ple_value"] = linear(e + "value_proj.weight", run)
            for k in ("norm_key", "norm_query", "norm_conv"):
                w["ple_" + k] = raw(e + k + ".weight", run)
            w["ple_conv"] = raw(e + "conv1d.weight", run)
        return w

    def _new_state(self, i: int, run: str):
        c, ctx = self.cfg, self.plan.ctx
        if c.layer_types[i] != "full_attention":
            return [None, None]
        shape = (c.kv_heads, ctx, c.head_dim)
        z = lambda *s: torch.zeros(s, dtype=torch.bfloat16, device=run)
        return {"kv": (z(*shape), z(*shape)), "ik": z(ctx, c.idx_dim), "ck": z(ctx // c.idx_group + 1, c.idx_dim)}

    def _load_tail(self, linear, raw) -> None:
        c = self.cfg
        self.mixer = {"mix_norm": raw("model.hyper_connection_mixer.hc_norm.weight", self.plan.head),
                      "mix_down": linear("model.hyper_connection_mixer.input_mix_weight_down.weight", self.plan.head),
                      "mix_up": linear("model.hyper_connection_mixer.input_mix_weight_up.weight", self.plan.head)}
        for i in c.ple_layers:
            self.layers[i].table = NgramTable(self.cm, f"model.layers.{i}.", c)

    def _reset_state(self) -> None:
        super()._reset_state()
        for layer in getattr(self, "layers", []):
            layer.ple_conv = None
            if layer.table is not None:
                layer.table.reset()

    def _run_layers(self, ids: list[int], pos0: int, upto: int | None = None, keep: list | None = None):
        c = self.cfg
        idx = torch.tensor(ids, dtype=torch.long, device=self.embed.device)
        x = self.embed(idx).repeat(1, c.hc)
        if keep is not None:
            keep.append(x)
        tok = torch.tensor([ids], dtype=torch.long)
        for i, layer in enumerate(self.layers[:upto]):
            d = self.layer_dev[i]
            if x.device != d:
                x = gpu.move(x, d)
            emb = None
            if layer.table is not None:
                emb = layer.table.lookup(layer.table.ids(tok)).to(d, non_blocking=False)
            x = layer.forward(x, pos0, self.state[i], self.ropes[d], emb)
            if keep is not None:
                keep.append(x)
        return x

    @torch.inference_mode()
    def forward(self, ids: list[int], pos0: int) -> torch.Tensor:
        if pos0 == 0:
            self._reset_state()
        elif pos0 != self.state_len:
            raise RuntimeError(f"linear-attention state holds {self.state_len} tokens, asked to continue at {pos0}")
        x = self._run_layers(ids, pos0)
        self.state_len = pos0 + len(ids)
        m = self.mixer
        x = gpu.move(x, self.head_dev)
        h = gated_residual(x, {"mix_norm": m["mix_norm"], "mix_down": m["mix_down"], "mix_up": m["mix_up"]},
                           "mix_", self.cfg, combine=False)
        return self.lm_head(h[-1:]).float()[0]

    def hidden_after(self, ids: list[int], upto: int) -> list[torch.Tensor]:
        """Debug/parity: the hc streams [T, hc*H] after the (repeated) embedding and after each of the first `upto` layers."""
        self._reset_state()
        out: list = []
        with torch.inference_mode():
            self._run_layers(ids, 0, upto, out)
        self._reset_state()
        return out

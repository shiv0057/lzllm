"""Minimal decoder-only transformer for Qwen2 / Qwen3 / Llama / Mistral families (batch 1, chat use),
plus the Llama variants Granite (multipliers), SmolLM3 (NoPE layers) and OLMo-2 (post-norm, full-width QK norm),
Gemma 3 and Muse-Glimmer (text model; spec/SPEC_52_muse_glimmer.md).

Every linear layer is a QLinear (raw / ZN4-RS / EH). Layers may live on different GPUs (pipeline
split) or in pinned host memory (offload, staged to a GPU slot before use, see offload.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .qlinear import QLinear

PLAIN = {"Qwen2ForCausalLM", "Qwen3ForCausalLM", "LlamaForCausalLM", "MistralForCausalLM"}
VARIANTS = {"GraniteForCausalLM", "SmolLM3ForCausalLM", "Olmo2ForCausalLM",
            "Gemma3ForCausalLM", "Gemma3ForConditionalGeneration",     # Gemma 3: text model only
            "MuseGlimmerForConditionalGeneration"}                     # Muse-Glimmer: text model only (SPEC_52)
# multimodal checkpoints whose text model lzllm runs (text_config; vision weights kept for export only)
TEXT_OF_MM = {"Gemma3ForConditionalGeneration", "MuseGlimmerForConditionalGeneration"}
MOE = {"Qwen3MoeForCausalLM", "MixtralForCausalLM", "GptOssForCausalLM", "Glm4MoeForCausalLM"}        # attention as Qwen3 / Llama, routed experts (lzllm.moe)
# forward_fused with the routed experts as the MLP (GLM: partial RoPE in qkv_rope); gpt-oss: forward_gptoss_fused
FUSED_MOE = {"Qwen3MoeForCausalLM", "MixtralForCausalLM", "Glm4MoeForCausalLM", "GptOssForCausalLM"}
SUPPORTED = PLAIN | VARIANTS | MOE


@dataclass
class Config:
    arch: str
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    inter: int
    eps: float
    rope_theta: float
    rope_scaling: dict | None
    tie: bool
    vocab: int
    max_pos: int
    qk_norm: bool                      # Qwen3: RMSNorm per head on q, k
    # Llama variants (None / False = Llama behaviour)
    emb_mult: float | None = None      # Granite: embeddings * embedding_multiplier
    res_mult: float | None = None      # Granite: residual + branch * residual_multiplier
    attn_scale: float | None = None    # Granite: attention_multiplier instead of 1/sqrt(head_dim)
    logits_div: float | None = None    # Granite: logits / logits_scaling (in bf16, as HF)
    rope_layers: list[bool] | None = None   # SmolLM3: layer i applies RoPE iff rope_layers[i] (NoPE otherwise)
    olmo2: bool = False                # OLMo-2: no input norm, norms on the attention / MLP outputs, QK norm
                                       # over the whole projection, RMSNorm weight applied in fp32
    # MoE (Qwen3-MoE / Mixtral): `inter` is the per-expert intermediate size
    experts: int = 0
    top_k: int = 0
    norm_topk: bool = True             # renormalise the top-k probabilities
    route_f32: bool = False            # Mixtral: routing weights stay fp32 (Qwen3-MoE rounds them to bf16)
    # Gemma 3: (1 + w) RMSNorm in fp32, norms before and after attention and MLP, GELU-tanh, per-head QK norm,
    # sliding-window layers with their own RoPE base, logits soft-capping
    gemma3: bool = False
    windows: list[int | None] | None = None     # sliding window of layer i (None: global attention)
    rope_local_theta: float | None = None
    softcap: float | None = None
    rot_dim: int | None = None         # partial RoPE (GLM-4-MoE): only the first rot_dim of each head rotate
    # GLM-4-MoE: first `first_dense` layers are plain MLPs (`dense_inter`), sigmoid router with a correction
    # bias and group top-k, routing weights * routed_scale, one shared expert (`mlp.shared_experts`)
    glm: bool = False
    first_dense: int = 0
    dense_inter: int = 0
    routed_scale: float = 1.0
    n_group: int = 1
    topk_group: int = 1
    # gpt-oss (spec/SPEC_38_gpt_oss.md): attention sinks, q/k/v/o and expert biases, sliding / full layers
    # (windows), router softmax over the top-k logits, clamped SwiGLU (up + 1) * gate * sigmoid(alpha * gate)
    gptoss: bool = False
    swiglu_alpha: float = 1.702
    swiglu_limit: float = 7.0
    # Muse-Glimmer (spec/SPEC_52_muse_glimmer.md): Gemma 3's sandwich (1 + w) norms (the two after attention /
    # MLP with post_eps), weightless pow(-0.5) RMSNorm on the embeddings and per head on q, k (q then * qk_scale),
    # output gate o_proj(attn * sigmoid(agate(h))), SiLU, NoPE layers (rope_layers), final norm w (not 1 + w),
    # logits * out_mult before the soft-cap
    muse: bool = False
    post_eps: float | None = None
    qk_scale: float = 1.0
    out_mult: float | None = None

    def act(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x, approximate="tanh") if self.gemma3 else F.silu(x)

    @property
    def plain(self) -> bool:
        """The original Llama / Qwen computation: the fused Triton kernels and graph decode apply."""
        return self.arch in PLAIN

    @staticmethod
    def from_hf(c: dict) -> "Config":
        arch = (c.get("architectures") or ["?"])[0]
        if arch not in SUPPORTED:
            raise ValueError(f"unsupported architecture {arch} (supported: {', '.join(sorted(SUPPORTED))})")
        if arch == "Gemma3ForConditionalGeneration":
            c = {"tie_word_embeddings": c.get("tie_word_embeddings", True), **c["text_config"]}
        elif arch in TEXT_OF_MM:
            c = {"tie_word_embeddings": c.get("tie_word_embeddings", False), **c["text_config"]}
        heads = c["num_attention_heads"]
        rp = c.get("rope_parameters") or {}
        extra = {}
        if arch == "GraniteForCausalLM":
            extra = dict(emb_mult=float(c.get("embedding_multiplier", 1.0)), res_mult=float(c.get("residual_multiplier", 1.0)),
                         attn_scale=float(c.get("attention_multiplier", 1.0)), logits_div=float(c.get("logits_scaling", 1.0)))
        elif arch == "SmolLM3ForCausalLM":
            n = c["num_hidden_layers"]
            nr = c.get("no_rope_layers") or [int((i + 1) % c.get("no_rope_layer_interval", 4) != 0) for i in range(n)]
            if c.get("use_sliding_window") and c.get("sliding_window"):
                raise ValueError("SmolLM3 with sliding-window attention is not supported yet")
            extra = dict(rope_layers=[bool(x) for x in nr])
        elif arch == "Olmo2ForCausalLM":
            extra = dict(olmo2=True)
        elif arch == "Qwen3MoeForCausalLM":
            n = c["num_hidden_layers"]
            dense = [i for i in range(n) if i in (c.get("mlp_only_layers") or [])
                     or (i + 1) % c.get("decoder_sparse_step", 1) != 0]
            if dense:
                raise ValueError(f"Qwen3-MoE with dense MLP layers {dense} is not supported yet")
            extra = dict(experts=c.get("num_experts", c.get("num_local_experts")), top_k=c["num_experts_per_tok"],
                         norm_topk=bool(c.get("norm_topk_prob", False)), inter=c["moe_intermediate_size"])
        elif arch.startswith("Gemma3"):
            extra = _gemma3(c)
            if arch == "Gemma3ForConditionalGeneration":    # HF applies final_logit_softcapping only in the
                extra["softcap"] = None                     # text-only class (real configs: null anyway)
        elif arch == "MuseGlimmerForConditionalGeneration":
            extra = _muse(c)
        elif arch == "GptOssForCausalLM":
            n = c["num_hidden_layers"]
            lt = c.get("layer_types") or ["sliding_attention" if (i + 1) % 2 else "full_attention" for i in range(n)]
            extra = dict(experts=c["num_local_experts"], top_k=c["num_experts_per_tok"], gptoss=True,
                         windows=[c["sliding_window"] if t == "sliding_attention" else None for t in lt],
                         swiglu_alpha=float(c.get("swiglu_alpha", 1.702)), swiglu_limit=float(c.get("swiglu_limit", 7.0)))
        elif arch == "Glm4MoeForCausalLM":
            hd = c.get("head_dim") or c["hidden_size"] // heads
            prf = rp.get("partial_rotary_factor", c.get("partial_rotary_factor", 0.5))
            if c.get("n_shared_experts", 1) != 1:
                raise ValueError("GLM-4-MoE with n_shared_experts != 1 is not supported yet")
            extra = dict(experts=c["n_routed_experts"], top_k=c["num_experts_per_tok"], route_f32=True, glm=True,
                         norm_topk=bool(c.get("norm_topk_prob", True)), inter=c["moe_intermediate_size"],
                         dense_inter=c["intermediate_size"], first_dense=c.get("first_k_dense_replace", 0),
                         routed_scale=float(c.get("routed_scaling_factor", 1.0)), n_group=c.get("n_group", 1),
                         topk_group=c.get("topk_group", 1), rot_dim=int(hd * prf),
                         qk_norm=bool(c.get("use_qk_norm", False)))
        elif arch == "MixtralForCausalLM":
            extra = dict(experts=c["num_local_experts"], top_k=c["num_experts_per_tok"], route_f32=True)
        extra.setdefault("inter", c["intermediate_size"])
        base = dict(arch=arch, hidden=c["hidden_size"], layers=c["num_hidden_layers"], heads=heads,
                    kv_heads=c.get("num_key_value_heads", heads), head_dim=c.get("head_dim") or c["hidden_size"] // heads,
                    eps=c.get("rms_norm_eps", 1e-6),
                    rope_theta=c.get("rope_theta", rp.get("rope_theta", 10000.0)),
                    rope_scaling=c.get("rope_scaling") or (rp if rp.get("rope_type", "default") != "default" else None),
                    tie=bool(c.get("tie_word_embeddings", False)), vocab=c["vocab_size"],
                    max_pos=c.get("max_position_embeddings", 32768), qk_norm=arch in ("Qwen3ForCausalLM", "Qwen3MoeForCausalLM"))
        if "qk_norm" in extra:
            base["qk_norm"] = extra.pop("qk_norm")
        return Config(**{**base, **extra})

    def kv_bytes_per_token(self) -> int:
        return 2 * self.layers * self.kv_heads * self.head_dim * 2

    def layer_kv_bytes(self, ctx: int) -> int:
        return 2 * self.kv_heads * self.head_dim * 2 * ctx

    def layer_state_bytes(self, i: int, ctx: int) -> int:      # placement interface shared with Config35
        return self.layer_kv_bytes(ctx)


def _gemma3(c: dict) -> dict:
    """Gemma 3 text config, hub format (rope_theta, rope_local_base_freq, rope_scaling, sliding_window_pattern)
    or the transformers 5 one (rope_parameters per layer type, layer_types)."""
    if c.get("use_bidirectional_attention"):
        raise ValueError("Gemma 3 with bidirectional attention is not supported")
    if c.get("attn_logit_softcapping"):
        raise ValueError("attention logit soft-capping is not supported yet")
    n = c["num_hidden_layers"]
    lt = c.get("layer_types") or ["sliding_attention" if (i + 1) % c.get("sliding_window_pattern", 6) else
                                  "full_attention" for i in range(n)]
    rp = c.get("rope_parameters") or {}
    full = dict(rp.get("full_attention") or {})
    if not rp:
        full = dict(c.get("rope_scaling") or {})
        full["rope_theta"] = c.get("rope_theta", 1_000_000.0)
    local = (rp.get("sliding_attention") or {}).get("rope_theta", c.get("rope_local_base_freq", 10_000.0))
    if (rp.get("sliding_attention") or {}).get("rope_type", "default") != "default":
        raise ValueError("RoPE scaling on the sliding-window layers is not supported")
    scaling = full if full.get("rope_type", full.get("type", "default")) != "default" else None
    hs = c["hidden_size"]
    return dict(gemma3=True, windows=[c["sliding_window"] if t == "sliding_attention" else None for t in lt],
                rope_local_theta=float(local), rope_theta=float(full["rope_theta"]), rope_scaling=scaling,
                attn_scale=float(c.get("query_pre_attn_scalar", 256)) ** -0.5, softcap=c.get("final_logit_softcapping"),
                emb_mult=float(torch.tensor(hs ** 0.5, dtype=torch.bfloat16)),     # HF: the scale is a bf16 tensor
                qk_norm=True, tie=c.get("tie_word_embeddings") is not False)      # null in the hub configs = HF default True


def _muse(c: dict) -> dict:
    """Muse-Glimmer text config; layer_types / layer_rope_theta default as MuseGlimmerTextConfig does (every 4th
    layer counted back from the last is full attention without RoPE)."""
    n = c["num_hidden_layers"]
    full = [(n - 1 - i) % 4 == 0 for i in range(n)]
    lt = c.get("layer_types") or ["full_attention" if f else "sliding_attention" for f in full]
    rp = c.get("rope_parameters") or {}
    if rp.get("rope_type", "default") != "default":
        raise ValueError(f"Muse-Glimmer rope type {rp.get('rope_type')} not supported yet")
    theta = float(rp.get("rope_theta", c.get("rope_theta", 10000.0)))
    lrt = c.get("layer_rope_theta") or [0 if f else theta for f in full]
    if c.get("hidden_activation", "silu") != "silu":
        raise ValueError(f"Muse-Glimmer activation {c.get('hidden_activation')} not supported")
    if c.get("attention_bias"):
        raise ValueError("Muse-Glimmer with attention bias is not supported")
    hd = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    # HF applies one rotary table (rope_parameters) on every layer whose layer_rope_theta is non-zero
    return dict(muse=True, windows=[c["sliding_window"] if t == "sliding_attention" else None for t in lt],
                rope_layers=[bool(t) for t in lrt], rope_theta=theta, rope_scaling=None,
                attn_scale=hd ** -0.5, softcap=c.get("final_logit_softcapping"),
                post_eps=float(c.get("post_norm_eps", 1e-8)), qk_scale=float(c.get("qk_scale_factor", 1.0)),
                out_mult=c.get("output_multiplier"), eps=float(c.get("rms_norm_eps", 1e-5)))


def gemma_inv_freq(theta: float, dim: int, scaling: dict | None = None) -> torch.Tensor:
    """HF's computation exactly (fp32 on the CPU); `linear` scaling divides by the factor."""
    f = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    if scaling:
        if scaling.get("rope_type", scaling.get("type")) != "linear":
            raise ValueError(f"Gemma 3 rope scaling {scaling.get('rope_type')} not supported yet")
        f = f / scaling["factor"]
    return f


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(x.dtype)


def rms_norm_f32w(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """OLMo-2 / T5 style: the weight multiplies the fp32 normalised values, then one rounding to bf16."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (w * xf).to(x.dtype)


def gemma_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return rms_norm_f32w(x, 1.0 + w.float(), eps)


def pow_norm(x: torch.Tensor, eps: float, w: torch.Tensor | None = None) -> torch.Tensor:
    """MuseGlimmerRMSNorm: x * pow(mean(x^2) + eps, -0.5) in fp32 (written as HF does; torch computes it as rsqrt),
    times the fp32 weight if given, one rounding to x's dtype."""
    xf = x.float()
    xf = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    return (xf * w.float() if w is not None else xf).to(x.dtype)


def final_norm(cfg: "Config", x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if cfg.gemma3:
        return gemma_norm(x, w, cfg.eps)
    if cfg.muse:
        return pow_norm(x, cfg.eps, w)
    return (rms_norm_f32w if cfg.olmo2 else rms_norm)(x, w, cfg.eps)


def embed_scale(cfg: "Config", x: torch.Tensor) -> torch.Tensor:
    if cfg.muse:                # weightless norm on the looked-up rows (MuseGlimmerTextNormedEmbedding)
        return pow_norm(x, cfg.eps)
    return x * cfg.emb_mult if cfg.emb_mult is not None else x


def logits_out(cfg: "Config", logits: torch.Tensor) -> torch.Tensor:
    """bf16 logits of the output layer -> what the model returns (Granite divides, Gemma soft-caps, Muse-Glimmer
    multiplies then soft-caps; all in bf16 as HF)."""
    if cfg.out_mult is not None:
        logits = logits * cfg.out_mult
    if cfg.softcap:
        return torch.tanh(logits / cfg.softcap) * cfg.softcap
    return logits / cfg.logits_div if cfg.logits_div is not None else logits


def yarn(base: float, dim: int, rs: dict, max_pos: int) -> tuple[torch.Tensor, float]:
    """transformers' _compute_yarn_parameters (fp32 on the CPU): (inv_freq [dim/2], attention factor applied to
    cos / sin). spec/SPEC_33_yarn_rope.md."""
    factor = rs.get("factor")
    old = rs["original_max_position_embeddings"]
    if factor is None:
        factor = max_pos / old

    def get_mscale(scale, m=1):
        return 1.0 if scale <= 1 else 0.1 * m * math.log(scale) + 1.0

    af = rs.get("attention_factor")
    if af is None:
        ms, msa = rs.get("mscale"), rs.get("mscale_all_dim")
        af = float(get_mscale(factor, ms) / get_mscale(factor, msa)) if ms and msa else get_mscale(factor)
    beta_fast, beta_slow = rs.get("beta_fast") or 32, rs.get("beta_slow") or 1

    def corr(rot):
        return (dim * math.log(old / (rot * 2 * math.pi))) / (2 * math.log(base))

    lo, hi = corr(beta_fast), corr(beta_slow)
    if rs.get("truncate", True):
        lo, hi = math.floor(lo), math.ceil(hi)
    lo, hi = max(lo, 0), min(hi, dim - 1)
    if lo == hi:
        hi += 0.001
    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - lo) / (hi - lo), 0, 1)
    pos_freqs = base ** (torch.arange(0, dim, 2).to(dtype=torch.float) / dim)
    extra, inter = 1.0 / pos_freqs, 1.0 / (factor * pos_freqs)
    ef = 1 - ramp
    return inter * (1 - ef) + extra * ef, af


def rope_type(rs: dict | None) -> str:
    return (rs or {}).get("rope_type", (rs or {}).get("type", "default")) or "default"


def attention_factor(cfg: Config) -> float:
    """Factor on cos / sin (YaRN; 1 otherwise)."""
    if rope_type(cfg.rope_scaling) != "yarn":
        return 1.0
    return yarn(cfg.rope_theta, cfg.rot_dim or cfg.head_dim, cfg.rope_scaling, cfg.max_pos)[1]


def inv_freq(cfg: Config) -> torch.Tensor:
    """transformers' computation exactly (fp32 on the CPU, llama3 scaling in fp32): a float64 version differs
    in the last bit of about a third of the entries, which the bf16 tables mostly hide but OLMo-2's fp32 ones
    do not (2026-12-02, OLMo-2-1B: hidden states differed from layer 0 on an 800-token prompt)."""
    d = cfg.rot_dim or cfg.head_dim
    f = 1.0 / (cfg.rope_theta ** (torch.arange(0, d, 2, dtype=torch.int64).float() / d))
    rs = cfg.rope_scaling
    if rope_type(rs) == "yarn":
        return yarn(cfg.rope_theta, d, rs, cfg.max_pos)[0]
    if rs and rs.get("rope_type", rs.get("type")) == "llama3":
        factor, lo, hi = rs["factor"], rs.get("low_freq_factor", 1.0), rs.get("high_freq_factor", 4.0)
        old = rs.get("original_max_position_embeddings", 8192)
        lo_wl, hi_wl = old / lo, old / hi
        wl = 2 * math.pi / f
        g = torch.where(wl > lo_wl, f / factor, f)
        smooth = (old / wl - lo) / (hi - lo)
        smoothed = (1 - smooth) * g / factor + smooth * g
        f = torch.where(~(wl < hi_wl) * ~(wl > lo_wl), smoothed, g)
    elif rs and rs.get("rope_type", rs.get("type")) not in (None, "default"):
        raise ValueError(f"rope scaling {rs.get('rope_type', rs.get('type'))} not supported yet")
    return f


class Rope:
    def __init__(self, cfg: Config, max_ctx: int, device):
        self.f32 = False
        if cfg.gemma3:
            self._gemma3(cfg, max_ctx, device)
            return
        # on the GPU, as transformers does: CPU and GPU cos / sin differ in the last fp32 bit, which flips a bf16
        # rounding now and then at larger positions (Qwen3-0.6B, 811-token prompt: layer 0 99.6% bit-equal)
        t = torch.arange(max_ctx, dtype=torch.float32, device=device)
        fr = t[:, None] * inv_freq(cfg).to(device)[None, :]
        emb = torch.cat([fr, fr], -1)
        af = attention_factor(cfg)          # YaRN: HF multiplies cos / sin before the cast
        c_, s_ = (emb.cos(), emb.sin()) if af == 1.0 else (emb.cos() * af, emb.sin() * af)
        self.cos = c_.to(torch.bfloat16)
        self.sin = s_.to(torch.bfloat16)
        self.f32 = cfg.olmo2
        if self.f32:    # OLMo-2: cos / sin stay fp32 (computed on the GPU, as HF does) and q, k rotate in fp32
            fr = torch.arange(max_ctx, dtype=torch.float32, device=device)[:, None] * inv_freq(cfg).to(device)[None, :]
            emb = torch.cat([fr, fr], -1)
            self.cos32, self.sin32 = (emb.cos(), emb.sin()) if af == 1.0 else (emb.cos() * af, emb.sin() * af)

    def _gemma3(self, cfg: Config, max_ctx: int, device) -> None:
        """Global and sliding-window tables, computed on the GPU from HF's fp32 inv_freq, as HF does."""
        pos = torch.arange(max_ctx, dtype=torch.float32, device=device)[:, None]
        tabs = []
        for th, sc in ((cfg.rope_theta, cfg.rope_scaling), (cfg.rope_local_theta, None)):
            fr = pos * gemma_inv_freq(th, cfg.head_dim, sc).to(device)[None, :]
            emb = torch.cat([fr, fr], -1)
            tabs.append((emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)))
        (self.cos, self.sin), (self.cos_l, self.sin_l) = tabs

    def apply(self, x: torch.Tensor, pos0: int, local: bool = False) -> torch.Tensor:
        """x [heads, T, hd]; local: Gemma 3 sliding-window table"""
        d = self.cos.shape[-1]
        if d < x.shape[-1]:             # partial RoPE (HF: rotate the first d, concatenate the rest)
            return torch.cat([self.apply(x[..., :d], pos0, local), x[..., d:]], -1)
        T = x.shape[1]
        h = x.shape[-1] // 2
        rot = torch.cat([-x[..., h:], x[..., :h]], -1)
        if self.f32:
            return (x * self.cos32[pos0: pos0 + T] + rot * self.sin32[pos0: pos0 + T]).to(x.dtype)
        if local:
            return x * self.cos_l[pos0: pos0 + T] + rot * self.sin_l[pos0: pos0 + T]
        cos, sin = self.cos[pos0: pos0 + T], self.sin[pos0: pos0 + T]
        return x * cos + rot * sin


def rope_at(rope: "Rope", x: torch.Tensor, pos_t: torch.Tensor) -> torch.Tensor:
    """x [heads, 1, hd]; position given as a device tensor (CUDA/HIP-graph friendly)."""
    cos, sin = rope.cos.index_select(0, pos_t), rope.sin.index_select(0, pos_t)
    h = x.shape[-1] // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], -1)
    return x * cos + rot * sin


def fusable(cfg: Config) -> bool:
    """Layers of this architecture have a fused path (Layer.fused; the engines merge q|k|v for it)."""
    if not (cfg.plain or cfg.gemma3 or cfg.arch in FUSED_MOE):
        return False
    if cfg.rot_dim:
        from .kernels.ops import rope_fusable
        return rope_fusable(cfg.head_dim, cfg.rot_dim)
    return True


class Layer:
    def __init__(self, cfg: Config, w: dict[str, QLinear | torch.Tensor], fused: bool = False, index: int = 0):
        self.cfg = cfg
        # Triton norm/rope/silu kernels (q|k|v and gate|up merged where the formats allow); Gemma 3 has its own
        # fused path (forward_gemma3_fused, spec/SPEC_41_fast_launch.md §5)
        self.fused = fused and fusable(cfg)
        self.rope = cfg.rope_layers is None or cfg.rope_layers[index]
        self.window = cfg.windows[index] if cfg.windows else None
        self.w = w          # q k v o gate up down : QLinear; in_norm post_norm [q_norm k_norm] : tensors
        if self.fused and cfg.gemma3:   # gemma_norm's fp32 weights 1 + w, computed once
            self.g1 = {k: 1.0 + w[k].float() for k in ("in_norm", "post_norm", "pre_ff_norm", "post_ff_norm",
                                                         "q_norm", "k_norm")}

    def tensors(self):
        return self.w

    def forward(self, x: torch.Tensor, pos0: int, kv: tuple[torch.Tensor, torch.Tensor], rope: Rope,
                w: dict | None = None) -> torch.Tensor:
        """x [T, hidden] on this layer's device; kv caches [kv_heads, max_ctx, hd]."""
        c = self.cfg
        w = w or self.w
        if self.fused:
            if c.gemma3:
                return self.forward_gemma3_fused(x, pos0, kv, rope, w)
            if c.gptoss:
                return self.forward_gptoss_fused(x, pos0, kv, rope, w)
            return self.forward_fused(x, pos0, kv, rope, w)
        if c.gemma3:
            return self.forward_gemma3(x, pos0, kv, rope, w)
        if c.muse:
            return self.forward_muse(x, pos0, kv, rope, w)
        if c.gptoss:
            return self.forward_gptoss(x, pos0, kv, rope, w)
        T = x.shape[0]
        h = x if c.olmo2 else rms_norm(x, w["in_norm"], c.eps)
        q, k, v = w["q"](h), w["k"](h), w["v"](h)
        if c.olmo2:
            q = rms_norm_f32w(q, w["q_norm"], c.eps)
            k = rms_norm_f32w(k, w["k_norm"], c.eps)
        q = q.view(T, c.heads, c.head_dim).transpose(0, 1)
        k = k.view(T, c.kv_heads, c.head_dim).transpose(0, 1)
        v = v.view(T, c.kv_heads, c.head_dim).transpose(0, 1)
        if c.qk_norm:
            q = rms_norm(q, w["q_norm"], c.eps)
            k = rms_norm(k, w["k_norm"], c.eps)
        if self.rope:
            q = rope.apply(q, pos0)
            k = rope.apply(k, pos0)
        kc, vc = kv
        kc[:, pos0: pos0 + T] = k
        vc[:, pos0: pos0 + T] = v
        L = pos0 + T
        sc = c.attn_scale
        if T == 1:
            o = F.scaled_dot_product_attention(q[None], kc[None, :, :L], vc[None, :, :L], enable_gqa=True, scale=sc)
        elif pos0 == 0:
            o = F.scaled_dot_product_attention(q[None], kc[None, :, :L], vc[None, :, :L], is_causal=True, enable_gqa=True,
                                               scale=sc)
        else:
            i = torch.arange(T, device=x.device)[:, None] + pos0
            j = torch.arange(L, device=x.device)[None, :]
            o = F.scaled_dot_product_attention(q[None], kc[None, :, :L], vc[None, :, :L], attn_mask=j <= i, enable_gqa=True,
                                               scale=sc)
        o = o[0].transpose(0, 1).reshape(T, c.heads * c.head_dim)
        a = w["o"](o)
        if c.olmo2:
            x = x + rms_norm_f32w(a, w["post_norm"], c.eps)
            m = w["down"](F.silu(w["gate"](x)) * w["up"](x))
            return x + rms_norm_f32w(m, w["post_ff_norm"], c.eps)
        x = x + (a * c.res_mult if c.res_mult is not None else a)
        h = rms_norm(x, w["post_norm"], c.eps)
        m = self.mlp(h, w)
        return x + (m * c.res_mult if c.res_mult is not None else m)

    def mlp(self, h: torch.Tensor, w: dict) -> torch.Tensor:
        return w["down"](F.silu(w["gate"](h)) * w["up"](h))

    def forward_gemma3(self, x, pos0, kv, rope, w):
        c = self.cfg
        T = x.shape[0]
        h = gemma_norm(x, w["in_norm"], c.eps)
        q = gemma_norm(w["q"](h).view(T, c.heads, c.head_dim), w["q_norm"], c.eps).transpose(0, 1)
        k = gemma_norm(w["k"](h).view(T, c.kv_heads, c.head_dim), w["k_norm"], c.eps).transpose(0, 1)
        v = w["v"](h).view(T, c.kv_heads, c.head_dim).transpose(0, 1)
        local = self.window is not None
        q, k = rope.apply(q, pos0, local), rope.apply(k, pos0, local)
        o = self.attn_windowed(q, k, v, pos0, kv)
        x = x + gemma_norm(w["o"](o), w["post_norm"], c.eps)
        h = gemma_norm(x, w["pre_ff_norm"], c.eps)
        m = w["down"](F.gelu(w["gate"](h), approximate="tanh") * w["up"](h))
        return x + gemma_norm(m, w["post_ff_norm"], c.eps)

    def attn_windowed(self, q, k, v, pos0: int, kv) -> torch.Tensor:
        """q [H, T, hd], k / v [KV, T, hd] (written to the caches) -> o [T, H * hd]: causal attention, over the
        layer's sliding window if it has one, with the masks HF's sdpa path uses (Gemma 3, Muse-Glimmer)."""
        c = self.cfg
        T = q.shape[1]
        kc, vc = kv
        kc[:, pos0: pos0 + T] = k
        vc[:, pos0: pos0 + T] = v
        L = pos0 + T
        kk, vv = kc[None, :, :L], vc[None, :, :L]
        W = self.window
        # what HF's sdpa path does: no mask (is_causal for a prompt) when nothing is masked beyond causality,
        # else a boolean mask with K/V repeated per query head (masked SDPA does not take enable_gqa there)
        if (T == 1 or pos0 == 0) and (W is None or L < W):
            o = F.scaled_dot_product_attention(q[None], kk, vv, is_causal=T > 1, enable_gqa=True, scale=c.attn_scale)
        else:
            j0 = 0
            if T == 1 and W is not None:
                # HF decodes a sliding layer over its window cache (the last W tokens, all visible, mask given)
                j0 = L - W
                kk, vv = kk[:, :, j0:], vv[:, :, j0:]
            i = torch.arange(T, device=q.device)[:, None] + pos0
            j = torch.arange(j0, L, device=q.device)[None, :]
            m = (j <= i) & (j > i - W) if W is not None else j <= i
            rep = c.heads // c.kv_heads
            o = F.scaled_dot_product_attention(q[None], kk.repeat_interleave(rep, 1), vv.repeat_interleave(rep, 1),
                                               attn_mask=m, scale=c.attn_scale)
        return o[0].transpose(0, 1).reshape(T, c.heads * c.head_dim)

    def forward_muse(self, x, pos0, kv, rope, w):
        """Muse-Glimmer (spec/SPEC_52_muse_glimmer.md), HF's rounding steps: weightless pow-norm per head on q, k,
        q * qk_scale in bf16, RoPE only on rope layers, output gated by sigmoid(agate(h)), sandwich norms."""
        c = self.cfg
        T = x.shape[0]
        h = gemma_norm(x, w["in_norm"], c.eps)
        q = w["q"](h).view(T, c.heads, c.head_dim).transpose(0, 1)
        k = w["k"](h).view(T, c.kv_heads, c.head_dim).transpose(0, 1)
        v = w["v"](h).view(T, c.kv_heads, c.head_dim).transpose(0, 1)
        q = pow_norm(q, c.eps) * c.qk_scale
        k = pow_norm(k, c.eps)
        if self.rope:
            q, k = rope.apply(q, pos0), rope.apply(k, pos0)
        o = self.attn_windowed(q, k, v, pos0, kv)
        o = o * torch.sigmoid(w["agate"](h))
        x = x + gemma_norm(w["o"](o), w["post_norm"], c.post_eps)
        h = gemma_norm(x, w["pre_ff_norm"], c.eps)
        m = w["down"](F.silu(w["gate"](h)) * w["up"](h))
        return x + gemma_norm(m, w["post_ff_norm"], c.post_eps)

    def forward_gemma3_fused(self, x, pos0, kv, rope, w):
        """forward_gemma3 with fused kernels: ~12 launches per layer instead of ~90 (same rounding steps; fp32
        reduction order and the GELU's tanh may differ in the last bit)."""
        from .kernels import ops
        c, g = self.cfg, self.g1
        T = x.shape[0]
        kc, vc = kv
        h = ops.rmsnorm(x, g["in_norm"], c.eps, f32w=True)
        qkv = w["qkv"](h) if "qkv" in w else torch.cat([w["q"](h), w["k"](h), w["v"](h)], -1)
        local = self.window is not None
        cos, sin = (rope.cos_l, rope.sin_l) if local else (rope.cos, rope.sin)
        q = ops.qkv_rope(qkv, c, g["q_norm"], g["k_norm"], cos, sin, pos0, kc, vc, f32w=True)
        W = self.window
        if ops.decode_attention_ok(c.heads, c.kv_heads, T, pos0):  # spec/SPEC_44_decode_attention.md
            o = ops.decode_attention(q, kc, vc, pos0, c.attn_scale, W)
        else:
            L = pos0 + T
            kk, vv = kc[None, :, :L], vc[None, :, :L]
            if (T == 1 or pos0 == 0) and (W is None or L < W):
                o = F.scaled_dot_product_attention(q[None], kk, vv, is_causal=T > 1, enable_gqa=True, scale=c.attn_scale)
            else:
                j0 = 0
                if T == 1 and W is not None:
                    j0 = L - W
                    kk, vv = kk[:, :, j0:], vv[:, :, j0:]
                i = torch.arange(T, device=x.device)[:, None] + pos0
                j = torch.arange(j0, L, device=x.device)[None, :]
                m = (j <= i) & (j > i - W) if W is not None else j <= i
                rep = c.heads // c.kv_heads
                o = F.scaled_dot_product_attention(q[None], kk.repeat_interleave(rep, 1), vv.repeat_interleave(rep, 1),
                                                   attn_mask=m, scale=c.attn_scale)
            o = o[0].transpose(0, 1).reshape(T, c.heads * c.head_dim)
        x, h = ops.sandwich(w["o"](o), x, g["post_norm"], c.eps, g["pre_ff_norm"])
        gu = w["gateup"](h) if "gateup" in w else torch.cat([w["gate"](h), w["up"](h)], -1)
        return ops.sandwich(w["down"](ops.gelu_mul(gu)), x, g["post_ff_norm"], c.eps)

    def forward_gptoss(self, x, pos0, kv, rope, w):
        """gpt-oss: HF's eager attention with sinks (the only attention HF has for it: QK^T * scale + mask, the
        per-head sink logit appended, max subtracted, softmax in BF16, sink column dropped, times V)."""
        c = self.cfg
        T = x.shape[0]
        h = rms_norm_f32w(x, w["in_norm"], c.eps)          # weight applied in fp32 (GptOssRMSNorm)
        q = w["q"](h).view(T, c.heads, c.head_dim).transpose(0, 1)
        k = w["k"](h).view(T, c.kv_heads, c.head_dim).transpose(0, 1)
        v = w["v"](h).view(T, c.kv_heads, c.head_dim).transpose(0, 1)
        q, k = rope.apply(q, pos0), rope.apply(k, pos0)
        kc, vc = kv
        kc[:, pos0: pos0 + T] = k
        vc[:, pos0: pos0 + T] = v
        x = x + w["o"](self.attn_gptoss(q, kc, vc, pos0, w))
        h = rms_norm_f32w(x, w["post_norm"], c.eps)
        return x + self.mlp(h, w)

    def attn_gptoss(self, q, kc, vc, pos0: int, w: dict) -> torch.Tensor:
        """q [H, T, hd], k / v of this step already in the caches -> o [T, H * hd] (eager, with sinks)."""
        c = self.cfg
        T = q.shape[1]
        L = pos0 + T
        W = self.window
        j0 = max(0, pos0 - W + 1) if W is not None else 0      # keys no query of this step can see are skipped
        rep = c.heads // c.kv_heads
        kk = kc[:, j0:L].repeat_interleave(rep, 0)
        vv = vc[:, j0:L].repeat_interleave(rep, 0)
        a = torch.matmul(q, kk.transpose(1, 2)) * (c.attn_scale or c.head_dim ** -0.5)     # [H, T, L - j0]
        if T > 1 or W is not None:
            i = torch.arange(T, device=q.device)[:, None] + pos0
            j = torch.arange(j0, L, device=q.device)[None, :]
            m = (j <= i) & (j > i - W) if W is not None else j <= i
            a = a + torch.zeros(m.shape, dtype=a.dtype, device=a.device).masked_fill(~m, torch.finfo(a.dtype).min)
        a = torch.cat([a, w["sinks"].reshape(-1, 1, 1).expand(-1, T, 1).to(a.dtype)], -1)
        a = a - a.max(-1, keepdim=True).values
        p = F.softmax(a, dim=-1, dtype=a.dtype)[..., :-1]
        return torch.matmul(p, vv).transpose(0, 1).reshape(T, c.heads * c.head_dim)

    def forward_gptoss_fused(self, x, pos0, kv, rope, w):
        """forward_gptoss with fused kernels: merged q|k|v (+ bias), RoPE and the cache write in one kernel, the
        decode attention with sinks in one kernel (ops.sink_attention; a prompt keeps the eager attention), the
        residual add with the next norm. Same rounding steps; fp32 sum orders differ."""
        from .kernels import ops
        c = self.cfg
        T = x.shape[0]
        kc, vc = kv
        h = ops.rmsnorm(x, w["in_norm"], c.eps, f32w=True)
        qkv = w["qkv"](h) if "qkv" in w else torch.cat([w["q"](h), w["k"](h), w["v"](h)], -1)
        q = ops.qkv_rope(qkv, c, None, None, rope.cos, rope.sin, pos0, kc, vc)
        if ops.decode_attention_ok(c.heads, c.kv_heads, T, pos0):  # softmax in fp32 (spec/SPEC_44 §2.3)
            o = ops.decode_attention(q, kc, vc, pos0, c.attn_scale or c.head_dim ** -0.5, self.window, w["sinks"])
        elif T == 1:
            L = pos0 + 1
            j0 = max(0, pos0 - self.window + 1) if self.window is not None else 0
            o = ops.sink_attention(q, kc, vc, w["sinks"], j0, L, c.attn_scale or c.head_dim ** -0.5)
        else:
            o = self.attn_gptoss(q, kc, vc, pos0, w)
        h, x = ops.rmsnorm(w["o"](o), w["post_norm"], c.eps, residual=x, f32w=True)
        return x + self.mlp(h, w)

    def forward_fused(self, x, pos0, kv, rope, w):
        """Same math as forward() with merged q|k|v and gate|up and fused elementwise kernels."""
        from .kernels import ops
        c = self.cfg
        T = x.shape[0]
        kc, vc = kv
        h = ops.rmsnorm(x, w["in_norm"], c.eps)
        qkv = w["qkv"](h) if "qkv" in w else torch.cat([w["q"](h), w["k"](h), w["v"](h)], -1)
        q = ops.qkv_rope(qkv, c, w.get("q_norm"), w.get("k_norm"), rope.cos, rope.sin, pos0, kc, vc)
        if ops.decode_attention_ok(c.heads, c.kv_heads, T, pos0):  # spec/SPEC_44_decode_attention.md
            o = ops.decode_attention(q, kc, vc, pos0, c.attn_scale)
        else:
            L = pos0 + T
            if T == 1:
                o = F.scaled_dot_product_attention(q[None], kc[None, :, :L], vc[None, :, :L], enable_gqa=True)
            elif pos0 == 0:
                o = F.scaled_dot_product_attention(q[None], kc[None, :, :L], vc[None, :, :L], is_causal=True, enable_gqa=True)
            else:
                i = torch.arange(T, device=x.device)[:, None] + pos0
                j = torch.arange(L, device=x.device)[None, :]
                o = F.scaled_dot_product_attention(q[None], kc[None, :, :L], vc[None, :, :L], attn_mask=j <= i, enable_gqa=True)
            o = o[0].transpose(0, 1).reshape(T, c.heads * c.head_dim)
        h, x = ops.rmsnorm(w["o"](o), w["post_norm"], c.eps, residual=x)
        return x + self.mlp_fused(h, w)

    def mlp_fused(self, h: torch.Tensor, w: dict) -> torch.Tensor:
        """MLP of forward_fused (moe.LayerMoE: the routed experts)."""
        from .kernels import ops
        gu = w["gateup"](h) if "gateup" in w else torch.cat([w["gate"](h), w["up"](h)], -1)
        return w["down"](ops.silu_mul(gu))

    def forward_decode(self, x: torch.Tensor, pos_t: torch.Tensor, mask: torch.Tensor, Lb: int,
                       kv: tuple[torch.Tensor, torch.Tensor], rope: Rope) -> torch.Tensor:
        """One token, static shapes: attends over the first Lb cache slots with an additive mask."""
        c, w = self.cfg, self.w
        h = rms_norm(x, w["in_norm"], c.eps)
        q = w["q"](h).view(1, c.heads, c.head_dim).transpose(0, 1)
        k = w["k"](h).view(1, c.kv_heads, c.head_dim).transpose(0, 1)
        v = w["v"](h).view(1, c.kv_heads, c.head_dim).transpose(0, 1)
        if c.qk_norm:
            q = rms_norm(q, w["q_norm"], c.eps)
            k = rms_norm(k, w["k_norm"], c.eps)
        q = rope_at(rope, q, pos_t)
        k = rope_at(rope, k, pos_t)
        kc, vc = kv
        kc.index_copy_(1, pos_t, k)
        vc.index_copy_(1, pos_t, v)
        o = F.scaled_dot_product_attention(q[None], kc[None, :, :Lb], vc[None, :, :Lb], attn_mask=mask, enable_gqa=True)
        o = o[0].transpose(0, 1).reshape(1, c.heads * c.head_dim)
        x = x + w["o"](o)
        h = rms_norm(x, w["post_norm"], c.eps)
        return x + w["down"](F.silu(w["gate"](h)) * w["up"](h))


LAYER_KEYS = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
              "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj",
              "agate": "self_attn.gate_proj"}         # Muse-Glimmer's attention output gate
OPTIONAL_KEYS = {"agate"}                              # loaded only where the checkpoint has them
NORM_KEYS = {"in_norm": "input_layernorm.weight", "post_norm": "post_attention_layernorm.weight",
             "q_norm": "self_attn.q_norm.weight", "k_norm": "self_attn.k_norm.weight",
             "post_ff_norm": "post_feedforward_layernorm.weight",           # OLMo-2, Gemma 3
             "pre_ff_norm": "pre_feedforward_layernorm.weight"}             # Gemma 3

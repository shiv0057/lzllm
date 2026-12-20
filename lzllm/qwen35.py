"""Qwen3.5-MoE text model (Qwen3_5MoeForConditionalGeneration / Qwen3_5MoeForCausalLM, e.g. Ornith-1.5-35B-A3B).

Reference implementation in plain PyTorch (design step 2): the math mirrors transformers'
modeling_qwen3_5_moe.py op for op, so with raw weights the results match HF; compressed weights
go through QLinear like every other model.

  * hybrid token mixer: Gated DeltaNet (linear attention, fixed-size state per layer) and, every
    `full_attention_interval`-th layer, gated full attention with a KV cache (partial RoPE)
  * sparse MoE: softmax router, top-k experts (renormalised) + a sigmoid-gated shared expert
  * zero-centred RMSNorm (x * (1 + w)), computed in fp32
  * text only: the vision tower and the MTP head are not loaded (compress.py drops them)

Placement (make_plan): layers fill the GPUs in order. A layer that does not fit keeps its dense
part (mixer, router, shared expert) and its state on the last GPU, while its routed experts stay in
pinned host memory; only the experts the router picks are copied to the GPU (decode: top-k of 256).

Linear-attention state cannot be rolled back, so KV-prefix reuse only works when the new prompt
extends everything the state has absorbed; otherwise the prompt is recomputed from position 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from safetensors import safe_open

from . import gpu
from .engine import Engine, GenParams, GenStats, _bf16
from .gpu import GPUInfo
import os

from .kernels import eh, kquant, ops, zn4
from . import hostexperts
from .placement import WORKSPACE, Plan, head_decode_bytes
from .qlinear import QLinear, Scratch, load_embedding
from .kernels import deltanet as dn_kernel
from .store import CompressedModel

ARCHS = {"Qwen3_5MoeForConditionalGeneration", "Qwen3_5MoeForCausalLM"}


QWEN4_ARCHS = {"Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM"}    # lzllm/qwen4.py (SPEC_30)


def is_qwen35(c: dict) -> bool:
    """Qwen3.5-MoE, or Qwen4-MoE (same checkpoint layout, placement and engine with hooks: qwen4.py)."""
    return (c.get("architectures") or ["?"])[0] in ARCHS | QWEN4_ARCHS


def is_qwen4(c: dict) -> bool:
    return (c.get("architectures") or ["?"])[0] in QWEN4_ARCHS


def source_rename(name: str) -> str | None:
    """Checkpoint tensor name -> lzllm name (None: not used by the text model)."""
    if name.startswith(("model.visual.", "mtp.", "visual.")):
        return None
    if name.startswith("model.language_model."):
        return "model." + name[len("model.language_model."):]
    return name


@dataclass
class Config35:
    arch: str
    hidden: int
    layers: int
    layer_types: list[str]
    heads: int
    kv_heads: int
    head_dim: int
    rot_dim: int
    rope_theta: float
    lk_heads: int
    lv_heads: int
    lk_dim: int
    lv_dim: int
    conv_k: int
    experts: int
    top_k: int
    moe_inter: int
    shared_inter: int
    eps: float
    vocab: int
    max_pos: int
    tie: bool
    gate_act: str = "silu"      # DeltaNet output gate (Qwen4: config output_gate_type)
    rope_scaling: dict | None = None    # YaRN (spec/SPEC_33_yarn_rope.md); None: default RoPE
    out_vtiled: bool = False    # out_proj's input columns in llama.cpp's tiled V-head order (GGUF, SPEC_36)

    @staticmethod
    def from_hf(c: dict) -> "Config35":
        arch = (c.get("architectures") or ["?"])[0]
        t = c.get("text_config", c)
        rp = t.get("rope_parameters") or {}
        if rp.get("rope_type", "default") not in ("default", "yarn"):
            raise ValueError(f"rope type {rp.get('rope_type')} not supported yet")
        hd = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
        prf = rp.get("partial_rotary_factor", t.get("partial_rotary_factor", 1.0))
        n = t["num_hidden_layers"]
        lt = t.get("layer_types") or ["full_attention" if (i + 1) % t.get("full_attention_interval", 4) == 0
                                      else "linear_attention" for i in range(n)]
        return Config35(arch=arch, hidden=t["hidden_size"], layers=n, layer_types=list(lt),
                        heads=t["num_attention_heads"], kv_heads=t["num_key_value_heads"], head_dim=hd,
                        rot_dim=int(hd * prf), rope_theta=rp.get("rope_theta", t.get("rope_theta", 10000.0)),
                        lk_heads=t["linear_num_key_heads"], lv_heads=t["linear_num_value_heads"],
                        lk_dim=t["linear_key_head_dim"], lv_dim=t["linear_value_head_dim"],
                        conv_k=t["linear_conv_kernel_dim"], experts=t.get("num_experts", t.get("num_local_experts")), top_k=t["num_experts_per_tok"],
                        moe_inter=t["moe_intermediate_size"], shared_inter=t["shared_expert_intermediate_size"],
                        eps=t.get("rms_norm_eps", 1e-6), vocab=t["vocab_size"],
                        max_pos=t.get("max_position_embeddings", 32768),
                        rope_scaling=rp if rp.get("rope_type") == "yarn" else None,
                        out_vtiled=bool(t.get("lzllm_out_proj_vtiled", False)),
                        tie=bool(c.get("tie_word_embeddings", t.get("tie_word_embeddings", False))))

    @property
    def conv_dim(self) -> int:
        return 2 * self.lk_heads * self.lk_dim + self.lv_heads * self.lv_dim

    def layer_state_bytes(self, i: int, ctx: int) -> int:
        if self.layer_types[i] == "full_attention":
            return 2 * self.kv_heads * self.head_dim * 2 * ctx
        return self.conv_dim * (self.conv_k - 1) * 2 + self.lv_heads * self.lk_dim * self.lv_dim * 4


# ---------------------------------------------------------------------------------------------- math
def zc_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen3_5MoeRMSNorm: fp32 norm, times (1 + w), cast back."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * (1.0 + w.float())).type_as(x)


def gated_rms_norm(x: torch.Tensor, gate: torch.Tensor, w: torch.Tensor, eps: float, act: str = "silu") -> torch.Tensor:
    """Qwen3_5MoeRMSNormGated (norm before gate); act "sigmoid" for Qwen4-MoE."""
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    h = w * xf.to(dt)
    g = torch.sigmoid(gate.float()) if act == "sigmoid" else F.silu(gate.float())
    return (h * g).to(dt)


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


_HIP = None
_TRSM = torch.linalg.solve_triangular     # the original, also when a caller (tests) wraps torch.linalg's


# rocBLAS trsm on gfx12 (R9700, ROCm 7.2) takes ~80 ms for the [32, 7, 64, 64] chunk systems of a 400-token
# prefill (0.3 ms on gfx1100): there, a = I + N is inverted blockwise (forward substitution in 16 x 16 diagonal
# blocks, then [[A^-1, 0], [-B^-1 C A^-1, B^-1]] merges) and multiplied. Off with LZLLM_FUSED_OPS=0 (the HF
# parity path keeps HF's call) or LZLLM_DN_INV=0; LZLLM_DN_INV=1 uses it on every GPU. SPEC_37.
# (Not the doubling product (I - N)(I + N^2)..(I + N^32): with similar keys and slow decay, N^p grows to ~1e17
# while a^-1 stays O(1), and the fp32 cancellation left a relative error of 1e9 -> NaN in Qwen4 prefill.)
_DN_INV = os.environ.get("LZLLM_DN_INV", "auto")
_inv_arch: dict = {}


def _use_inverse(x: torch.Tensor) -> bool:
    from .engine import FUSED_OPS
    if _DN_INV == "0" or not FUSED_OPS or not x.is_cuda or not torch.version.hip and _DN_INV != "1":
        return False
    if _DN_INV == "1":
        return True
    i = x.device.index if x.device.index is not None else torch.cuda.current_device()
    if i not in _inv_arch:
        _inv_arch[i] = torch.cuda.get_device_properties(i).gcnArchName.startswith("gfx12")
    return _inv_arch[i]


_INV_BLOCK = 16


def _unit_lower_inverse(a: torch.Tensor) -> torch.Tensor:
    """(I + tril(a, -1))^-1 for a [..., c, c] (c a power of two), as solve_triangular with unitriangular=True
    (the diagonal and upper part of a are not read). Numerically a forward substitution: HF's row recurrence
    inside 16 x 16 diagonal blocks (all blocks at once), then blocks merged pairwise, 16 -> 32 -> .. -> c, by
    [[A, 0], [C, B]]^-1 = [[A^-1, 0], [-B^-1 C A^-1, B^-1]]. Its error stays at trsm's (spec/SPEC_37 §5)."""
    c = a.shape[-1]
    lead = a.shape[:-2]
    n = a.tril(-1)
    b0 = min(_INV_BLOCK, c)
    nb = c // b0
    # diagonal blocks [..., nb, b0, b0]: x = -N; row i += row i of x @ x[:i, :i] (HF's loop, rows below i unused)
    idx = torch.arange(nb, device=a.device)
    x = -n.unflatten(-2, (nb, b0)).unflatten(-1, (nb, b0))[..., idx, :, idx, :]       # [nb, ..., b0, b0]
    x = x.movedim(0, -3).clone()
    for i in range(1, b0):
        x[..., i, :i] = x[..., i, :i] + (x[..., i, :, None] * x[..., :, :i]).sum(-2)
    inv = x + torch.eye(b0, dtype=a.dtype, device=a.device)                           # [..., nb, b0, b0]
    s = b0
    while s < c:
        m = inv.shape[-3] // 2
        A, B = inv[..., 0::2, :, :], inv[..., 1::2, :, :]                               # [..., m, s, s]
        blocks = n.unflatten(-2, (c // (2 * s), 2 * s)).unflatten(-1, (c // (2 * s), 2 * s))
        j = torch.arange(m, device=a.device)
        C = blocks[..., j, :, j, :].movedim(0, -3)[..., s:, :s]                         # [..., m, s, s]
        low = -(B @ C @ A)
        top = torch.cat([A, torch.zeros_like(A)], -1)
        bot = torch.cat([low, B], -1)
        inv = torch.cat([top, bot], -2)                                                 # [..., m, 2s, 2s]
        s *= 2
    return inv.reshape(*lead, c, c)


def _solve_unit_lower(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """torch.linalg.solve_triangular(a, b, lower, unit diagonal), the call HF makes.

    ROCm 7.2 (torch 2.14.1+rocm7.2), two GPUs of different architectures (gfx1201 + gfx1100): after a trsm on
    one GPU, the next trsm on the other one leaves hipErrorNoBinaryForGpu (209) as HIP's last error, although
    its result is bit-identical to a clean run; the next PyTorch op then raises it ("no kernel image is
    available"). Clear exactly that code right here; any other error is left for PyTorch to report.
    Reproducer: tests/repro_rocm_trsm_mixed_arch.py."""
    global _HIP
    if _use_inverse(a) and a.shape[-1] & (a.shape[-1] - 1) == 0:
        return _unit_lower_inverse(a) @ b
    out = _TRSM(a, b, upper=False, unitriangular=True)
    if torch.version.hip and a.is_cuda:
        if _HIP is None:
            import ctypes
            from pathlib import Path
            lib = Path(torch.__file__).parent / "lib" / "libamdhip64.so"
            _HIP = ctypes.CDLL(str(lib) if lib.exists() else "libamdhip64.so")
        if _HIP.hipPeekAtLastError() == 209:
            _HIP.hipGetLastError()
    return out


def delta_rule_chunk(q, k, v, g, beta, state, chunk: int = 64):
    """Chunked gated delta rule (HF torch_chunk_gated_delta_rule, batch 1). q k [H, T, dk] (fp32, l2-normed,
    heads already repeated), v [H, T, dv], g beta [H, T]; state [H, dk, dv] fp32. Returns out [H, T, dv], state."""
    H, T, dk = k.shape
    dv = v.shape[-1]
    q = q * dk ** -0.5
    pad = (chunk - T % chunk) % chunk
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = (F.pad(x, (0, pad)) for x in (beta, g))
    n = (T + pad) // chunk
    v_beta = v * beta[..., None]
    k_beta = k * beta[..., None]
    q, k, k_beta, v_beta = (x.reshape(H, n, chunk, x.shape[-1]) for x in (q, k, k_beta, v_beta))
    g = g.reshape(H, n, chunk)
    upper = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).triu(1)
    cg = g.cumsum(-1)
    pair = (cg[..., :, None] - cg[..., None, :]).masked_fill(upper, float("-inf")).exp()
    ut = (k_beta @ k.transpose(-1, -2)) * pair
    intra = (q @ k.transpose(-1, -2)) * pair
    dk_beta = k_beta * cg.exp()[..., None]
    if _use_inverse(ut) and chunk & (chunk - 1) == 0:     # gfx12: one inverse for both systems (SPEC_37)
        inv = _unit_lower_inverse(ut)
        new_v, k_cum = inv @ v_beta, inv @ dk_beta
    else:
        new_v = _solve_unit_lower(ut, v_beta)
        k_cum = _solve_unit_lower(ut, dk_beta)
    S = state.to(new_v)
    out = torch.zeros_like(new_v)
    q = q * cg.exp()[..., None]
    k = k * (cg[..., -1:] - cg).exp()[..., None]
    cdec = cg[..., -1].exp()[..., None, None]
    for i in range(n):
        vn = new_v[:, i] - k_cum[:, i] @ S
        out[:, i] = q[:, i] @ S + intra[:, i] @ vn
        S = S * cdec[:, i] + k[:, i].transpose(-1, -2) @ vn
    return out.reshape(H, -1, dv)[:, :T], S


def delta_rule_step(q, k, v, g, beta, state):
    """One-token gated delta rule (HF torch_recurrent_gated_delta_rule). q k [H, 1, dk] (fp32, normed), v [H, 1, dv]."""
    q = q / (q.shape[-1] ** 0.5)
    S = state * g[:, 0].exp()[:, None, None]
    kt = k[:, 0]
    mem = (S * kt[..., None]).sum(-2)
    delta = (v[:, 0] - mem) * beta[:, 0, None]
    S = S + kt[..., None] * delta[:, None, :]
    out = (S * q[:, 0][..., None]).sum(-2)
    return out[:, None], S


class Rope35:
    """Partial RoPE on the first rot_dim dims (text-only M-RoPE: the three position grids coincide)."""

    def __init__(self, cfg: Config35, max_ctx: int, device):
        # inv_freq on the CPU, the table on the GPU: exactly how HF computes it (CPU and GPU cos/sin differ in the last bit)
        af = 1.0
        if cfg.rope_scaling is not None:        # YaRN
            from .model import yarn
            inv, af = yarn(cfg.rope_theta, cfg.rot_dim, cfg.rope_scaling, cfg.max_pos)
        else:
            inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.rot_dim, 2, dtype=torch.float) / cfg.rot_dim))
        fr = torch.arange(max_ctx, dtype=torch.float, device=device)[:, None] * inv.to(device)[None, :]
        c_, s_ = torch.cat([fr.cos(), fr.cos()], -1), torch.cat([fr.sin(), fr.sin()], -1)
        if af != 1.0:
            c_, s_ = c_ * af, s_ * af
        self.cos = c_.to(torch.bfloat16)
        self.sin = s_.to(torch.bfloat16)
        self.rd = cfg.rot_dim

    def apply(self, x: torch.Tensor, pos0: int) -> torch.Tensor:
        """x [heads, T, hd]"""
        T, rd = x.shape[1], self.rd
        cos, sin = self.cos[pos0: pos0 + T], self.sin[pos0: pos0 + T]
        xr, xp = x[..., :rd], x[..., rd:]
        h = rd // 2
        rot = torch.cat([-xr[..., h:], xr[..., :h]], -1)
        return torch.cat([xr * cos + rot * sin, xp], -1)


# ---------------------------------------------------------------------------------------------- layer
class Layer35:
    def __init__(self, cfg: Config35, i: int, w: dict, experts: list[tuple[QLinear, QLinear]], device: torch.device,
                 host_experts: bool):
        self.cfg, self.i, self.w, self.experts, self.device = cfg, i, w, experts, device
        self.kind = cfg.layer_types[i]
        self.host_experts = host_experts       # experts in pinned host memory: stage the picked ones per call
        self.stacked = None    # (zn4 | eh, gate_up parts, down parts): all experts stacked along N (grouped decode GEMV)
        self.host = None       # hostexperts.HostExperts: offloaded experts in host slots (SPEC_40)

    # ---- token mixers
    def attention(self, h, pos0, kv, rope):
        c, w = self.cfg, self.w
        T = h.shape[0]
        qg = w["q"](h).view(T, c.heads, 2 * c.head_dim)
        q, gate = qg[..., :c.head_dim], qg[..., c.head_dim:]
        gate = gate.reshape(T, -1)
        q = zc_rms_norm(q, w["q_norm"], c.eps).transpose(0, 1)
        k = zc_rms_norm(w["k"](h).view(T, c.kv_heads, c.head_dim), w["k_norm"], c.eps).transpose(0, 1)
        v = w["v"](h).view(T, c.kv_heads, c.head_dim).transpose(0, 1)
        q, k = rope.apply(q, pos0), rope.apply(k, pos0)
        kc, vc = kv
        kc[:, pos0: pos0 + T] = k
        vc[:, pos0: pos0 + T] = v
        L = pos0 + T
        from .engine import FUSED_OPS
        if FUSED_OPS and ops.decode_attention_ok(c.heads, c.kv_heads, T):     # spec/SPEC_44_decode_attention.md
            o = ops.decode_attention(q.contiguous(), kc, vc, pos0)
            return w["o"](o * torch.sigmoid(gate))
        if T == 1:
            o = F.scaled_dot_product_attention(q[None], kc[None, :, :L], vc[None, :, :L], enable_gqa=True)
        elif pos0 == 0:
            o = F.scaled_dot_product_attention(q[None], kc[None, :, :L], vc[None, :, :L], is_causal=True, enable_gqa=True)
        else:
            i = torch.arange(T, device=h.device)[:, None] + pos0
            j = torch.arange(L, device=h.device)[None, :]
            o = F.scaled_dot_product_attention(q[None], kc[None, :, :L], vc[None, :, :L], attn_mask=j <= i, enable_gqa=True)
        o = o[0].transpose(0, 1).reshape(T, c.heads * c.head_dim)
        return w["o"](o * torch.sigmoid(gate))

    def deltanet(self, h, st):
        """st = [conv_state [conv_dim, K-1] bf16, recurrent [Hv, dk, dv] fp32] (updated in place)."""
        c, w = self.cfg, self.w
        T = h.shape[0]
        qkv = w["qkv"](h).transpose(0, 1)                       # [conv_dim, T]
        z = w["z"](h).view(T, c.lv_heads, c.lv_dim)
        b = w["b"](h)
        a = w["a"](h)
        if T == 1 and dn_kernel.supported(c, h, w["conv"]) and st[0].is_contiguous():
            return self._out(dn_kernel.step(c, w, qkv.reshape(1, -1).contiguous(), z.reshape(1, -1).contiguous(),
                                            a.contiguous(), b.contiguous(), st))
        xin = torch.cat([st[0], qkv], -1)
        st[0] = xin[:, -(c.conv_k - 1):].contiguous()
        y = F.silu(F.conv1d(xin[None].to(w["conv"].dtype), w["conv"], None, groups=c.conv_dim)[0])
        y = y.to(h.dtype).transpose(0, 1)                     # [T, conv_dim]
        kd = c.lk_heads * c.lk_dim
        q, k, v = y[:, :kd], y[:, kd: 2 * kd], y[:, 2 * kd:]
        q = q.reshape(T, c.lk_heads, c.lk_dim)
        k = k.reshape(T, c.lk_heads, c.lk_dim)
        v = v.reshape(T, c.lv_heads, c.lv_dim)
        beta = b.sigmoid()
        g = -w["A_log"].float().exp() * F.softplus(a.float() + w["dt_bias"])
        rep = c.lv_heads // c.lk_heads
        if rep > 1:
            q = q.repeat_interleave(rep, dim=1)
            k = k.repeat_interleave(rep, dim=1)
        q, k, v, beta, g = (x.transpose(0, 1).float().contiguous() for x in (q, k, v, beta, g))
        q, k = l2norm(q), l2norm(k)
        if T == 1:
            out, st[1] = delta_rule_step(q, k, v, g, beta, st[1])
        else:
            out, st[1] = delta_rule_chunk(q, k, v, g, beta, st[1])
        out = out.transpose(0, 1).to(h.dtype)                  # [T, Hv, dv]
        out = gated_rms_norm(out.reshape(-1, c.lv_dim), z.reshape(-1, c.lv_dim), w["norm"], c.eps, c.gate_act)
        return self._out(out.reshape(T, -1))

    def _out(self, y):
        """out_proj of the [T, Hv * dv] DeltaNet output (V heads grouped by K head)."""
        c = self.cfg
        if c.out_vtiled:            # weights with tiled input columns: [g, j, d] -> [j, g, d]
            T = y.shape[0]
            y = y.view(T, c.lk_heads, c.lv_heads // c.lk_heads, c.lv_dim).transpose(1, 2).reshape(T, -1)
        return self.w["out"](y)

    # ---- MoE
    def _expert(self, e: int):
        if self.host is not None:
            return self.host.expert(e, self.device)
        gu, dn = self.experts[e]
        if self.host_experts:
            gu, dn = gu.to(self.device, non_blocking=True), dn.to(self.device, non_blocking=True)
        return gu, dn

    def moe(self, h):
        c, w = self.cfg, self.w
        top_v, top_i = route(h, w["router"], c.top_k)
        out = routed_experts(self, h, top_v, top_i, c.moe_inter, c.hidden)
        sh = w["s_down"](F.silu(w["s_gate"](h)) * w["s_up"](h))
        sh = torch.sigmoid(F.linear(h, w["s_gate_w"])) * sh
        return out + sh

    def forward(self, x, pos0, state, rope):
        c, w = self.cfg, self.w
        h = zc_rms_norm(x, w["in_norm"], c.eps)
        if self.kind == "full_attention":
            h = self.attention(h, pos0, state, rope)
        else:
            h = self.deltanet(h, state)
        x = x + h
        h = zc_rms_norm(x, w["post_norm"], c.eps)
        return x + self.moe(h)


def route(h: torch.Tensor, router: torch.Tensor, top_k: int, norm: bool = True, keep_f32: bool = False):
    """HF top-k router: fp32 softmax over the router logits, top-k, renormalised (norm), weights rounded to
    the activation dtype unless keep_f32 (Mixtral)."""
    logits = F.linear(h, router)
    probs = torch.softmax(logits, -1, dtype=torch.float)
    top_v, top_i = torch.topk(probs, top_k, -1)
    if norm:
        top_v = top_v / top_v.sum(-1, keepdim=True)
    return (top_v if keep_f32 else top_v.to(logits.dtype)), top_i


def routed_experts(self, h, top_v, top_i, inter: int, hidden: int):
    """sum_k top_v * expert_k(h), HF's eager expert loop order. `self` holds experts [(gate_up, down)],
    stacked, host, host_experts and device (Layer35 / moe.LayerMoE)."""
    out = torch.zeros_like(h)
    T = h.shape[0]
    if T == 1 and self.host is not None:
        # offloaded experts in host slots: the same grouped GEMV, reading them over PCIe or after one
        # transfer per picked expert (hostexperts.py); bit-identical to the loop below
        ids, perm = torch.sort(top_i[0])
        y = self.host.grouped(h, *self.host.prepare(ids, self.device), ops.silu_mul)
        out = ops.weighted_seq_sum(y, top_v[0, perm])
    elif T == 1 and self.stacked is not None:
        # one launch for the gate_up GEMVs of the k picked experts, one for their down GEMVs, no host sync.
        # Bit-identical to the loop below: ascending expert id, same kernels, bf16 sums in the same order.
        ids, perm = torch.sort(top_i[0])
        mod, gu_st, dn_st = self.stacked
        gu = mod.grouped_gemv(h, gu_st, ids, 2 * inter, hidden)             # [k, 2I]
        y = mod.grouped_gemv(ops.silu_mul(gu), dn_st, ids, hidden, inter)   # [k, H]
        out = ops.weighted_seq_sum(y, top_v[0, perm])
    elif self.stacked is not None and T <= GROUPED_MAX_T and _fused_max_m() != 0:
        # a few tokens (speculative verification, short prompts): every token's k experts through the grouped
        # GEMV with its own input row: each token gets what the T == 1 branch above gives it
        ids, perm = torch.sort(top_i, dim=1)
        k, flat = top_i.shape[1], ids.reshape(-1)
        mod, gu_st, dn_st = self.stacked
        gu = mod.grouped_gemv(h.repeat_interleave(k, 0), gu_st, flat, 2 * inter, hidden)
        y = mod.grouped_gemv(ops.silu_mul(gu), dn_st, flat, hidden, inter)
        out = ops.weighted_seq_sum(y, top_v.gather(1, perm).reshape(-1), rows=T)
    elif T == 1:
        order = sorted(zip(top_i[0].tolist(), range(top_i.shape[1])))
        for e, slot in order:
            gu, dn = self._expert(e)
            g_, u_ = gu(h).chunk(2, -1)
            y = dn(F.silu(g_) * u_) * top_v[:, slot, None]
            out.index_add_(0, torch.zeros(1, dtype=torch.long, device=h.device), y.to(out.dtype))
    else:
        flat = top_i.reshape(-1)
        hit = torch.unique(flat).tolist()
        for e in hit:
            slot, tok = torch.where(top_i.T == e)      # HF's row order (by top-k slot, then token)
            gu, dn = self._expert(e)
            x = h[tok]
            g_, u_ = gu(x).chunk(2, -1)
            y = dn(F.silu(g_) * u_) * top_v[tok, slot, None]
            out.index_add_(0, tok, y.to(out.dtype))
    return out


DENSE_LINEARS = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
                 "qkv": "linear_attn.in_proj_qkv", "z": "linear_attn.in_proj_z", "b": "linear_attn.in_proj_b",
                 "a": "linear_attn.in_proj_a", "out": "linear_attn.out_proj",
                 "s_gate": "mlp.shared_expert.gate_proj", "s_up": "mlp.shared_expert.up_proj",
                 "s_down": "mlp.shared_expert.down_proj"}
DENSE_RAW = {"in_norm": "input_layernorm.weight", "post_norm": "post_attention_layernorm.weight",
             "q_norm": "self_attn.q_norm.weight", "k_norm": "self_attn.k_norm.weight",
             "conv": "linear_attn.conv1d.weight", "A_log": "linear_attn.A_log", "dt_bias": "linear_attn.dt_bias",
             "norm": "linear_attn.norm.weight", "router": "mlp.gate.weight", "s_gate_w": "mlp.shared_expert_gate.weight"}
KEEP_DTYPE = {"A_log"}     # used in fp32 math (.float()); keep the checkpoint dtype


def expert_name(i: int, e: int, which: str) -> str:
    return f"model.layers.{i}.mlp.experts.{e}.{which}.weight"


# ---------------------------------------------------------------------------------------------- placement
def _sizes(cm: CompressedModel, cfg: Config35):
    t = cm.manifest["tensors"]
    dense, experts = [], []
    for i in range(cfg.layers):
        pre = f"model.layers.{i}."
        ex = f"model.layers.{i}.mlp.experts."
        experts.append(sum(v["nbytes"] for k, v in t.items() if k.startswith(ex)))
        dense.append(sum(v["nbytes"] for k, v in t.items() if k.startswith(pre) and ".ngram_embedding." not in k)
                     - experts[-1])
    nb = lambda n: t[n]["nbytes"] if n in t else 0
    mixer = sum(v["nbytes"] for k, v in t.items() if k.startswith("model.hyper_connection_mixer."))
    return dense, experts, nb("model.embed_tokens.weight"), nb("model.norm.weight") + nb("lm_head.weight") + mixer


def scratch_numel(cm: CompressedModel) -> int:
    """Largest compressed decoder-layer linear (decode-then-GEMM scratch for prefill); lm_head excluded."""
    return max([m["shape"][0] * m["shape"][1] for k, m in cm.manifest["tensors"].items()
                if m["fmt"] != "raw" and k.startswith("model.layers.")] or [0])


STAGE_RESERVE = 256 << 20     # transient copies of host experts on the compute GPU


def make_plan(cm: CompressedModel, gpus: list[GPUInfo], ctx: int, allow_offload: bool = True, cfg=None,
              seqs: int = 1) -> Plan:
    """Layer-wise placement for MoE models (Config35, or model.Config of Qwen3-MoE / Mixtral): a layer that
    does not fit keeps its dense part on the last GPU and its routed experts in pinned host memory.
    seqs: KV slots of a model.Config engine (spec/SPEC_48; Qwen3.5 / Qwen4 have one)."""
    if cfg is None:
        if is_qwen4(cm.config):
            from .qwen4 import Config4
            cfg = Config4.from_hf(cm.config)
        else:
            cfg = Config35.from_hf(cm.config)
    dense, experts, embed, head = _sizes(cm, cfg)
    if not gpus:
        return Plan(ctx, [], [], "", "", None, fits=False, message="no GPU selected")
    bad = [g for g in gpus if not g.supported]
    if bad:
        return Plan(ctx, [], [], "", "", None, fits=False,
                    message="; ".join(f"cuda:{g.index} {g.name} ({g.arch}): {g.note}" for g in bad))
    devs = [f"cuda:{g.index}" for g in gpus]
    cap = {f"cuda:{g.index}": g.usable for g in gpus}
    scratch = scratch_numel(cm) * 2
    head += head_decode_bytes(cm, scratch // 2)       # LZLLM_FUSED_MAX_M=0 only
    st = [cfg.layer_state_bytes(i, ctx) * seqs for i in range(cfg.layers)]

    def attempt(offload: bool) -> Plan:
        used = {d: WORKSPACE + scratch for d in devs}
        last = devs[-1]
        used[last] += head + (embed if cfg.tie else 0)
        embed_dev = last if cfg.tie else ("host" if offload else devs[0])
        if embed_dev == devs[0]:
            used[devs[0]] += embed
        if offload:
            used[last] += STAGE_RESERVE
        place, gi = [], 0
        for i in range(cfg.layers):
            need = dense[i] + experts[i] + st[i]
            while gi < len(devs) and used[devs[gi]] + need > cap[devs[gi]]:
                gi += 1
            if gi < len(devs):
                place.append(devs[gi]); used[devs[gi]] += need
            else:          # experts on host; dense part + state on the last GPU
                place.append("host"); used[last] += dense[i] + st[i]
                while used[last] > cap[last] and last in place:     # make room: push resident layers' experts out
                    j = len(place) - 1 - place[::-1].index(last)
                    place[j] = "host"; used[last] -= experts[j]
        hb = sum(e for e, d in zip(experts, place) if d == "host") + (embed if embed_dev == "host" else 0)
        p = Plan(ctx, [g.index for g in gpus], place, embed_dev, last, last if "host" in place else None, used, cap,
                 host_bytes=hb, weights_bytes=sum(dense) + sum(experts) + embed + head - head_decode_bytes(cm, scratch // 2),
                 kv_bytes=sum(st))
        p.fits = all(used[d] <= cap[d] for d in devs) and (offload or "host" not in place)
        return p

    p = attempt(False)
    if p.fits:
        p.message = "fits in VRAM"
        return p
    if not allow_offload:
        p.message = "does not fit in VRAM (enable host offload or reduce context)"
        return p
    p = attempt(True)
    n = p.layers.count("host")
    p.message = (f"routed experts of {n} layers in host memory ({p.host_bytes / 2**30:.1f} GiB; "
                 f"only the picked experts cross PCIe)" if p.fits else
                 "does not fit even with host offload (dense parts of offloaded layers must fit on the last GPU)")
    return p


# ---------------------------------------------------------------------------------------------- engine
class _Files:
    """Cached safetensors handles of a compressed model (tens of thousands of expert tensors).

    close() after every layer: while a handle stays open, the pages read through it plus about as much
    anonymous memory again stay resident after the tensors went to the GPU (measured on ROCm: ~1 GiB per
    2 GiB shard), so holding every shard open for the whole load needs host RAM ~ the model size."""

    def __init__(self, cm: CompressedModel):
        self.cm, self.h = cm, {}

    def parts(self, name: str) -> dict:
        meta = self.cm.manifest["tensors"][name]
        if "src" in meta:          # GGUF bytes referenced by the manifest (copies, not views of the mmap)
            from .gguf import load_src
            return load_src(meta)
        f = self.h.get(meta["file"])
        if f is None:
            f = self.h[meta["file"]] = safe_open(str(self.cm.path / meta["file"]), framework="pt")
        out = {p: f.get_tensor(f"{name}::{p}") for p in meta["parts"]}
        if meta.get("layout") == zn4.LAYOUT_TILED:
            out["_tiled"] = True
        elif meta["fmt"] == "zn4":
            out = zn4.tile(out, *meta["shape"])
        if meta["fmt"] == "raw":
            out = {"w": out["w"]}
        return out

    def close(self) -> None:
        self.h.clear()


GROUPED = os.environ.get("LZLLM_MOE_GROUPED", "1") != "0"     # 0: per-expert decode loop (A/B, debugging)
# up to this many tokens the stacked experts run as T x k grouped GEMVs (speculative verification, SPEC_46);
# 0: the per-expert loop for T > 1. Not on the HF parity path (LZLLM_FUSED_MAX_M=0).
GROUPED_MAX_T = int(os.environ.get("LZLLM_MOE_GROUPED_MAX_T", "16"))


def _fused_max_m() -> int:
    from .qlinear import FUSED_MAX_M
    return FUSED_MAX_M


def _expert_view(fmt: str, st: dict, e: int, n: int, k: int, rowbase: bool | None) -> QLinear:
    """Expert e of a stacked part dict, as a QLinear of views (no copy). Row offsets stay absolute, so the
    variable-length arrays (ZN4 ecol / eexp, EH bits) are the whole stacked arrays."""
    r = slice(e * n, (e + 1) * n)
    if fmt == "zn4":
        parts = {"sm": st["sm"][r], "nib": st["nib"][r], "rbase": st["rbase"][r],
                 "rowptr": st["rowptr"][e * n:(e + 1) * n + 1], "ecol": st["ecol"], "eexp": st["eexp"]}
        if st.get("_tiled"):
            parts["_tiled"] = True
    else:
        parts = {"sm": st["sm"][r], "bits": st["bits"], "rowstart": st["rowstart"][r], "slen": st["slen"][r],
                 "lim": st["lim"][e], "off": st["off"][e], "sym": st["sym"][e], "rbase": st["rbase"][r],
                 "_rowbase": rowbase}
        if "sbase" in st:
            parts["sbase"] = st["sbase"][r]
    return QLinear(fmt, (n, k), parts)


def can_stack(T: dict, names: list[tuple[str, str]]) -> bool:
    """Experts can be stacked for the grouped decode GEMV: one ZN4 / EH format for all, or GGUF k-quants with
    one format per projection (gate_up and down may differ, e.g. Q4_K / Q6_K in Q4_K_M files)."""
    gu = {T[g]["fmt"] for g, _ in names}
    dn = {T[d]["fmt"] for _, d in names}
    if len(gu | dn) == 1 and gu <= {"zn4", "eh"}:
        return True
    return kquant.GROUPED_ENABLED and len(gu) == 1 and len(dn) == 1 and gu | dn <= set(kquant.FMT_ID)


def _stack_experts(ex: list[tuple[QLinear, QLinear]], dev: str):
    """Stack every expert's gate_up / down (ZN4 or EH, on the CPU) into one matrix each (`zn4.concat` /
    `eh.concat`, exact) and move them to `dev`. Returns (module, gate_up parts, down parts) for the grouped
    decode GEMV and per-expert QLinears that are views into the stacked tensors (prefill, no extra memory)."""
    fmt = ex[0][0].fmt
    stacked, views = [], []
    if fmt in kquant.FMT_ID:                # GGUF k-quant blocks: plain row concatenation
        for which in (0, 1):
            qs = [pair[which] for pair in ex]
            n, k, fmt = qs[0].n, qs[0].k, qs[0].fmt     # gate_up and down may differ in format
            st = kquant.concat([{**q.parts, "_fmt": fmt} for q in qs])
            st["blk"] = st["blk"].to(dev)
            views.append([QLinear(fmt, (n, k), {"blk": st["blk"][e * n:(e + 1) * n]}) for e in range(len(qs))])
            stacked.append(st)
        return (kquant, *stacked), list(zip(*views))
    mod = zn4 if fmt == "zn4" else eh
    for which in (0, 1):
        qs = [pair[which] for pair in ex]
        n, k = qs[0].n, qs[0].k
        st = mod.concat([q.parts for q in qs])
        st = {key: (v.to(dev) if isinstance(v, torch.Tensor) else v) for key, v in st.items()}
        views.append([_expert_view(fmt, st, e, n, k, q.parts.get("_rowbase")) for e, q in enumerate(qs)])
        stacked.append(st)
    return (mod, *stacked), list(zip(*views))


def _pin_into(qs: list[QLinear]) -> None:
    """Move the parts of many small host QLinears into one pinned buffer (no per-tensor pinned rounding)."""
    ALIGN = 256
    sizes = [(t.numel() * t.element_size() + ALIGN - 1) // ALIGN * ALIGN
             for q in qs for k, t in q.parts.items() if not k.startswith("_")]
    buf = gpu.pinned(sum(sizes))
    off = 0
    for q in qs:
        for k, t in list(q.parts.items()):
            if k.startswith("_"):
                continue
            nb = t.numel() * t.element_size()
            dst = buf[off: off + nb].view(t.dtype).view(t.shape)
            dst.copy_(t)
            q.parts[k] = dst
            off += (nb + ALIGN - 1) // ALIGN * ALIGN


class Engine35(Engine):
    """Engine for Qwen3.5-MoE (same public interface: prefill / step / generate_ids / reset).
    Qwen4-MoE (qwen4.Engine4) overrides CFG / LAYER and the _extra / _new_state / _load_tail hooks."""
    SPEC = False        # the linear-attention state does not roll back (speculative decoding: spec/SPEC_46 §1)
    SLOTS = False       # one linear-attention state: one sequence at a time (spec/SPEC_48 §0)

    CFG = Config35
    LAYER = Layer35

    def _extra(self, i: int, pre: str, run: str, linear, raw) -> dict:
        return {}

    def _new_state(self, i: int, run: str):
        if self.cfg.layer_types[i] == "full_attention":
            shape = (self.cfg.kv_heads, self.plan.ctx, self.cfg.head_dim)
            return (torch.zeros(shape, dtype=torch.bfloat16, device=run),
                    torch.zeros(shape, dtype=torch.bfloat16, device=run))
        return [None, None]

    def _load_tail(self, linear, raw) -> None:
        pass

    def __init__(self, cm: CompressedModel, plan: Plan, cb=None):
        gpu.init()
        self.cm, self.plan = cm, plan
        self.cfg = cfg = self.CFG.from_hf(cm.config)
        if not plan.fits:
            raise RuntimeError(plan.message)
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(str(cm.path))
        self.eos = self._eos_ids()
        T = cm.manifest["tensors"]
        files = _Files(cm)
        total, step = cfg.layers + 2, 0

        def report(msg):
            nonlocal step
            step += 1
            if cb: cb(step, total, msg)

        def linear(name: str, dev: str) -> QLinear:
            meta = T[name]
            parts = files.parts(name)
            if meta["fmt"] == "raw":
                parts = {"w": _bf16(parts["w"])}
            q = QLinear(meta["fmt"], tuple(meta["shape"]), parts)
            return q if dev == "cpu" else q.to(dev)

        def raw(name: str, dev: str, keep: bool = False) -> torch.Tensor:
            t = files.parts(name)["w"]
            return (t if keep else _bf16(t)).to(dev)

        self.embed_dev = plan.embed
        self.embed = load_embedding(T["model.embed_tokens.weight"], files.parts("model.embed_tokens.weight"),
                                    "cpu" if plan.embed == "host" else plan.embed)
        report("embeddings")
        self.head_dev = torch.device(plan.head)
        self.final_norm = raw("model.norm.weight", plan.head) if "model.norm.weight" in T else None
        if "lm_head.weight" in T and not cfg.tie:
            self.lm_head = linear("lm_head.weight", plan.head)
        else:
            self.lm_head = self.embed.to(plan.head).as_linear()
        self.layers: list[Layer35] = []
        self.layer_dev: list[torch.device] = []
        self.state: list = []
        for i, dev in enumerate(plan.layers):
            pre = f"model.layers.{i}."
            host = dev == "host"
            run = plan.compute_host if host else dev
            w = {k: linear(pre + s + ".weight", run) for k, s in DENSE_LINEARS.items() if pre + s + ".weight" in T}
            w.update({k: raw(pre + s, run, k in KEEP_DTYPE) for k, s in DENSE_RAW.items() if pre + s in T})
            w.update(self._extra(i, pre, run, linear, raw))
            names = [(expert_name(i, e, "gate_up_proj"), expert_name(i, e, "down_proj")) for e in range(cfg.experts)]
            stack = GROUPED and not host and can_stack(T, names)
            ex = [(linear(g, "cpu" if host or stack else run), linear(d, "cpu" if host or stack else run))
                  for g, d in names]
            stacked = he = None
            if host and hostexperts.eligible(ex):
                he, ex = hostexperts.HostExperts(ex), []
            elif host:
                _pin_into([q for pair in ex for q in pair])
            elif stack:
                stacked, ex = _stack_experts(ex, run)
            self.layers.append(self.LAYER(cfg, i, w, ex, torch.device(run), host))
            self.layers[-1].stacked = stacked
            self.layers[-1].host = he
            self.layer_dev.append(torch.device(run))
            self.state.append(self._new_state(i, run))
            files.close()
            report(f"layer {i} -> {dev}")
        self._load_tail(linear, raw)
        self.ropes = {d: Rope35(cfg, plan.ctx, d) for d in set(self.layer_dev)}
        for d in set(self.layer_dev) | {self.head_dev}:
            Scratch.reserve(d, scratch_numel(cm))
        self.tokens: list[int] = []
        self.state_len = 0              # tokens absorbed by the linear-attention states
        self.use_graphs = False
        self.host_layers = [i for i, d in enumerate(plan.layers) if d == "host"]
        self.host_mode = hostexperts.choose(self.layers, ops.silu_mul)
        self._reset_state()
        report("ready")

    def _reset_state(self) -> None:
        c = self.cfg
        for i, s in enumerate(self.state):
            if isinstance(s, list):
                d = self.layer_dev[i]
                s[0] = torch.zeros(c.conv_dim, c.conv_k - 1, dtype=torch.bfloat16, device=d)
                s[1] = torch.zeros(c.lv_heads, c.lk_dim, c.lv_dim, dtype=torch.float32, device=d)
        self.state_len = 0

    def reset(self) -> None:
        self.tokens = []
        self._reset_state()

    def seek(self, pos: int) -> None:
        self.state_len = pos        # bench only: the fixed-size state's contents do not affect speed

    @torch.inference_mode()
    def forward(self, ids: list[int], pos0: int) -> torch.Tensor:
        if pos0 == 0:
            self._reset_state()
        elif pos0 != self.state_len:
            raise RuntimeError(f"linear-attention state holds {self.state_len} tokens, asked to continue at {pos0}")
        idx = torch.tensor(ids, dtype=torch.long, device=self.embed.device)
        x = self.embed(idx)
        for i, layer in enumerate(self.layers):
            d = self.layer_dev[i]
            if x.device != d:
                x = gpu.move(x, d)
            x = layer.forward(x, pos0, self.state[i], self.ropes[d])
        self.state_len = pos0 + len(ids)
        x = zc_rms_norm(gpu.move(x[-1:], self.head_dev), self.final_norm, self.cfg.eps)
        return self.lm_head(x).float()[0]

    def resume_at(self, n: int) -> int:
        return n if n == self.state_len else 0      # the state cannot be rolled back: recompute the prefix

    def prefill(self, ids: list[int], pos0: int) -> torch.Tensor:
        if pos0 and pos0 != self.state_len:        # the state cannot be rolled back to pos0: recompute the prefix
            ids, pos0 = self.tokens[:pos0] + list(ids), 0
        return super().prefill(ids, pos0)

    def hidden_after(self, ids: list[int], upto: int) -> list[torch.Tensor]:
        """Debug/parity: hidden states after embedding and after each of the first `upto` layers (from pos 0)."""
        self._reset_state()
        x = self.embed(torch.tensor(ids, device=self.embed.device))
        out = [x]
        with torch.inference_mode():
            for i, layer in enumerate(self.layers[:upto]):
                d = self.layer_dev[i]
                x = layer.forward(gpu.move(x, d), 0, self.state[i], self.ropes[d])
                out.append(x)
        self._reset_state()
        return out

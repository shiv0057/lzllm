"""Qwen3-MoE and Mixtral: Qwen3 / Llama attention (lzllm.model.Layer) with routed experts instead of the MLP.

The experts reuse the Qwen3.5-MoE machinery (lzllm.qwen35): each expert is stored as one gate|up matrix
`model.layers.<i>.mlp.experts.<e>.gate_up_proj.weight` [2I, H] plus `down_proj` [H, I] (compress merges the
checkpoint's gate_proj / up_proj, Mixtral w1 / w3, by concatenating rows: exact), decode runs the grouped
GEMV over the stacked experts, and a layer that does not fit in VRAM keeps its routed experts in pinned host
memory (only the picked experts cross PCIe).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import gpu, hostexperts
from .kernels import kquant, ops
from .engine import Engine, _bf16
from .model import LAYER_KEYS, MOE, NORM_KEYS, Config, Layer, Rope, rms_norm, rms_norm_f32w
from .placement import Plan
from .qlinear import QLinear, Scratch, load_embedding
from .qwen35 import (GROUPED, GROUPED_MAX_T, _Files, can_stack, _pin_into, _stack_experts, expert_name, route,
                     routed_experts, scratch_numel)
from .store import CompressedModel

ATTN = ("q", "k", "v", "o")


def is_moe(c: dict) -> bool:
    return (c.get("architectures") or ["?"])[0] in MOE


def source_rename(name: str) -> str:
    """Mixtral's `block_sparse_moe` is the `mlp` of the other MoE models."""
    return name.replace(".block_sparse_moe.", ".mlp.")


EXPERT_ROLE = {"gate_proj": "gate", "w1": "gate", "up_proj": "up", "w3": "up", "down_proj": "down", "w2": "down"}


def route_glm(h: torch.Tensor, router: torch.Tensor, bias: torch.Tensor, c: Config):
    """HF Glm4MoeTopkRouter: fp32 logits, sigmoid, choice by sigmoid + correction bias within the best
    `topk_group` groups (group score: sum of its 2 best), weights = sigmoid of the chosen, normalised, *
    routed_scaling_factor; fp32 weights."""
    scores = F.linear(h.float(), router).sigmoid()
    choice = scores + bias
    T, E = choice.shape
    if c.n_group > 1:
        gs = choice.view(T, c.n_group, E // c.n_group).topk(2, dim=-1)[0].sum(-1)
        gi = torch.topk(gs, k=c.topk_group, dim=-1, sorted=False)[1]
        gm = torch.zeros_like(gs).scatter_(1, gi, 1)
        keep = gm.unsqueeze(-1).expand(-1, c.n_group, E // c.n_group).reshape(T, E)
        choice = choice.masked_fill(~keep.bool(), float("-inf"))
    top_i = torch.topk(choice, k=c.top_k, dim=-1, sorted=False)[1]
    top_v = scores.gather(1, top_i)
    if c.norm_topk:
        top_v = top_v / (top_v.sum(-1, keepdim=True) + 1e-20)
    return top_v * c.routed_scale, top_i


class LayerMoE(Layer):
    def __init__(self, cfg: Config, w: dict, index: int, experts: list[tuple[QLinear, QLinear]],
                 device: torch.device, host_experts: bool):
        from .engine import FUSED_OPS
        super().__init__(cfg, w, fused=FUSED_OPS, index=index)     # fused attention (model.FUSED_MOE)
        self.experts, self.device, self.host_experts = experts, device, host_experts
        self.index = index
        self.stacked = None
        self.host = None       # hostexperts.HostExperts: offloaded experts in host slots (SPEC_40)

    def _expert(self, e: int):
        if self.host is not None:
            return self.host.expert(e, self.device)
        gu, dn = self.experts[e]
        if self.host_experts:
            gu, dn = gu.to(self.device, non_blocking=True), dn.to(self.device, non_blocking=True)
        return gu, dn

    def mlp_fused(self, h: torch.Tensor, w: dict) -> torch.Tensor:
        return self.mlp(h, w)

    def mlp(self, h: torch.Tensor, w: dict) -> torch.Tensor:
        c = self.cfg
        if c.gptoss:
            return self.mlp_gptoss(h, w)
        if c.glm:
            if self.index < c.first_dense:
                return super().mlp(h, w)
            top_v, top_i = route_glm(h, w["router"], w["router_b"], c)
            out = routed_experts(self, h, top_v, top_i, c.inter, c.hidden)
            return out + super().mlp(h, w)              # shared expert (gate / up / down)
        top_v, top_i = route(h, w["router"], c.top_k, norm=c.norm_topk, keep_f32=c.route_f32)
        return routed_experts(self, h, top_v, top_i, c.inter, c.hidden)


    def mlp_gptoss(self, h: torch.Tensor, w: dict) -> torch.Tensor:
        """gpt-oss router + experts in HF's order and dtypes (GptOssTopKRouter, GptOssExperts eager loop):
        softmax over the top-k router logits (BF16); per hit expert in ascending id, x W^T then + b (gate_up rows
        are gate first, see compress._MxSrc), clamped SwiGLU, down, + b, times the routing weight, index_add."""
        c = self.cfg
        logits = F.linear(h, w["router"], w["router_b"])
        top_v, top_i = torch.topk(logits, c.top_k, dim=-1)
        scores = F.softmax(top_v, dim=1, dtype=top_v.dtype)
        I = (self.host.n[0] if self.host is not None else self.experts[0][0].n) // 2
        from .qlinear import FUSED_MAX_M
        T = h.shape[0]
        if FUSED_MAX_M != 0 and ((T == 1 and (self.stacked is not None or self.host is not None))
                                 or (1 < T <= GROUPED_MAX_T and self.stacked is not None)):
            # decode: one grouped GEMV for the k gate_up, one for the k down (ascending expert id, no host sync);
            # the same kernels, bias adds and combine order as the loop below. T > 1 (speculative verification):
            # the T x k (token, expert) pairs, each token's input row, so each token gets what T == 1 gives it
            ids, perm = torch.sort(top_i, dim=1)
            w_k = scores.gather(1, perm).reshape(-1)
            if T > 1:
                h = h.repeat_interleave(c.top_k, 0)
            ids = ids.reshape(-1)
            if self.host is not None:           # offloaded: slotted grouped GEMV (hostexperts.py)
                gp, dp, gi, slot = self.host.prepare(ids, self.device)
                m0, m1 = (hostexperts._MOD[f] for f in self.host.fmt)
                gg = lambda which, x, n, k: (m0 if which == 0 else m1).grouped_gemv(x, gp if which == 0 else dp,
                                                                                    gi, n, k, slot=slot)
            else:
                mod, gu_st, dn_st = self.stacked
                gg = lambda which, x, n, k: mod.grouped_gemv(x, gu_st if which == 0 else dn_st, ids, n, k)
            bg, bd = self.ex_bias_st
            if self.fused:      # bias adds, activation and combine in two kernels (same rounding steps)
                z = ops.gptoss_glu(gg(0, h, 2 * I, c.hidden), bg, ids, c.swiglu_alpha, c.swiglu_limit)
                return ops.weighted_seq_sum(gg(1, z, c.hidden, I), w_k, bd, ids, rows=T)
            y = gg(0, h, 2 * I, c.hidden) + bg[ids]
            gate = y[:, :I].clamp(max=c.swiglu_limit)
            up = y[:, I:].clamp(min=-c.swiglu_limit, max=c.swiglu_limit)
            z = (up + 1) * (gate * torch.sigmoid(gate * c.swiglu_alpha))
            y = gg(1, z, c.hidden, I) + bd[ids]
            return ops.weighted_seq_sum(y, w_k, rows=T)
        out = torch.zeros_like(h)
        if h.shape[0] == 1:
            order = sorted(zip(top_i[0].tolist(), range(c.top_k)))
            hits = [(e, torch.zeros(1, dtype=torch.long, device=h.device), slot) for e, slot in order]
        else:
            hits = []
            for e in torch.unique(top_i.reshape(-1)).tolist():
                slot, tok = torch.where(top_i.T == e)          # HF: by top-k slot, then token
                hits.append((e, tok, slot))
        from .qlinear import FUSED_MAX_M
        # HF parity path (LZLLM_FUSED_MAX_M=0): HF multiplies x @ W with W stored [K, N]; the same layout gives
        # the same BLAS kernel (F.linear on [N, K] rounds differently on gfx1100)
        # (gate_up also in HF's interleaved column order: on gfx1100 the column order changes the rounding)
        mm = (lambda q, x: x @ q.dense().T.contiguous()) if FUSED_MAX_M == 0 else (lambda q, x: q(x))

        def mm_gu(q, x):
            if FUSED_MAX_M != 0:
                return q(x)
            wt = q.dense().T                                    # [K, 2I], gate | up
            wi = torch.stack([wt[:, :I], wt[:, I:]], -1).reshape(wt.shape[0], -1).contiguous()
            y = x @ wi
            return torch.cat([y[:, 0::2], y[:, 1::2]], -1)
        for e, tok, slot in hits:
            gu, dn = self._expert(e)
            bg, bd = self.ex_bias[e]
            x = h[tok]
            y = mm_gu(gu, x) + bg
            gate = y[:, :I].clamp(max=c.swiglu_limit)
            up = y[:, I:].clamp(min=-c.swiglu_limit, max=c.swiglu_limit)
            z = (up + 1) * (gate * torch.sigmoid(gate * c.swiglu_alpha))
            y = mm(dn, z) + bd
            wt = scores[tok, slot, None] if isinstance(slot, torch.Tensor) else scores[:, slot, None]
            out.index_add_(0, tok, (y * wt).to(out.dtype))
        return out


class EngineMoE(Engine):
    """Same public interface as Engine (prefill / step / generate_ids / reset)."""

    def __init__(self, cm: CompressedModel, plan: Plan, cb=None):
        gpu.init()
        self.cm, self.plan = cm, plan
        self.cfg = cfg = Config.from_hf(cm.config)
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
            meta = T[name + ".weight"]
            parts = files.parts(name + ".weight")
            if meta["fmt"] == "raw":
                parts = {"w": _bf16(parts["w"])}
            bias = _bf16(files.parts(name + ".bias")["w"]) if name + ".bias" in T else None
            q = QLinear(meta["fmt"], tuple(meta["shape"]), parts, bias)
            return q if dev == "cpu" else q.to(dev)

        def raw(name: str, dev: str) -> torch.Tensor:
            return _bf16(files.parts(name)["w"]).to(dev)

        self.embed_dev = plan.embed
        self.embed = load_embedding(T["model.embed_tokens.weight"], files.parts("model.embed_tokens.weight"),
                                    "cpu" if plan.embed == "host" else plan.embed)
        report("embeddings")
        self.head_dev = torch.device(plan.head)
        self.final_norm = raw("model.norm.weight", plan.head)
        if "lm_head.weight" in T and not cfg.tie:
            self.lm_head = linear("lm_head", plan.head)
        else:
            self.lm_head = self.embed.to(plan.head).as_linear()
        self.layers: list[LayerMoE] = []
        self.layer_dev: list[torch.device] = []
        self.kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        from .engine import FUSED_OPS
        from .model import fusable
        fuse_qkv = FUSED_OPS and fusable(cfg)          # the layers take Layer.forward_fused / forward_gptoss_fused
        for i, dev in enumerate(plan.layers):
            pre = f"model.layers.{i}."
            host = dev == "host"
            run = plan.compute_host if host else dev
            w = {k: linear(pre + LAYER_KEYS[k], "cpu" if fuse_qkv else run) for k in ATTN}
            if fuse_qkv:            # q|k|v merged on the host (one GEMV in forward_fused), then moved
                mg = QLinear.merge([w["q"], w["k"], w["v"]])
                if mg is not None:
                    w["qkv"] = mg.to(run)
                    del w["q"], w["k"], w["v"]
                w = {k: (q.to(run) if isinstance(q, QLinear) and q.device.type == "cpu" else q) for k, q in w.items()}
            moe_layer = not (cfg.glm and i < cfg.first_dense)
            if cfg.glm:             # dense MLP (first layers) or the shared expert, as Layer.mlp's gate / up / down
                mp = "mlp." if not moe_layer else "mlp.shared_experts."
                w.update({k: linear(pre + mp + k + "_proj", run) for k in ("gate", "up", "down")})
            w.update({k: raw(pre + s, run) for k, s in NORM_KEYS.items() if pre + s in T})
            if cfg.gptoss:
                w["router"] = raw(pre + "mlp.router.weight", run)
                w["router_b"] = raw(pre + "mlp.router.bias", run)
                w["sinks"] = raw(pre + "self_attn.sinks", run)
            elif cfg.glm:
                if moe_layer:       # HF keeps the router and its correction bias in fp32
                    w["router"] = files.parts(pre + "mlp.gate.weight")["w"].to(run).float()
                    w["router_b"] = files.parts(pre + "mlp.gate.e_score_correction_bias")["w"].to(run).float()
            else:
                w["router"] = raw(pre + "mlp.gate.weight", run)
            names = [(expert_name(i, e, "gate_up_proj"), expert_name(i, e, "down_proj"))
                     for e in range(cfg.experts if moe_layer else 0)]
            stack = GROUPED and not host and bool(names) and can_stack(T, names)
            ex = [(linear(g[:-7], "cpu" if host or stack else run), linear(d[:-7], "cpu" if host or stack else run))
                  for g, d in names]
            ex_bias = None
            if cfg.gptoss:          # expert biases are added on their own (HF: x @ W + b, not addmm)
                ex_bias = [(g.bias.to(run), d.bias.to(run)) for g, d in ex]
                for g, d in ex:
                    g.bias = d.bias = None
            stacked = he = None
            if host and hostexperts.eligible(ex):
                he, ex = hostexperts.HostExperts(ex), []
            elif host:
                _pin_into([q for pair in ex for q in pair])
            elif stack:
                stacked, ex = _stack_experts(ex, run)
            self.layers.append(LayerMoE(cfg, w, i, ex, torch.device(run), host))
            self.layers[-1].stacked = stacked
            self.layers[-1].host = he
            self.layers[-1].ex_bias = ex_bias
            if ex_bias is not None:
                self.layers[-1].ex_bias_st = (torch.stack([b for b, _ in ex_bias]), torch.stack([b for _, b in ex_bias]))
            self.layer_dev.append(torch.device(run))
            shape = (cfg.kv_heads, plan.ctx, cfg.head_dim)
            self.kv.append((torch.zeros(shape, dtype=torch.bfloat16, device=run),
                            torch.zeros(shape, dtype=torch.bfloat16, device=run)))
            files.close()
            report(f"layer {i} -> {dev}")
        self.ropes = {d: Rope(cfg, plan.ctx, d) for d in set(self.layer_dev)}
        for d in set(self.layer_dev) | {self.head_dev}:
            Scratch.reserve(d, scratch_numel(cm))
        self.tokens: list[int] = []
        self.use_graphs = False
        self.stager = None
        self.host_layers = [i for i, d in enumerate(plan.layers) if d == "host"]
        self.host_mode = hostexperts.choose(self.layers, ops.silu_mul)
        report("ready")

    @torch.inference_mode()
    def hidden_after(self, ids: list[int], upto: int) -> list[torch.Tensor]:
        """Debug/parity: hidden states after embedding and after each of the first `upto` layers (from pos 0)."""
        x = self.embed(torch.tensor(ids, dtype=torch.long, device=self.embed.device))
        out = [x]
        for i, layer in enumerate(self.layers[:upto]):
            d = self.layer_dev[i]
            x = layer.forward(gpu.move(x, d), 0, self.kv[i], self.ropes[d])
            out.append(x)
        return out

    @torch.inference_mode()
    def forward(self, ids: list[int], pos0: int, last: int = 1) -> torch.Tensor:
        idx = torch.tensor(ids, dtype=torch.long, device=self.embed.device)
        x = self.embed(idx)
        for i, layer in enumerate(self.layers):
            d = self.layer_dev[i]
            if x.device != d:
                x = gpu.move(x, d)
            x = layer.forward(x, pos0, self.kv[i], self.ropes[d])
        norm = rms_norm_f32w if self.cfg.gptoss else rms_norm
        x = norm(gpu.move(x[-last:], self.head_dev), self.final_norm, self.cfg.eps)
        y = self.lm_head(x).float()
        return y[0] if last == 1 else y

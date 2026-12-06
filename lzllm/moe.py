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

from . import gpu
from .kernels import kquant
from .engine import Engine, _bf16
from .model import LAYER_KEYS, MOE, NORM_KEYS, Config, Layer, Rope, rms_norm
from .placement import Plan
from .qlinear import QLinear, Scratch, load_embedding
from .qwen35 import (GROUPED, _Files, _pin_into, _stack_experts, expert_name, route, routed_experts,
                     scratch_numel)
from .store import CompressedModel

ATTN = ("q", "k", "v", "o")


def is_moe(c: dict) -> bool:
    return (c.get("architectures") or ["?"])[0] in MOE


def source_rename(name: str) -> str:
    """Mixtral's `block_sparse_moe` is the `mlp` of the other MoE models."""
    return name.replace(".block_sparse_moe.", ".mlp.")


EXPERT_ROLE = {"gate_proj": "gate", "w1": "gate", "up_proj": "up", "w3": "up", "down_proj": "down", "w2": "down"}


class LayerMoE(Layer):
    def __init__(self, cfg: Config, w: dict, index: int, experts: list[tuple[QLinear, QLinear]],
                 device: torch.device, host_experts: bool):
        super().__init__(cfg, w, fused=False, index=index)
        self.experts, self.device, self.host_experts = experts, device, host_experts
        self.stacked = None

    def _expert(self, e: int):
        gu, dn = self.experts[e]
        if self.host_experts:
            gu, dn = gu.to(self.device, non_blocking=True), dn.to(self.device, non_blocking=True)
        return gu, dn

    def mlp(self, h: torch.Tensor, w: dict) -> torch.Tensor:
        c = self.cfg
        top_v, top_i = route(h, w["router"], c.top_k, norm=c.norm_topk, keep_f32=c.route_f32)
        return routed_experts(self, h, top_v, top_i, c.inter, c.hidden)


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
        for i, dev in enumerate(plan.layers):
            pre = f"model.layers.{i}."
            host = dev == "host"
            run = plan.compute_host if host else dev
            w = {k: linear(pre + LAYER_KEYS[k], run) for k in ATTN}
            w.update({k: raw(pre + s, run) for k, s in NORM_KEYS.items() if pre + s in T})
            w["router"] = raw(pre + "mlp.gate.weight", run)
            names = [(expert_name(i, e, "gate_up_proj"), expert_name(i, e, "down_proj")) for e in range(cfg.experts)]
            fmts = {T[n]["fmt"] for pair in names for n in pair}
            stack = GROUPED and not host and len(fmts) == 1 and (fmts <= {"zn4", "eh"} or (fmts <= set(kquant.FMT_ID)
                                                                     and kquant.GROUPED_ENABLED))
            ex = [(linear(g[:-7], "cpu" if host or stack else run), linear(d[:-7], "cpu" if host or stack else run))
                  for g, d in names]
            stacked = None
            if host:
                _pin_into([q for pair in ex for q in pair])
            elif stack:
                stacked, ex = _stack_experts(ex, run)
            self.layers.append(LayerMoE(cfg, w, i, ex, torch.device(run), host))
            self.layers[-1].stacked = stacked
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
        report("ready")

    @torch.inference_mode()
    def forward(self, ids: list[int], pos0: int) -> torch.Tensor:
        idx = torch.tensor(ids, dtype=torch.long, device=self.embed.device)
        x = self.embed(idx)
        for i, layer in enumerate(self.layers):
            d = self.layer_dev[i]
            if x.device != d:
                x = gpu.move(x, d)
            x = layer.forward(x, pos0, self.kv[i], self.ropes[d])
        x = rms_norm(gpu.move(x[-1:], self.head_dev), self.final_norm, self.cfg.eps)
        return self.lm_head(x).float()[0]

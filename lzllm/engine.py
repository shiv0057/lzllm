"""Load a compressed model according to a Plan and run chat generation (batch 1)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Iterator

import torch

from . import gpu
from .model import LAYER_KEYS, NORM_KEYS, OPTIONAL_KEYS, Config, Layer, Rope, embed_scale, final_norm, logits_out, rms_norm
from .placement import Plan
from .kernels import zn4
from .qlinear import QLinear, Scratch, load_embedding
from .store import CompressedModel


FUSED_OPS = __import__("os").environ.get("LZLLM_FUSED_OPS", "1") != "0"   # merged qkv/gateup + Triton norm/rope kernels
BATCH = __import__("os").environ.get("LZLLM_BATCH", "1") != "0"       # batched decode over KV slots (SPEC_48)


MERGE_GROUPS = {"qkv": ("q", "k", "v"), "gateup": ("gate", "up")}


def _bf16(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.bfloat16 else t.to(torch.bfloat16)


class Stager:
    """Staging slots on a GPU that runs host-offloaded layers: two (double buffering) when one GPU runs them
    all, one each when two GPUs take turns (the other GPU's copy overlaps; spec/SPEC_22_dual_pcie_offload.md)."""
    ALIGN = 256

    def __init__(self, device: torch.device, slot_bytes: int, layers: list[int], nslots: int = 2):
        self.device = device
        self.order = {j: n for n, j in enumerate(layers)}      # the offloaded layers this GPU runs, in order
        self.layers = layers
        self.slots = [torch.empty(slot_bytes, dtype=torch.uint8, device=device) for _ in range(nslots)]
        self.copy_stream = torch.cuda.Stream(device)
        self.ready = [None] * nslots    # event: copy into slot finished
        self.free = [None] * nslots     # event: compute that used slot finished
        self.owner = [None] * nslots    # layer index currently in slot

    def _views(self, slot: int, w: dict) -> dict:
        buf, off, out = self.slots[slot], 0, {}
        for key, v in w.items():
            if isinstance(v, QLinear):
                parts = {}
                for pn, t in v.parts.items():
                    if pn.startswith("_"): continue
                    nb = t.numel() * t.element_size()
                    parts[pn] = (buf[off: off + nb].view(t.dtype).view(t.shape), t)
                    off += (nb + self.ALIGN - 1) // self.ALIGN * self.ALIGN
                bias = v.bias
                out[key] = (v, parts, bias)
            else:
                out[key] = v
        return out

    def prefetch(self, layer_idx: int, w_host: dict) -> int:
        slot = self.order[layer_idx] % len(self.slots)
        if self.owner[slot] == layer_idx:
            return slot
        with torch.cuda.stream(self.copy_stream):
            if self.free[slot] is not None:
                self.copy_stream.wait_event(self.free[slot])
            views = self._views(slot, w_host)
            staged = {}
            for key, v in views.items():
                if isinstance(v, tuple):
                    q, parts, bias = v
                    for dst, src in parts.values():
                        dst.copy_(src, non_blocking=True)
                    sp = {pn: d for pn, (d, _) in parts.items()}
                    sp.update({pn: f for pn, f in q.parts.items() if pn.startswith("_")})
                    staged[key] = QLinear(q.fmt, (q.n, q.k), sp, bias)
                else:
                    staged[key] = v
            ev = torch.cuda.Event(); ev.record(self.copy_stream)
        self.ready[slot] = ev
        self.owner[slot] = layer_idx
        self._staged = getattr(self, "_staged", {})
        self._staged[slot] = staged
        return slot

    def acquire(self, layer_idx: int, w_host: dict) -> tuple[int, dict]:
        slot = self.prefetch(layer_idx, w_host)
        torch.cuda.current_stream(self.device).wait_event(self.ready[slot])
        return slot, self._staged[slot]

    def release(self, slot: int) -> None:
        ev = torch.cuda.Event(); ev.record(torch.cuda.current_stream(self.device))
        self.free[slot] = ev


@dataclass
class GenParams:
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40


@dataclass
class GenStats:
    prompt_tokens: int = 0
    new_tokens: int = 0
    prefill_s: float = 0.0
    decode_s: float = 0.0
    reason: str = ""
    spec_drafted: int = 0           # speculative decoding (spec/SPEC_46): drafted / accepted tokens
    spec_accepted: int = 0

    @property
    def prefill_tps(self) -> float:
        return self.prompt_tokens / self.prefill_s if self.prefill_s else 0.0

    @property
    def decode_tps(self) -> float:
        return self.new_tokens / self.decode_s if self.decode_s else 0.0


def logprobs_of(rows: torch.Tensor, toks: list[int], top: int) -> list[tuple[float, list[tuple[int, float]]]]:
    """Raw log-probabilities (log_softmax of the logits, before temperature / top-k / top-p) of toks[i] under
    rows[i], and the `top` most likely tokens of each row: [(logprob, [(id, logprob), ...]), ...]."""
    lp = torch.log_softmax(rows.float(), -1)
    t = torch.tensor(toks, dtype=torch.long, device=lp.device)
    chosen = lp.gather(1, t[:, None])[:, 0].tolist()
    if top > 0:
        v, i = torch.topk(lp, top, dim=-1)
        v, i = v.tolist(), i.tolist()
        return [(c, list(zip(ii, vv))) for c, ii, vv in zip(chosen, i, v)]
    return [(c, []) for c in chosen]


class Engine:
    PREFILL_CHUNK = 1024
    SPEC = True         # speculative decoding possible: the KV cache rolls back by position (not Qwen3.5 / Qwen4)
    SLOTS = True        # KV slots + batched decode (spec/SPEC_48); engines with recurrent state have one slot
    slot = 0            # the slot self.kv / self.tokens refer to (use_slot)
    nslots = 1
    _clock = 0

    def __new__(cls, cm: CompressedModel, plan: Plan, cb=None):
        if cls is Engine:       # Qwen3.5-MoE (hybrid linear attention + MoE) has its own engine
            from .qwen35 import Engine35, is_qwen35, is_qwen4
            if is_qwen4(cm.config):          # Qwen4-MoE: hyper-connections, PLE, indexed attention (SPEC_30)
                from .qwen4 import Engine4
                return super().__new__(Engine4)
            if is_qwen35(cm.config):
                return super().__new__(Engine35)
            from .moe import EngineMoE, is_moe      # Qwen3-MoE / Mixtral
            if is_moe(cm.config):
                return super().__new__(EngineMoE)
        return super().__new__(cls)

    def __init__(self, cm: CompressedModel, plan: Plan, cb: Callable[[int, int, str], None] | None = None):
        gpu.init()
        self.cm, self.plan = cm, plan
        self.cfg = cfg = Config.from_hf(cm.config)
        if not plan.fits:
            raise RuntimeError(plan.message)
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(str(cm.path))
        self.eos = self._eos_ids()
        T = cm.manifest["tensors"]
        total = cfg.layers + 2
        step = 0

        def report(msg):
            nonlocal step
            step += 1
            if cb: cb(step, total, msg)

        def load_linear(name: str, dev: str, pin: bool = False, run_dev: str | None = None) -> QLinear:
            meta = T[name + ".weight"]
            load_dev = "cpu" if dev == "host" else dev
            retile = meta["fmt"] == "zn4" and meta.get("layout") != zn4.LAYOUT_TILED
            parts = self.cm.load_parts(name + ".weight", "cpu" if retile else load_dev)
            if retile:      # older row-major model: tile on the host (no transient VRAM), then move
                parts = zn4.tile(parts, *meta["shape"])
                if load_dev != "cpu":
                    parts = {k: (v.to(load_dev) if isinstance(v, torch.Tensor) else v) for k, v in parts.items()}
            if meta["fmt"] == "raw":
                parts = {"w": _bf16(parts["w"])}
            bias = None
            if name + ".bias" in T:
                bias = _bf16(self.cm.load_parts(name + ".bias", run_dev if dev == "host" else load_dev)["w"])
            q = QLinear(meta["fmt"], tuple(meta["shape"]), parts, bias)
            if pin:         # exact-size page-locked copies (pin_memory() rounds up to a power of two)
                q.parts = {k: (gpu.pin(v) if isinstance(v, torch.Tensor) else v) for k, v in q.parts.items()}
            return q

        def load_raw(name: str, dev: str) -> torch.Tensor:
            return _bf16(self.cm.load_parts(name, "cpu" if dev == "host" else dev)["w"])

        # embedding / head
        self.embed_dev = plan.embed
        self.embed = load_embedding(T["model.embed_tokens.weight"], self.cm.load_parts(
            "model.embed_tokens.weight", "cpu" if plan.embed == "host" else plan.embed), plan.embed)
        report("embeddings")
        self.head_dev = torch.device(plan.head)
        self.final_norm = load_raw("model.norm.weight", plan.head)
        if "lm_head.weight" in T and not cfg.tie:
            self.lm_head = load_linear("lm_head", plan.head)
        else:
            self.lm_head = (self.embed if plan.embed == plan.head else self.embed.to(plan.head)).as_linear()
        # layers
        self.layers: list[Layer] = []
        self.layer_dev: list[torch.device] = []
        self.kv_all: list[tuple[torch.Tensor, torch.Tensor]] = []     # per layer K, V [slots, kv_heads, ctx, hd]
        max_slot = 0
        for i, dev in enumerate(plan.layers):
            pre = f"model.layers.{i}."
            host = dev == "host"
            run_dev = plan.host_dev(i) if host else dev
            w: dict = {}
            merged = set()
            for gname, keys in MERGE_GROUPS.items():
                fm = {T[pre + LAYER_KEYS[k] + ".weight"]["fmt"] for k in keys}
                if not FUSED_OPS or not (cfg.plain or cfg.gemma3) or len(fm) != 1 or fm.pop() not in ("raw", "zn4"):
                    continue
                # merge on the host (no transient double footprint in VRAM), then move / pin
                qs = []
                for k in keys:
                    name = pre + LAYER_KEYS[k]
                    meta = T[name + ".weight"]
                    parts = {pn: (_bf16(v) if meta["fmt"] == "raw" else v)
                             for pn, v in self.cm.load_parts(name + ".weight", "cpu").items()}
                    if meta["fmt"] == "zn4":
                        parts = zn4.tile(parts, *meta["shape"])
                    bias = _bf16(self.cm.load_parts(name + ".bias", "cpu")["w"]) if name + ".bias" in T else None
                    qs.append(QLinear(meta["fmt"], tuple(meta["shape"]), parts, bias))
                q = QLinear.merge(qs)
                del qs
                if host:
                    q.parts = {k: (gpu.pin(v) if isinstance(v, torch.Tensor) else v) for k, v in q.parts.items()}
                    if q.bias is not None:
                        q.bias = q.bias.to(run_dev)
                    w[gname] = q
                else:
                    w[gname] = q.to(dev)
                merged.update(keys)
            for key, sub in LAYER_KEYS.items():
                if key in OPTIONAL_KEYS and pre + sub + ".weight" not in T:
                    continue
                if key not in merged:
                    w[key] = load_linear(pre + sub, dev, pin=host, run_dev=run_dev)
            for key, sub in NORM_KEYS.items():
                if pre + sub in T:
                    w[key] = load_raw(pre + sub, run_dev)
            if host:
                max_slot = max(max_slot, sum(sum((t.numel() * t.element_size() + 255) // 256 * 256
                                                 for n_, t in q.parts.items() if not n_.startswith("_"))
                                             for q in w.values() if isinstance(q, QLinear)))
            self.layers.append(Layer(cfg, w, fused=FUSED_OPS, index=i))
            self.layer_dev.append(torch.device(run_dev))
            self.kv_all.append(self._kv_alloc(run_dev))
            report(f"layer {i} -> {dev}")
        self.host_layers = [i for i, d in enumerate(plan.layers) if d == "host"]
        # one Stager per GPU that runs offloaded layers; layer i -> self.stager_of[i]
        self.stagers: list[Stager] = []
        self.stager_of: dict[int, Stager] = {}
        for d in dict.fromkeys(plan.host_dev(i) for i in self.host_layers):
            mine = [i for i in self.host_layers if plan.host_dev(i) == d]
            st = Stager(torch.device(d), max_slot, mine, nslots=1 if plan.compute_host2 else 2)
            self.stagers.append(st)
            self.stager_of.update({i: st for i in mine})
        self.ropes = {d: Rope(cfg, plan.ctx, d) for d in set(self.layer_dev)}
        from .placement import scratch_numel
        max_numel = scratch_numel(cm)
        for d in set(self.layer_dev) | {self.head_dev}:
            Scratch.reserve(d, max_numel)
        self._slots_init()
        import os
        # HIP-graph decode is opt-in: on ROCm 7.2 / torch 2.14 replaying a large graph many times
        # corrupts the host heap (tests/repro_hipgraph_crash.py), even for plain torch ops
        self.use_graphs = (not self.host_layers and "q" in self.layers[0].w and cfg.plain and self.nslots == 1
                           and os.environ.get("LZLLM_GRAPHS", "0") == "1")
        if self.use_graphs:
            self._graph_setup()
        report("ready")

    def _eos_ids(self) -> set[int]:
        ids = set()
        if self.tok.eos_token_id is not None:
            ids.add(self.tok.eos_token_id)
        for t in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>", "</s>", "<|end_of_text|>", "<end_of_turn>"):
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i != self.tok.unk_token_id and i is not None and i >= 0:
                ids.add(i)
        gc = self.cm.path / "generation_config.json"
        if gc.exists():
            import json
            e = json.loads(gc.read_text()).get("eos_token_id")
            ids.update(e if isinstance(e, list) else [e] if e is not None else [])
        return ids

    # ------------------------------------------------------------------ KV slots (spec/SPEC_48 §2)
    def _kv_alloc(self, dev) -> tuple[torch.Tensor, torch.Tensor]:
        n = max(1, getattr(self.plan, "seqs", 1)) if self.SLOTS else 1
        shape = (n, self.cfg.kv_heads, self.plan.ctx, self.cfg.head_dim)
        return (torch.zeros(shape, dtype=torch.bfloat16, device=dev),
                torch.zeros(shape, dtype=torch.bfloat16, device=dev))

    def _slots_init(self) -> None:
        """Per-slot views K[s], V[s] ([kv_heads, ctx, hd], the layout every attention path expects), what each
        slot's cache holds, and when each was last claimed."""
        self.nslots = self.kv_all[0][0].shape[0] if self.kv_all else 1
        self.slot_kv = [[(K[s], V[s]) for K, V in self.kv_all] for s in range(self.nslots)]
        self._stoks = [[] for _ in range(self.nslots)]
        self.slot_used = [0] * self.nslots
        self._clock = 0
        self.use_slot(0)

    @property
    def tokens(self) -> list[int]:
        """What the current slot's KV cache holds."""
        st = self.__dict__.get("_stoks")
        if st is None:
            st = self._stoks = [[]]
        return st[self.slot]

    @tokens.setter
    def tokens(self, v: list[int]) -> None:
        st = self.__dict__.get("_stoks")
        if st is None:
            st = self._stoks = [[]]
        st[self.slot] = v

    def use_slot(self, s: int) -> None:
        """Make slot s current: forward / step / prefill / generate_ids use its KV cache and token list."""
        self.slot = s
        if "slot_kv" in self.__dict__:
            self.kv = self.slot_kv[s]

    def slot_tokens(self, s: int) -> list[int]:
        return self._stoks[s] if "_stoks" in self.__dict__ else []

    def batch_ok(self) -> bool:
        """Several sequences can decode in one forward (spec/SPEC_48 §3.1)."""
        from .kernels import ops
        from .qlinear import FUSED_MAX_M
        return (BATCH and self.SLOTS and self.nslots > 1 and FUSED_OPS and FUSED_MAX_M > 0 and ops.DECODE_ATTN
                and all(getattr(l, "fused", False) for l in self.layers))

    @staticmethod
    def _common(a: list[int], b: list[int], lim: int) -> int:
        n, m = 0, min(lim, len(a), len(b))
        while n < m and a[n] == b[n]:
            n += 1
        return n

    def claim(self, ids: list[int], busy: set[int]) -> int | None:
        """A free slot for a request with prompt ids (spec/SPEC_48 §2): the longest common prefix, then the least
        recently used. A longer prefix in another slot (even a busy one: its cached positions never change) is
        copied in. None when every slot is busy."""
        free = [s for s in range(self.nslots) if s not in busy]
        if not free:
            return None
        lim = len(ids) - 1                  # the last prompt token always runs (its logits are needed)
        com = [self._common(self.slot_tokens(s), ids, lim) for s in range(self.nslots)]
        used = self.__dict__.get("slot_used") or [0] * self.nslots     # (one-slot engines: no _slots_init)
        best = max(free, key=lambda s: (com[s], -used[s]))
        src = max(range(self.nslots), key=lambda s: com[s])
        if com[src] > com[best]:
            n = com[src]
            for K, V in self.kv_all:
                K[best, :, :n].copy_(K[src, :, :n])
                V[best, :, :n].copy_(V[src, :, :n])
            self._stoks[best] = list(ids[:n])
        self._clock += 1
        if "slot_used" in self.__dict__:
            self.slot_used[best] = self._clock
        return best

    def reset(self) -> None:
        """Forget every slot's cached tokens."""
        if "_stoks" in self.__dict__:
            self._stoks = [[] for _ in self._stoks]
        else:
            self.tokens = []

    @torch.inference_mode()
    def forward_batch(self, toks: list[int], slots: list[int], pos: list[int]) -> torch.Tensor:
        """One decode step of several sequences in one forward: toks[b] at position pos[b] of slot slots[b]
        -> float32 logits [B, V] (spec/SPEC_48 §3.1)."""
        from .kernels.ops import Batch
        y = self.forward(toks, Batch(pos, slots), last=len(toks), kvs=self.kv_all)
        return y if y.dim() == 2 else y[None]

    # ------------------------------------------------------------------ forward
    @torch.inference_mode()
    def forward(self, ids: list[int], pos0: int, last: int = 1, kvs: list | None = None) -> torch.Tensor:
        """Run tokens ids at positions pos0.. ; returns float32 logits of the last token [V], or of the last
        `last` tokens [last, V] (speculative decoding). kvs: per-layer caches (default: the current slot's;
        forward_batch passes every slot with pos0 a kernels.ops.Batch)."""
        kvs = kvs if kvs is not None else self.kv
        dev0 = self.layer_dev[0]
        idx = torch.tensor(ids, dtype=torch.long, device=self.embed.device)
        x = gpu.move(embed_scale(self.cfg, self.embed(idx)), dev0)
        for st in self.stagers:          # overlaps the GPU-resident layers before them
            st.prefetch(st.layers[0], self.layers[st.layers[0]].w)
        for i, layer in enumerate(self.layers):
            d = self.layer_dev[i]
            if x.device != d:
                x = gpu.move(x, d)
            st = self.stager_of.get(i)
            if st is not None:
                slot, w = st.acquire(i, layer.w)
                x = layer.forward(x, pos0, kvs[i], self.ropes[d], w)
                st.release(slot)
                # queue this GPU's next offloaded layer now, before x moves on (gpu.move may wait on the
                # host); the other GPU's copy keeps streaming meanwhile
                nxt = st.order[i] + 1
                if nxt < len(st.layers):
                    j = st.layers[nxt]
                    st.prefetch(j, self.layers[j].w)
            else:
                x = layer.forward(x, pos0, kvs[i], self.ropes[d])
        x = gpu.move(x[-last:], self.head_dev)
        x = final_norm(self.cfg, x, self.final_norm)
        y = logits_out(self.cfg, self.lm_head(x)).float()
        return y[0] if last == 1 else y

    # ------------------------------------------------------------------ graph decode
    GRAPH_BUCKET = 256

    def _graph_setup(self) -> None:
        """Static buffers + per-device segments for HIP-graph decode (all layers GPU-resident)."""
        self.graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        segs, cur = [], None
        for i, d in enumerate(self.layer_dev):
            if cur is None or cur[0] != d:
                cur = (d, []); segs.append(cur)
            cur[1].append(i)
        self.segs = segs
        self.g_ids = torch.zeros(1, dtype=torch.long, device=self.embed.device)
        self.g_pos = {d: torch.zeros(1, dtype=torch.long, device=d) for d, _ in segs}
        self.g_in = {si: torch.zeros(1, self.cfg.hidden, dtype=torch.bfloat16, device=d) for si, (d, _) in enumerate(segs)}
        self.g_out: dict[tuple[int, int], torch.Tensor] = {}

    def _seg_body(self, si: int, Lb: int) -> torch.Tensor:
        d, idxs = self.segs[si]
        pos_t = self.g_pos[d]
        if si == 0:
            x = gpu.move(self.embed(self.g_ids), d)
        else:
            x = self.g_in[si]
        j = torch.arange(Lb, device=d)
        mask = torch.where(j <= pos_t, 0.0, float("-inf")).to(torch.bfloat16)[None, None, None, :]
        for i in idxs:
            x = self.layers[i].forward_decode(x, pos_t, mask, Lb, self.kv[i], self.ropes[d])
        if si == len(self.segs) - 1:
            x = rms_norm(x.to(self.head_dev), self.final_norm, self.cfg.eps)
            x = self.lm_head(x).float()[0]
        return x

    @torch.inference_mode()
    def decode_graph(self, token: int, pos: int) -> torch.Tensor:
        Lb = min(self.plan.ctx, (pos // self.GRAPH_BUCKET + 1) * self.GRAPH_BUCKET)
        self.g_ids.fill_(token)
        for d in self.g_pos:
            self.g_pos[d].fill_(pos)
        x = None
        for si, (d, _) in enumerate(self.segs):
            if si > 0:
                self.g_in[si].copy_(gpu.move(x, self.g_in[si].device))
            key = (si, Lb)
            g = self.graphs.get(key)
            if g is None:
                with torch.cuda.device(d):
                    s = torch.cuda.Stream(d)
                    s.wait_stream(torch.cuda.current_stream(d))
                    with torch.cuda.stream(s):
                        for _ in range(2):              # warm up (JIT, allocator) outside capture
                            self._seg_body(si, Lb)
                    torch.cuda.current_stream(d).wait_stream(s)
                    g = torch.cuda.CUDAGraph()
                    # private pool per graph: bucket graphs are replayed in any order, so they must
                    # not share memory (a shared pool crashed on replay)
                    with torch.cuda.graph(g):
                        self.g_out[key] = self._seg_body(si, Lb)
                self.graphs[key] = g
            g.replay()
            x = self.g_out[key]
        return x

    def step(self, token: int, pos: int) -> torch.Tensor:
        """Decode one token (graph replay when possible). Returned logits are valid until the next call."""
        if self.use_graphs:
            return self.decode_graph(token, pos)
        return self.forward([token], pos)

    def prefill(self, ids: list[int], pos0: int) -> torch.Tensor:
        logits = None
        for s in range(0, len(ids), self.PREFILL_CHUNK):
            logits = self.forward(ids[s: s + self.PREFILL_CHUNK], pos0 + s)
        return logits

    # ------------------------------------------------------------------ generation
    @staticmethod
    def sample(logits: torch.Tensor, p: GenParams, gen: torch.Generator | None = None) -> int:
        """The next token; NaN / inf logits raise spec.NonFiniteLogits (checked in the same host fetch)."""
        from .spec import NonFiniteLogits, finite, multinomial
        ok = finite(logits)
        if p.temperature <= 0:
            t, ok = torch.stack([logits.argmax(), ok]).tolist()
            if not ok:
                raise NonFiniteLogits()
            return t
        logits = logits / p.temperature
        if p.top_k > 0:
            v, i = torch.topk(logits, min(p.top_k, logits.numel()))
        else:
            v, i = torch.sort(logits, descending=True)
        probs = torch.softmax(v, -1)
        if p.top_p < 1.0:
            cum = torch.cumsum(probs, -1)
            keep = cum - probs < p.top_p
            probs = probs * keep
            probs = probs / probs.sum()
        t, ok = torch.stack([i[multinomial(probs, gen)], ok]).tolist()
        if not ok:
            raise NonFiniteLogits()
        return t

    def token_mask(self, allow_hex: str, eos: bool, V: int, device) -> torch.Tensor:
        """Allowed tokens [V] bool from a bitmask in hex (bit t = byte t / 8, bit t % 8; spec/SPEC_50 §1), with the
        EOS ids when eos (or when nothing else is allowed: the generation ends instead of failing)."""
        import numpy as np
        b = np.unpackbits(np.frombuffer(bytes.fromhex(allow_hex), dtype=np.uint8), bitorder="little")
        a = np.zeros(V, dtype=bool)
        n = min(V, b.size)
        a[:n] = b[:n].astype(bool)
        if eos or not a.any():
            a[[t for t in self.eos if t < V]] = True
        return torch.from_numpy(a).to(device, non_blocking=True)

    def chat_ids(self, messages: list[dict]) -> list[int]:
        out = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        if isinstance(out, dict) or hasattr(out, "input_ids"):
            out = out["input_ids"]
        return list(out)

    def resume_at(self, n: int) -> int:
        """Where a prefill may continue when the current slot's first n tokens are the prompt's (engines whose
        state cannot roll back to n start over)."""
        return n

    def seek(self, pos: int) -> None:
        """Bench only (spec/SPEC_43_bench_ctx.md): let the next forward continue at pos without prefilling it.
        KV contents do not affect decode time; engines with fixed-size recurrent state override this."""

    def spec_ok(self, params: GenParams, speculative: bool = True) -> bool:
        """Speculative decoding applies (spec/SPEC_46): engine, switches, not the HF parity path."""
        from . import spec
        from .qlinear import FUSED_MAX_M
        return speculative and spec.ENABLED and self.SPEC and FUSED_OPS and FUSED_MAX_M > 0 and spec.K_MAX > 0

    def generate_ids(self, ids: list[int], params: GenParams, stats: GenStats | None = None,
                     stop: Callable[[], bool] | None = None, stop_ids: set[int] | None = None,
                     speculative: bool = True, logprobs: int | None = None,
                     lps: list | None = None) -> Iterator[int]:
        """Streams generated token ids (EOS / stop ids are not yielded). Reuses the KV cache for the longest
        common prefix with the last call (in the current slot). stats.reason is set to eos | stop | length | ctx |
        cancel. speculative: n-gram drafts verified in one forward where the engine allows (spec/SPEC_46).
        logprobs (top count, 0 = only the chosen token's): before each yield, (logprob, [(id, logprob)..]) of
        that token is appended to lps (logprobs_of)."""
        sq = Seq(self, ids, params, stats, stop, stop_ids, speculative, logprobs, lps)
        for _ in sq.prefill(self.slot):
            pass
        while True:
            yield from sq.emit()
            if sq.done:
                return
            sq.advance()

    def _spec_costs(self) -> dict[int, float]:
        """Time of a forward of T = 2, 4, 8 tokens over T = 1 on this engine (measured once, at the end of the KV
        cache in use: those positions are rewritten before they are read). Speculative decoding's Policy."""
        c = getattr(self, "_spec_c", None)
        if c is None:
            sizes = [t for t in (1, 2, 4, 8) if len(self.tokens) + t <= self.plan.ctx]
            p, tok, tm = len(self.tokens), self.tokens[-1] if self.tokens else 0, {}
            devs = range(torch.cuda.device_count())
            for t in sizes:
                self.forward([tok] * t, p, last=t)                    # compile / warm up
            for t in sizes:
                [torch.cuda.synchronize(d) for d in devs]
                t0 = time.perf_counter()
                for _ in range(3):
                    self.forward([tok] * t, p, last=t)
                [torch.cuda.synchronize(d) for d in devs]
                tm[t] = time.perf_counter() - t0
            c = self._spec_c = {t: tm[t] / tm[1] for t in sizes}
        return c

    def generate(self, ids: list[int], params: GenParams, stats: GenStats | None = None,
                 stop: Callable[[], bool] | None = None) -> Iterator[str]:
        """Streams decoded text (generate_ids + incremental detokenization)."""
        out_ids: list[int] = []
        printed = ""
        for t in self.generate_ids(ids, params, stats, stop):
            out_ids.append(t)
            text = self.tok.decode(out_ids, skip_special_tokens=True)
            if not text.endswith("\ufffd"):
                yield text[len(printed):]
                printed = text


class Seq:
    """One generation (spec/SPEC_48 §4): prefill into a KV slot, then tokens step by step, either alone (advance:
    speculative decoding where the engine allows, spec/SPEC_46) or as one row of a batched decode
    (batch_input / batch_output). `out` holds the tokens to emit next: accepted drafts (already in the cache and
    the slot's token list), then one token that is not in the cache yet. gen: this request's random generator
    (None: torch's global one)."""

    def __init__(self, eng: Engine, ids: list[int], params: GenParams, stats: GenStats | None = None,
                 stop: Callable[[], bool] | None = None, stop_ids: set[int] | None = None,
                 speculative: bool = True, logprobs: int | None = None, lps: list | None = None,
                 gen: torch.Generator | None = None, masks: dict | None = None):
        self.eng, self.p, self.gen = eng, params, gen
        # constrained output (spec/SPEC_50): step -> (allowed-token bitmask as hex, EOS allowed), filled by the
        # front end; each sampling waits for its step's mask (pending holds the logits meanwhile)
        self.masks = masks
        self.pending = None
        self.step = 0
        self.st = stats or GenStats()
        self.stops = eng.eos | (stop_ids or set())
        self.stop = stop
        self.top = logprobs if logprobs is not None and lps is not None else None
        self.lps = lps
        ctx = eng.plan.ctx
        if len(ids) + params.max_new_tokens > ctx:
            keep = ctx - params.max_new_tokens
            if keep <= 0:
                raise ValueError("context too small for max_new_tokens")
            ids = ids[-keep:]
        self.ids = list(ids)
        self.spec = eng.spec_ok(params, speculative) and masks is None
        self.slot = None
        self.out: list[int] = []
        self.rows = None            # logits that produced out (logprobs)
        self.done = False
        self.ng = self.pol = None
        self.t0 = 0.0

    def prefill(self, slot: int) -> Iterator[None]:
        """Prefill the prompt into `slot` (its cached common prefix is kept), one PREFILL_CHUNK per step; the
        caller may run other sequences between steps. Ends with the first token in `out`."""
        e, st, ids = self.eng, self.st, self.ids
        self.slot = slot
        e.use_slot(slot)
        n = e.resume_at(e._common(e.tokens, ids, len(ids) - 1))
        e.tokens = e.tokens[:n]
        st.prompt_tokens = len(ids) - n
        st.reason = "length"
        t0 = time.perf_counter()
        logits = None
        for c in range(n, len(ids), e.PREFILL_CHUNK):
            e.use_slot(slot)
            chunk = ids[c: c + e.PREFILL_CHUNK]
            logits = e.forward(chunk, c)
            e.tokens = ids[: c + len(chunk)]
            if c + len(chunk) < len(ids):
                st.prefill_s += time.perf_counter() - t0
                yield
                t0 = time.perf_counter()
        torch.cuda.synchronize(e.head_dev)
        st.prefill_s += time.perf_counter() - t0
        e.use_slot(slot)
        if self.spec:
            from . import spec
            e._spec_costs()          # once per engine (the load warm-up does it), not in the decode time
            self.ng = spec.NGram(ids)
            self.pol = spec.Policy(e._spec_costs())
        self.t0 = time.perf_counter()
        self._take(logits)

    def _take(self, logits: torch.Tensor) -> None:
        """The logits of the next token: sample it now, or (constrained) once its mask is there."""
        if self.masks is None:
            self.out = [self.eng.sample(logits, self.p, self.gen)]
            self.rows = logits[None]
        else:
            self.out, self.pending = [], logits
            self.try_sample()

    def try_sample(self) -> bool:
        """Constrained: sample the pending token if its step's mask has arrived."""
        if self.pending is None:
            return False
        m = self.masks.pop(self.step, None)
        if m is None:
            return False
        lg, self.pending = self.pending, None
        allow = self.eng.token_mask(m[0], m[1], lg.shape[-1], lg.device)
        self.out = [self.eng.sample(lg.masked_fill(~allow, float("-inf")), self.p, self.gen)]
        self.rows = lg[None]
        self.step += 1
        return True

    def emit(self) -> Iterator[int]:
        """Yield the pending tokens, ending the generation at an EOS / stop id, a cancel, max_new_tokens or the
        context end (self.done, stats.reason)."""
        st, e = self.st, self.eng
        lp = logprobs_of(self.rows, self.out, self.top) if self.top is not None and self.out else None
        for j, t in enumerate(self.out):
            if t in self.stops:
                st.reason = "eos" if t in e.eos else "stop"
                return self._finish()
            if self.stop and self.stop():
                st.reason = "cancel"
                return self._finish()
            st.new_tokens += 1
            if lp is not None:
                self.lps.append(lp[j])
            yield t
            if st.new_tokens >= self.p.max_new_tokens:
                return self._finish()
        if len(e.slot_tokens(self.slot)) >= e.plan.ctx:
            st.reason = "ctx"
            return self._finish()
        self.out = self.out[-1:]

    def _finish(self) -> None:
        self.done = True
        self.st.decode_s = time.perf_counter() - self.t0 if self.t0 else 0.0

    def advance(self) -> None:
        """One step alone: the last pending token into the cache, with an n-gram draft verified in the same
        forward when speculative decoding applies."""
        from . import spec
        e, st, p = self.eng, self.st, self.p
        e.use_slot(self.slot)
        x0 = self.out[-1]
        pos = len(e.tokens)
        draft = []
        if self.ng is not None:
            self.ng.push(x0)
            ctx = e.plan.ctx
            draft, ngram = self.ng.propose(min(spec.K_MAX, p.max_new_tokens - st.new_tokens - 1, ctx - pos - 1))
            draft = draft[: self.pol.choose(ngram, len(draft))]
        if draft:
            L = e.forward([x0] + draft, pos, last=len(draft) + 1)
            a, nxt = spec.verify(L, draft, p.temperature, p.top_k, p.top_p, self.gen)
            st.spec_drafted += len(draft)
            st.spec_accepted += a
            self.pol.update(ngram, len(draft), a)
            self.rows = L[: a + 1]
        elif self.masks is not None:
            L = e.step(x0, pos)
            e.tokens.append(x0)
            self._take(L)
            st.decode_s = time.perf_counter() - self.t0
            return
        else:
            if self.pol is not None:
                self.pol.update(0, 0, 0)
            L = e.step(x0, pos)
            a, nxt = 0, e.sample(L, p, self.gen)
            self.rows = L[None]
        e.tokens.append(x0)
        e.tokens.extend(draft[:a])
        if self.ng is not None:
            self.ng.extend(draft[:a])
        self.out = draft[:a] + [nxt]
        st.decode_s = time.perf_counter() - self.t0

    def batch_input(self) -> tuple[int, int, int]:
        """(token, slot, position) of this sequence's row in a batched decode step."""
        return self.out[-1], self.slot, len(self.eng.slot_tokens(self.slot))

    def batch_output(self, row: torch.Tensor) -> None:
        """Take this sequence's logits row [V] of the batched step."""
        x0 = self.out[-1]
        self.eng.slot_tokens(self.slot).append(x0)
        if self.ng is not None:
            self.ng.push(x0)
        self._take(row)
        self.st.decode_s = time.perf_counter() - self.t0


def bench(eng: "Engine", ids: list[int], steps: int = 256, at: list[int] | tuple = ()) -> dict:
    """Prefill tok/s (median of 10 after ~1 s of load, so the GPU clock has ramped up) and sustained decode
    tok/s over `steps` tokens (long enough to reach the power-limited state). `at`: also the decode of the
    `steps` tokens ending at each of these positions, without prefilling up to them (spec/SPEC_43_bench_ctx.md)."""
    if eng.plan.ctx < len(ids) + steps:   # the KV cache is not bounds-checked: overrunning it is an illegal access
        raise ValueError(f"bench needs ctx >= {len(ids) + steps} (prompt {len(ids)} + {steps} decode steps); "
                         f"got {eng.plan.ctx}")
    for p in at:
        if not steps <= p <= eng.plan.ctx:
            raise ValueError(f"bench position {p} must be in [{steps}, ctx {eng.plan.ctx}]")
    def sync(): [torch.cuda.synchronize(d) for d in range(torch.cuda.device_count())]
    for n in (len(ids), 1):   # warm-up / JIT for prefill and decode shapes
        eng.prefill(ids[:n], 0); eng.forward([ids[0]], n)
    sync()
    t_end = time.perf_counter() + 1.0
    while time.perf_counter() < t_end: eng.prefill(ids, 0); sync()
    tps = []
    for _ in range(10):
        t0 = time.perf_counter(); eng.prefill(ids, 0); sync(); tps.append(time.perf_counter() - t0)
    tp = sorted(tps)[len(tps) // 2]

    def decode(pos: int) -> float:
        t0 = time.perf_counter()
        for i in range(steps): eng.step(ids[i % len(ids)], pos + i)
        sync()
        return (time.perf_counter() - t0) / steps
    td = decode(len(ids))
    rows = []
    for p in at:
        start = p - steps
        eng.seek(start)
        for i in range(8): eng.step(ids[i % len(ids)], start + i)      # warm-up: attention kernels by length
        eng.seek(start)
        t = decode(start)
        rows.append({"pos": p, "decode_tps": 1 / t, "decode_ms": t * 1e3})
    eng.reset()
    return {"prompt_tokens": len(ids), "steps": steps, "prefill_tps": len(ids) / tp, "decode_tps": 1 / td,
            "decode_ms": td * 1e3, "at": rows}

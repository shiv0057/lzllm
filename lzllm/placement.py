"""Where every part of the model lives: GPUs (pipeline split by layers) and optional host offload.

Rules
  * KV cache of a layer lives with the GPU that computes that layer (offloaded layers: the compute GPU).
  * Each GPU keeps a reserve: workspace + a BF16 scratch for decode-then-GEMM (prefill).
  * Head (final norm + lm_head) on the last GPU; tied embeddings also there, else the embedding goes
    to the first GPU, or to host memory when offload is needed (a lookup is cheap on the CPU).
  * Layers fill the GPUs in the order given. What does not fit goes to pinned host memory and is
    streamed over PCIe into staging slots before use: with two or more GPUs, offloaded layer i runs on
    (last GPU, the one before)[i % 2], one slot each, so both PCIe links stream at once
    (spec/SPEC_22_dual_pcie_offload.md; LZLLM_OFFLOAD_DUAL=0: the last GPU alone, two slots).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .gpu import GPUInfo
from .model import Config
from .store import CompressedModel

WORKSPACE = 768 << 20
OFFLOAD_DUAL = None      # None: LZLLM_OFFLOAD_DUAL, else hardware.json (SPEC_26), else on; tests may force a bool


@dataclass
class Plan:
    ctx: int
    gpus: list[int]
    layers: list[str]                     # "cuda:i" or "host" per layer
    embed: str
    head: str
    compute_host: str | None              # GPU that executes offloaded layers
    used: dict[str, int] = field(default_factory=dict)
    capacity: dict[str, int] = field(default_factory=dict)
    host_bytes: int = 0
    weights_bytes: int = 0
    kv_bytes: int = 0
    fits: bool = True
    message: str = ""
    compute_host2: str | None = None      # second GPU for offloaded layers (odd layer index), or None
    seqs: int = 1                         # KV slots, each ctx long (spec/SPEC_48_batched_decode.md §2)

    def host_dev(self, i: int) -> str:
        """GPU that executes offloaded layer i (and holds its KV)."""
        return self.compute_host2 if self.compute_host2 and i % 2 else self.compute_host

    def summary(self) -> list[tuple[str, str, str]]:
        rows = []
        for d in self.capacity:
            n = sum(1 for x in self.layers if x == d)
            extra = []
            if self.embed == d: extra.append("embed")
            if self.head == d: extra.append("head")
            if d in (self.compute_host, self.compute_host2): extra.append("offload compute")
            rows.append((d, f"{n} layers" + (" + " + ", ".join(extra) if extra else ""),
                         f"{self.used[d]/2**30:.1f} / {self.capacity[d]/2**30:.1f} GiB"))
        nh = sum(1 for x in self.layers if x == "host")
        if nh or self.embed == "host":
            rows.append(("host", f"{nh} layers" + (" + embed" if self.embed == "host" else ""),
                         f"{self.host_bytes/2**30:.1f} GiB pinned"))
        return rows


def _sizes(cm: CompressedModel, cfg: Config):
    t = cm.manifest["tensors"]
    def nb(name): return t[name]["nbytes"] if name in t else 0
    layer = []
    for i in range(cfg.layers):
        pre = f"model.layers.{i}."
        layer.append(sum(v["nbytes"] for k, v in t.items() if k.startswith(pre)))
    embed = nb("model.embed_tokens.weight")
    head = nb("model.norm.weight") + nb("lm_head.weight")
    return layer, embed, head, scratch_numel(cm) * 2


def scratch_numel(cm: CompressedModel) -> int:
    """BF16 elements of the per-GPU decode-then-GEMM scratch (prefill of > FUSED_MAX_M tokens).

    Only decoder-layer linears go through it (sized for the merged q|k|v and gate|up); lm_head only
    ever sees the last token, i.e. always the fused kernel, so it does not count."""
    t = cm.manifest["tensors"]
    best = 0
    i = 0
    while f"model.layers.{i}.self_attn.q_proj.weight" in t:
        pre = f"model.layers.{i}."
        for group in (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), ("mlp.gate_proj", "mlp.up_proj"),
                      ("self_attn.o_proj",), ("mlp.down_proj",)):
            ms = [t[pre + g + ".weight"] for g in group]
            if any(m["fmt"] != "raw" for m in ms):
                if len({m["fmt"] for m in ms}) == 1 and ms[0]["fmt"] == "zn4":      # merged (engine.MERGE_GROUPS)
                    best = max(best, sum(m["shape"][0] * m["shape"][1] for m in ms))
                else:           # not merged (EH, GGUF k-quants, mixed formats): one linear at a time
                    best = max(best, max(m["shape"][0] * m["shape"][1] for m in ms if m["fmt"] != "raw"))
        i += 1
    return best


def head_decode_bytes(cm: CompressedModel, scratch_elems: int) -> int:
    """Extra VRAM on the head GPU for decoding lm_head to BF16 when LZLLM_FUSED_MAX_M=0 (debug / bit-exact
    checks; otherwise lm_head only sees the last token and always runs the fused kernel). 0 normally."""
    from .qlinear import FUSED_MAX_M
    t = cm.manifest["tensors"]
    m = t.get("lm_head.weight") or t.get("model.embed_tokens.weight")   # tied: the (ZN4) embedding is the head
    if FUSED_MAX_M >= 1 or m is None or m["fmt"] == "raw":
        return 0
    return max(0, m["shape"][0] * m["shape"][1] - scratch_elems) * 2


MAX_SEQS = 16
AUTO_SEQS = 4


def make_plan(cm: CompressedModel, gpus: list[GPUInfo], ctx: int, allow_offload: bool = True,
              seqs: int | str = 1) -> Plan:
    """seqs: KV slots (spec/SPEC_48 §2), or "auto": the most (up to AUTO_SEQS) that keep the placement of one
    slot (no more bytes in host memory). Qwen3.5 / Qwen4 always have one."""
    from . import qwen35
    if qwen35.is_qwen35(cm.config):
        return qwen35.make_plan(cm, gpus, ctx, allow_offload)
    if seqs == "auto":
        one = make_plan(cm, gpus, ctx, allow_offload, 1)
        for n in range(AUTO_SEQS, 1, -1):
            p = make_plan(cm, gpus, ctx, allow_offload, n)
            if p.fits and p.host_bytes <= one.host_bytes and p.layers.count("host") <= one.layers.count("host"):
                return p
        return one
    seqs = int(seqs)
    if not 1 <= seqs <= MAX_SEQS:
        raise ValueError(f"seqs must be 1..{MAX_SEQS}")
    p = _make_plan(cm, gpus, ctx, allow_offload, seqs)
    p.seqs = seqs
    return p


def _make_plan(cm: CompressedModel, gpus: list[GPUInfo], ctx: int, allow_offload: bool, seqs: int) -> Plan:
    from . import qwen35
    cfg = Config.from_hf(cm.config)
    if cfg.experts:             # Qwen3-MoE / Mixtral: experts can stay in host memory, as for Qwen3.5
        return qwen35.make_plan(cm, gpus, ctx, allow_offload, cfg=cfg, seqs=seqs)
    layer, embed, head, scratch = _sizes(cm, cfg)
    if OFFLOAD_DUAL is None:
        from . import hwprofile
        dual = hwprofile.offload_dual(hwprofile.load())
    else:
        dual = OFFLOAD_DUAL
    kv = cfg.layer_kv_bytes(ctx) * seqs
    head_dec = head_decode_bytes(cm, scratch // 2)
    if not gpus:
        return Plan(ctx, [], [], "", "", None, fits=False, message="no GPU selected")
    bad = [g for g in gpus if not g.supported]
    if bad:
        return Plan(ctx, [], [], "", "", None, fits=False,
                    message="; ".join(f"cuda:{g.index} {g.name} ({g.arch}): {g.note}" for g in bad))
    devs = [f"cuda:{g.index}" for g in gpus]
    cap = {f"cuda:{g.index}": g.usable for g in gpus}

    def attempt(offload: bool, head_dev: str | None = None) -> Plan:
        used = {d: WORKSPACE + scratch for d in devs}
        last = head_dev or devs[-1]
        used[last] += head + head_dec + (embed if cfg.tie else 0)
        embed_dev = last if cfg.tie else ("host" if offload else devs[0])
        if embed_dev == devs[0] and not cfg.tie:
            used[devs[0]] += embed
        second = next((d for d in reversed(devs) if d != last), None) if dual else None
        comp = [last] + ([second] if second else [])        # GPUs that run offloaded layers
        def cdev(i): return comp[i % len(comp)]
        if offload:     # staging slots: two on one compute GPU, one each on two (more slots cost resident layers)
            for c in comp:
                used[c] += 2 * max(layer) // len(comp)
        place, gi = [], 0

        def settle():
            # an offloaded layer's KV lives on its compute GPU; evict resident layers there until it fits.
            # An evicted layer's KV moves to its own compute GPU, which may then overflow in turn.
            moved = True
            while moved:
                moved = False
                for c in comp:
                    while used[c] > cap[c] and c in place:
                        j = len(place) - 1 - place[::-1].index(c)
                        place[j] = "host"; used[c] -= layer[j] + kv; used[cdev(j)] += kv
                        moved = True
        for i in range(cfg.layers):
            while gi < len(devs) and used[devs[gi]] + layer[i] + kv > cap[devs[gi]]:
                gi += 1
            if gi < len(devs):
                place.append(devs[gi]); used[devs[gi]] += layer[i] + kv
            else:
                place.append("host")
                if offload:
                    used[cdev(i)] += kv
                    settle()
        nh = place.count("host")
        p = Plan(ctx, [g.index for g in gpus], place, embed_dev, last, last if nh else None, used, cap,
                 host_bytes=sum(l for l, d in zip(layer, place) if d == "host") + (embed if embed_dev == "host" else 0),
                 weights_bytes=sum(layer) + embed + head, kv_bytes=kv * cfg.layers,
                 compute_host2=second if nh and offload else None)
        if nh and (not offload or any(used[c] > cap[c] for c in comp)):
            p.fits = False
        return p

    # head (final norm + lm_head) on the GPU that runs the last layer: try the GPUs in order
    for hd in devs:
        p = attempt(False, hd)
        if p.fits and "host" not in p.layers and p.layers[-1] == hd:
            p.message = "fits in VRAM"
            return p
    p = attempt(False)
    if p.fits and "host" not in p.layers:
        p.message = "fits in VRAM"
        return p
    if not allow_offload:
        p.fits = False
        p.message = "does not fit in VRAM (enable host offload or reduce context)"
        return p
    p = attempt(True)
    if not p.fits:
        p.message = "does not fit even with host offload (KV of offloaded layers must fit on the compute GPU)"
    else:
        p.message = f"{p.layers.count('host')} layers offloaded to host memory (PCIe-bound)"
    return p

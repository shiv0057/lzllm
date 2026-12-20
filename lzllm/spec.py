"""Speculative decoding (spec/SPEC_46_speculative_decoding.md): the n-gram drafter and the acceptance rule.

A round verifies the drafted tokens d1..dk after the known token x0 with one forward of k + 1 tokens; logits row i
is the distribution after token i. Greedy: accept while argmax(row i) == d(i+1). Sampling: accept d(i+1) with
probability P_i(d(i+1)); on a rejection draw from P_i without d(i+1), renormalised (the draft is a single token,
so this is standard rejection sampling and the output distribution is P). One host sync per round.
"""
from __future__ import annotations

import os

import torch

ENABLED = os.environ.get("LZLLM_SPEC", "1") != "0"
K_MAX = int(os.environ.get("LZLLM_SPEC_K", "7"))                      # draft tokens per round (forward of <= 8)
_ng = os.environ.get("LZLLM_SPEC_NGRAM", "4,2").split(",")
N_MAX, N_MIN = int(_ng[0]), int(_ng[-1])


class NGram:
    """Prompt-lookup drafter: the continuation of the most recent earlier occurrence of the context's last n tokens
    (longest n first, N_MAX..N_MIN). An n-gram enters the table once the token after it is known, so a lookup
    never finds the context's own end."""

    def __init__(self, tokens: list[int], n_max: int = N_MAX, n_min: int = N_MIN):
        self.n_max, self.n_min = n_max, n_min
        self.ctx: list[int] = []
        self.tab: dict[int, dict[tuple, int]] = {n: {} for n in range(n_min, n_max + 1)}
        self.extend(tokens)

    def push(self, t: int) -> None:
        c = self.ctx
        c.append(t)
        last = len(c) - 1                       # the n-grams ending just before t now have a follower
        for n, tab in self.tab.items():
            if last >= n:
                tab[tuple(c[last - n: last])] = last

    def extend(self, ts) -> None:
        for t in ts:
            self.push(t)

    def propose(self, k: int) -> tuple[list[int], int]:
        """(up to k drafted tokens, the matched n-gram length); ([], 0) without a match."""
        c, L = self.ctx, len(self.ctx)
        if k <= 0:
            return [], 0
        for n in range(self.n_max, self.n_min - 1, -1):
            if L >= n:
                p = self.tab[n].get(tuple(c[L - n:]))
                if p is not None:
                    return c[p: p + k], n
        return [], 0


class Policy:
    """How many of the drafted tokens to verify. With per-token acceptance alpha (estimated per matched n-gram
    length: decayed counts with a uniform prior, so an unused length drifts back to 0.5 and gets tried again) a
    draft of k yields E_k = 1 + alpha + .. + alpha^k tokens for a forward of k + 1 tokens costing c(k + 1) times
    one token (measured on this engine, `costs`); verify the k that maximises E_k / c(k + 1), none if no k beats
    plain decoding (k = 0: 1 / 1)."""
    DECAY = 0.95

    def __init__(self, costs: dict[int, float]):
        ts = sorted(costs)
        self.c = [1.0] * (K_MAX + 2)
        for t in range(1, K_MAX + 2):            # linear between the measured sizes
            lo = max((x for x in ts if x <= t), default=ts[0])
            hi = min((x for x in ts if x >= t), default=ts[-1])
            self.c[t] = costs[lo] if lo == hi else costs[lo] + (costs[hi] - costs[lo]) * (t - lo) / (hi - lo)
        self.stats: dict[int, list[float]] = {}  # n -> [accepted, rejected] (decayed)

    def alpha(self, n: int) -> float:
        s, f = self.stats.get(n, (0.0, 0.0))
        return (s + 1) / (s + f + 2)

    def choose(self, n: int, avail: int) -> int:
        a, best, k_best, e = self.alpha(n), 1.0, 0, 1.0
        for k in range(1, min(avail, K_MAX) + 1):
            e += a ** k
            if e / self.c[k + 1] > best:
                best, k_best = e / self.c[k + 1], k
        return k_best

    def update(self, n: int, k: int, accepted: int) -> None:
        for st in self.stats.values():
            st[0] *= self.DECAY
            st[1] *= self.DECAY
        if k:
            st = self.stats.setdefault(n, [0.0, 0.0])
            st[0] += accepted
            st[1] += accepted < k


class NonFiniteLogits(FloatingPointError):
    """The model produced NaN / inf logits: the request fails (the engine and its other requests go on)."""

    def __init__(self):
        super().__init__("the model produced NaN/inf logits (numerical failure in the forward pass)")


def multinomial(P: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """torch.multinomial(P, 1)[..., 0] that never trips its device-side assert: on ROCm an invalid row (NaN, inf,
    negative, zero sum: NaN logits) aborts the whole process at the next sync. Bad rows draw token 0; callers
    check the logits (finite()) in the same host fetch and raise NonFiniteLogits."""
    P = torch.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0)
    bad = (P.sum(-1) <= 0).to(P.dtype)
    P = P.clone()
    P[..., 0] += bad
    return torch.multinomial(P, 1, generator=gen)[..., 0]


def finite(logits: torch.Tensor) -> torch.Tensor:
    """0-d long: 1 if every logit is finite (max propagates NaN; inf is not finite)."""
    return torch.isfinite(logits.max()).long()


def probs(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    """Full-vocabulary sampling distribution of logits [T, V] (fp32), the same processing as Engine.sample:
    / temperature, the top_k largest, then the smallest set with cumulative probability >= top_p."""
    lg = logits / temperature
    V = lg.shape[-1]
    if top_k <= 0 and top_p >= 1.0:
        return torch.softmax(lg, -1)
    if top_k > 0:
        v, i = torch.topk(lg, min(top_k, V), dim=-1)
    else:
        v, i = torch.sort(lg, dim=-1, descending=True)
    pr = torch.softmax(v, -1)
    if top_p < 1.0:
        cum = torch.cumsum(pr, -1)
        pr = pr * (cum - pr < top_p)
        pr = pr / pr.sum(-1, keepdim=True)
    return torch.zeros_like(lg).scatter_(-1, i, pr)


def verify(logits: torch.Tensor, draft: list[int], temperature: float, top_k: int, top_p: float,
           gen: torch.Generator | None = None) -> tuple[int, int]:
    """logits [k + 1, V] of a verification forward, draft [k] -> (accepted count a, the token after them).
    gen: the request's random generator (None: torch's global one)."""
    k = len(draft)
    if temperature <= 0:
        *g, ok = torch.cat([logits.argmax(-1), finite(logits).view(1)]).tolist()
        if not ok:
            raise NonFiniteLogits()
        a = 0
        while a < k and g[a] == draft[a]:
            a += 1
        return a, g[a]
    P = probs(logits, temperature, top_k, top_p)
    d = torch.tensor(draft, dtype=torch.long, device=P.device)
    rows = torch.arange(k, device=P.device)
    acc = torch.rand(k, device=P.device, generator=gen) < P[rows, d]
    R = P[:k].clone()
    R[rows, d] = 0.0
    s = R.sum(-1, keepdim=True)
    R = torch.where(s > 0, R / s.clamp_min(1e-30), P[:k])      # all mass on the draft: never rejected
    r = multinomial(R, gen)
    f = multinomial(P[k:], gen)
    *out, ok = torch.cat([acc.long(), r, f, finite(logits).view(1)]).tolist()
    if not ok:
        raise NonFiniteLogits()
    a = next((i for i in range(k) if not out[i]), k)
    return a, (out[k + a] if a < k else out[2 * k])

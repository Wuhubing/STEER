"""Trace-driven replay of one layer stream (and per-document helpers).

Replays a fixed selection trace: changing the eviction policy never changes which pages the selector picks
(selection does not depend on cache contents; every selected page must be resident). Scores are read as Python
floats (``scores[t].tolist()``), so every policy's arithmetic is float64 and independent of the NumPy version.
Carried over unchanged from kvpolicy.simulate at evidence-v4@e70636c.
"""
from collections import defaultdict, deque

import numpy as np

from .policies import POLICIES
from .trace import check_ranked, check_scores

COMPACT_EXACT = ("lru", "fifo", "lfu", "lru2", "arc", "random", "sieve", "s3fifo", "score", "infllm", "infllm_eq1",
                 "infllm_lrus", "belady", ("ema", "signal in {z, raw, rank}"), ("powerlaw", 'zero="kth"'))
"""Policies whose replay on the compact (eligible-sparse) format equals the dense replay exactly (tested in
tests/test_compact_format.py). Not exact: ema(signal="allrank"), arkvale, dsum, powerlaw(zero="median"/"min")."""


def future_uses(ranked):
    fut = defaultdict(deque)
    for t, row in enumerate(ranked):
        for p in row:
            fut[p].append(t)
    return fut


def simulate(ranked, scores, B, name, *, on_evict=None, attn=None, **params):
    """Replay one layer stream. ranked: [T, K] ints; scores: [T, P] or None; attn: optional [T, K]
    attention mass aligned with ranked (policies read it as self.arow).
    Returns dict(accesses, misses, compulsory). on_evict(t, victims, policy) is optional."""
    R = check_ranked(ranked)
    if scores is not None:
        scores = np.asarray(scores)
        check_scores(R, scores)
    rows = [tuple(int(p) for p in r if p >= 0) for r in R]
    K = max(len(r) for r in rows)
    if B < K:
        raise ValueError("budget below K")
    cls = POLICIES[name]
    if name == "belady" or getattr(cls, "needs_future", False):
        params["future"] = future_uses(rows)
    if name == "arc" or getattr(cls, "needs_budget", False):
        params["B"] = B
    pol = cls(K, **params)
    if cls.needs_scores and scores is None:
        raise ValueError(f"{name} needs scores")
    res, seen = set(), set()
    acc = miss = 0
    for t, row in enumerate(rows):
        srow = scores[t].tolist() if cls.needs_scores else None
        if attn is not None:
            pol.arow = [float(x) for x in attn[t][:len(row)]]
        pol.begin(t, row, srow)
        sel = set(row)
        hits = sel & res
        misses = sel - hits
        n = len(res) + len(misses) - B
        if n > 0:
            victims = pol.evict(res - sel, n)
            if on_evict is not None:
                on_evict(t, victims, pol)
            for v in victims:
                res.discard(v)
                pol.dropped(v)
        res |= sel
        pol.admit(hits, misses)
        assert len(res) <= B
        acc += len(sel)
        miss += len(misses)
        seen |= sel
    return dict(accesses=acc, misses=miss, compulsory=len(seen))


def doc_counts(ranked, scores, budgets, name, layers=None, **params):
    """{layer: counts} for one document ranked [T, L, K], scores [T, L, P]; budgets may be an int or {layer: B}."""
    out = {}
    L = ranked.shape[1]
    for l in (range(L) if layers is None else layers):
        B = budgets[l] if isinstance(budgets, dict) else budgets
        out[l] = simulate(ranked[:, l], None if scores is None else scores[:, l], B, name, **params)
    return out

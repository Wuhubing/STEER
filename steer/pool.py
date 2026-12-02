"""Global slot pool across layers (STEER-Pool / the "P4" candidate) and its global LRU / Bélády anchors.

One pool of ``total`` (= L * B) slots is shared by all layers of a request. Layers are served one at a time in
(step, layer) order, u = t * L + l. At (t, l) the selected pages of layer l must be resident; the victim is the
resident page of *any* layer with the smallest key:

    lru     (last use u, layer, page)
    belady  (-next use u', layer, page)          next use in global (step, layer) order; no next use = +inf
    ema     (v + beta * m_layer, last use u, layer, page)

v is an EMA (alpha) of the page's per-step signal, updated for every resident page of layer l before eviction; a newly
admitted page starts at its current signal. m_layer is the layer's running miss rate, m <- 0.99 m + 0.01 (misses /
selected), updated after the layer is served. Signals:

    "allrank"  mid-rank percentile of the page's score among all finite scores of its layer at this step
               (steer.policies._allrank). This is the FROZEN P4 rule of the third preregistration
               (alpha 0.5; beta 0.5 for 0.6B B=96, 2.0 for 0.6B B=128, 2.0 for 8B).
    "z"        (s - s_K) / (s_1 - s_K + 1e-6); dev grid only (not frozen).

The rule and tie-breaks are those of analysis_v3/c4_alloc.pool_run at evidence-v4@e70636c; ``online_run`` from the
same file (online ghost-driven reallocation, known bug) is deliberately NOT included.

Floating-point semantics (why this file spells out dtypes)
----------------------------------------------------------
The research code evaluated the z signal as scalar arithmetic on a float32 score row, e.g.
``(srow[p] - kth) / (top - kth + 1e-6)``. The result type of ``np.float32 <op> python float`` changed between NumPy 1.x
(value-based casting: the result is float64) and NumPy 2.x (NEP 50: a Python float is "weak", the result stays float32).
All committed evidence was produced with NumPy 2.4.6 (Python 3.11.18), i.e. NEP 50 semantics. This module therefore
writes every float32 step explicitly with ``F32(...)`` so that the z path gives the NumPy-2 result on NumPy 1.24+ too.

The "allrank" path (the frozen P4 rule) is pure Python float64 in both the research code and here (the percentile is a
Python float, alpha / beta / m are Python floats), so it never depended on the NumPy version.
"""
import heapq
import math
from collections import defaultdict

import numpy as np

from .policies import _allrank

F32 = np.float32
_EPS32 = F32(1e-6)   # NEP 50 casts the Python literal 1e-6 to float32 before adding it to a float32


def _z32(srow, p, kth, top):
    """z signal in float32, exactly as NumPy 2 (NEP 50) evaluates the research expression
    ``(srow[p] - kth) / (top - kth + 1e-6)`` on a float32 row:

        num = f32(srow[p]) - f32(kth)            float32 - float32 -> float32
        den = (f32(top) - f32(kth)) + f32(1e-6)  float32 + weak Python float -> float32
        z   = num / den                          float32 / float32 -> float32
    """
    num = F32(srow[p]) - kth                     # float32
    den = (top - kth) + _EPS32                   # float32
    return num / den                             # float32


def pool_run(R, S, total, kind, alpha=0.5, signal="z", beta=0.0):
    """Replay one document R [T, L, K] (-1 = padding), S [T, L, P] with one pool of ``total`` slots.
    kind: "lru" | "belady" | "ema". Returns (misses, accesses).

    S is cast to float32 first (traces store float16 scores; steer.trace.load returns float32, as the research
    loader did), so the float32 semantics below hold for any input dtype."""
    if kind not in ("lru", "belady", "ema"):
        raise ValueError(f"unknown pool kind {kind!r}")
    if signal not in ("z", "allrank"):
        raise ValueError(f"unknown pool signal {signal!r}")
    S = np.asarray(S, dtype=np.float32)
    T, L, _ = R.shape
    rows = [[tuple(int(p) for p in R[t, l] if p >= 0) for l in range(L)] for t in range(T)]
    res = set()                        # resident (layer, page)
    last = {}                          # (layer, page) -> last use u
    val = [dict() for _ in range(L)]   # per layer: page -> EMA value (np.float32 for "z", Python float for "allrank")
    mr = [0.0] * L                     # running miss rate per layer (Python float)
    fut = None
    if kind == "belady":
        fut = defaultdict(list)
        for t in range(T - 1, -1, -1):
            for l in range(L - 1, -1, -1):
                for p in rows[t][l]:
                    fut[l, p].append(t * L + l)   # popped from the end = next use first

    a32 = F32(alpha)                   # NEP 50: alpha * f32 -> f32(alpha) * f32
    b32 = F32(1 - alpha)               #         (1 - alpha) is computed in float64, then cast to float32

    def signal_of(srow, p, kth, top, table):
        if signal == "z":
            return _z32(srow, p, kth, top)                       # np.float32
        return _allrank(table, float(srow[p]))                   # Python float (float64)

    miss = acc = 0
    for t in range(T):
        for l in range(L):
            row = rows[t][l]
            srow = S[t, l]
            table = None
            if kind == "ema":
                kth, top = F32(srow[row[-1]]), F32(srow[row[0]])
                if signal == "allrank":
                    table = np.sort(srow[np.isfinite(srow)].astype(np.float64))
                vl = val[l]
                for p in vl:
                    x = signal_of(srow, p, kth, top, table)
                    if signal == "z":
                        vl[p] = a32 * vl[p] + b32 * x              # float32 * float32 + float32 * float32 -> float32
                    else:
                        vl[p] = alpha * vl[p] + (1 - alpha) * x    # Python float arithmetic (float64)
            sel = {(l, p) for p in row}
            hits = sel & res
            misses = sel - hits
            n = len(res) + len(misses) - total
            if n > 0:
                cands = res - sel
                if kind == "lru":
                    key = lambda q: (last[q], q[0], q[1])  # noqa: E731
                elif kind == "belady":
                    key = lambda q: (-(fut[q][-1] if fut[q] else math.inf), q[0], q[1])  # noqa: E731
                elif signal == "z":
                    # NEP 50: f32 value + weak Python float (beta * m, computed in float64) -> float32
                    key = lambda q: (val[q[0]][q[1]] + F32(beta * mr[q[0]]), last[q], q[0], q[1])  # noqa: E731
                else:
                    key = lambda q: (val[q[0]][q[1]] + beta * mr[q[0]], last[q], q[0], q[1])  # noqa: E731
                for v in heapq.nsmallest(n, cands, key=key):
                    res.discard(v)
                    last.pop(v, None)
                    val[v[0]].pop(v[1], None)
            res |= sel
            for q in sel:
                last[q] = t * L + l
                if kind == "belady":
                    fut[q].pop()
            if kind == "ema":
                for q in misses:
                    p = q[1]
                    val[l][p] = signal_of(srow, p, kth, top, table)
            mr[l] = 0.99 * mr[l] + 0.01 * (len(misses) / len(row))
            miss += len(misses)
            acc += len(row)
    return miss, acc


FROZEN_P4 = {("Qwen3-0.6B", 96): 0.5, ("Qwen3-0.6B", 128): 2.0, ("Qwen3-8B", 96): 2.0, ("Qwen3-8B", 128): 2.0}
"""Frozen beta of the P4 pool (signal "allrank", alpha 0.5), from the third preregistration (evidence/prereg)."""

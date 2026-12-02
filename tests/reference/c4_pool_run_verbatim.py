"""Verbatim copy of ``pool_run`` from analysis_v3/c4_alloc.py at evidence-v4@e70636c (test reference only).

Kept byte-for-byte (apart from this header and the import of ``_allrank``) so that tests can check that
steer.pool.pool_run makes the same decisions as the code that produced the committed evidence. The research code's
float semantics follow the installed NumPy: with NumPy >= 2 (NEP 50, the evidence environment) the z signal is float32;
with NumPy 1.x it is promoted to float64. ``online_run`` from the same file is intentionally not copied.
"""
import heapq
import math
from collections import defaultdict

import numpy as np

from steer import policies as kp   # provides kp._allrank, as kvpolicy did


def pool_run(R, S, total, kind, alpha=0.5, signal="z", beta=0.0):
    """Global pool of `total` slots over all layers. kind: lru | belady | ema."""
    T, L, _ = R.shape
    rows = [[tuple(int(p) for p in R[t, l] if p >= 0) for l in range(L)] for t in range(T)]
    res = set()                   # (l, p)
    last = {}
    val = [dict() for _ in range(L)]   # per layer: page -> EMA value
    mr = [0.0] * L
    fut = None
    if kind == "belady":
        fut = defaultdict(list)
        for t in range(T - 1, -1, -1):
            for l in range(L - 1, -1, -1):
                for p in rows[t][l]:
                    fut[l, p].append(t * L + l)   # popped from the end = next use first
    miss = acc = 0
    for t in range(T):
        for l in range(L):
            row = rows[t][l]
            if kind == "ema":
                srow = S[t, l]
                kth, top = srow[row[-1]], srow[row[0]]
                if signal == "allrank":
                    table = np.sort(srow[np.isfinite(srow)].astype(np.float64))
                vl = val[l]
                for p in vl:
                    x = ((srow[p] - kth) / (top - kth + 1e-6) if signal == "z"
                         else kp._allrank(table, float(srow[p])))
                    vl[p] = alpha * vl[p] + (1 - alpha) * x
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
                srow = S[t, l]
                kth, top = srow[row[-1]], srow[row[0]]
                for q in misses:
                    p = q[1]
                    val[l][p] = ((srow[p] - kth) / (top - kth + 1e-6) if signal == "z"
                                 else kp._allrank(table, float(srow[p])))
            mr[l] = 0.99 * mr[l] + 0.01 * (len(misses) / len(row))
            miss += len(misses)
            acc += len(row)
    return miss, acc

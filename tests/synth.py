"""Synthetic Quest-like traces shared by the tests (migrated from the research test suite)."""
import numpy as np


def synthetic_eligible(T=120, P=60, K=8, seed=0):
    """Single layer: noisy scores around a fixed base; pages become eligible over time (tests/test_kvpolicy.py)."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=P)
    ranked, scores = [], []
    for t in range(T):
        s = base + 0.7 * rng.normal(size=P)
        s[min(P, 20 + t // 3):] = np.nan
        valid = np.flatnonzero(~np.isnan(s))
        order = valid[np.argsort(-s[valid], kind="stable")][:K]
        ranked.append(order)
        scores.append(s)
    return np.array(ranked), np.array(scores, dtype=np.float32)


def synthetic(seed=0, T=120, P0=30, K=8, drift=0.15):
    """Single layer: scores follow a slow random walk; ranked = top-K by score (tests/test_kvpolicy_v2.py)."""
    rng = np.random.default_rng(seed)
    P = P0 + T
    base = rng.normal(0, 1, P)
    S = np.full((T, P), np.nan, np.float32)
    R = np.zeros((T, K), np.int64)
    for t in range(T):
        n = P0 + t
        base[:n] += rng.normal(0, drift, n)
        S[t, :n] = base[:n] + rng.normal(0, 0.3, n)
        R[t] = np.argsort(-S[t, :n], kind="stable")[:K]
    return R, S


TRACES = [synthetic(s) for s in range(3)]


def multilayer(L=3, seed=0, T=80, P0=60, K=8):
    """[T, L, K] / [T, L, P] built from independent single-layer walks (tests/test_c4_alloc.py)."""
    layers = [synthetic(seed=seed * 10 + l, T=T, P0=P0, K=K) for l in range(L)]
    R = np.stack([x[0] for x in layers], 1)
    S = np.stack([x[1] for x in layers], 1).astype(np.float32)
    return R, S

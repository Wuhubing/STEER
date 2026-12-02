"""Second-batch baselines: invariants, reductions to existing policies, classic single-access references.
(Migrated from tests/test_kvpolicy_v2.py at evidence-v4@e70636c; tests of removed exploratory classes -- lazy EMA,
Holt, CO2, the unfixed S3-FIFO -- were dropped.)"""
import random
from collections import OrderedDict

import numpy as np
import pytest

from steer import policies as kp
from steer import policies as k2
from steer.simulate import simulate
from synth import TRACES

NEW = {"random": {}, "arkvale": {}, "infllm_eq1": {}, "infllm_lrus": {}, "sieve": {}, "s3fifo": {}, "powerlaw": {}}
VARIANTS = [dict(normalize=True), dict(zero="median"), dict(zero="min"), dict(shift=1.0),
            dict(normalize=True, zero="min"), dict(gamma=0.5, normalize=True)]


@pytest.mark.parametrize("name", sorted(NEW))
@pytest.mark.parametrize("B", [8, 12, 20])
def test_bounded_by_belady_and_counts(name, B):
    for R, S in TRACES:
        c = simulate(R, S, B, name, **NEW[name])
        opt = simulate(R, S, B, "belady")
        assert c["accesses"] == opt["accesses"] and c["compulsory"] == opt["compulsory"]
        assert opt["misses"] <= c["misses"] <= c["accesses"]


@pytest.mark.parametrize("kw", VARIANTS)
@pytest.mark.parametrize("B", [8, 20])
def test_powerlaw_variants_bounded(kw, B):
    for R, S in TRACES:
        c = simulate(R, S, B, "powerlaw", **kw)
        opt = simulate(R, S, B, "belady")
        assert c["accesses"] == opt["accesses"] and opt["misses"] <= c["misses"]


def same(a, b, B, ka=None, kb=None):
    for R, S in TRACES:
        assert simulate(R, S, B, a, **(ka or {})) == simulate(R, S, B, b, **(kb or {}))


@pytest.mark.parametrize("B", [9, 16])
def test_reductions(B):
    same("powerlaw", "powerlaw", B, dict(gamma=1.0), dict(gamma=1.0, normalize=False, zero="kth", shift=0.0))
    same("arkvale", "score", B, dict(sink=0, win=0))
    same("infllm_eq1", "infllm", B, dict(decay=0.9), dict(decay=0.9))


def test_lrus_differs_from_eq1_only_through_reset():
    R, S = TRACES[1]
    # with decay 0 both keep only this step's mass for selected pages and 0 for the rest
    assert simulate(R, S, 12, "infllm_lrus", decay=0.0) == simulate(R, S, 12, "infllm_eq1", decay=0.0)


def test_true_mass_is_used():
    # all mass on the K-th (last) selected page: the opposite of the softmax proxy, so results differ
    diffs = 0
    for R, S in TRACES:
        A = np.zeros(R.shape, np.float32)
        A[:, -1] = 1.0
        for B in (10, 12, 16):
            with_attn = simulate(R, S, B, "infllm_eq1", attn=A, decay=0.5)
            proxy = simulate(R, S, B, "infllm_eq1", decay=0.5)
            assert with_attn["accesses"] == proxy["accesses"]
            diffs += with_attn["misses"] != proxy["misses"]
    assert diffs > 0


def test_step_mass_reads_the_trace_row():
    R, S = TRACES[0]
    seen = []

    def cb(t, victims, pol):
        seen.append((list(pol.ranked), dict(pol.share)))
    A = np.tile(np.arange(R.shape[1], dtype=np.float32), (R.shape[0], 1))
    simulate(R, S, 10, "infllm_eq1", attn=A, decay=0.5, on_evict=cb)
    assert seen
    for ranked, share in seen:
        assert share == {p: float(i) for i, p in enumerate(ranked)}


def test_random_seeds_reproducible():
    R, S = TRACES[2]
    assert simulate(R, S, 12, "random", seed=3) == simulate(R, S, 12, "random", seed=3)


def test_arkvale_never_evicts_pinned_when_others_available():
    R, S = TRACES[0]
    seen = []

    def cb(t, victims, pol):
        cands_unpinned = True
        for v in victims:
            seen.append(v in pol.pinned)
    simulate(R, S, 16, "arkvale", on_evict=cb, sink=2, win=2)
    assert seen and not any(seen)


# ---- classic references for single-access streams (K = 1): our batched adaptation must agree ----

def sieve_ref(stream, B):
    q, vis, hand, miss = [], {}, 0, 0
    for x in stream:
        if x in vis:
            vis[x] = True
            continue
        miss += 1
        if len(q) == B:
            while True:
                if hand >= len(q):
                    hand = 0
                y = q[hand]
                if vis[y]:
                    vis[y] = False
                    hand += 1
                else:
                    del q[hand]
                    del vis[y]
                    break
        q.append(x)
        vis[x] = False
    return miss


def s3fifo_ref(stream, B, small=0.1):
    """S3-FIFO, SOSP 2023 Algorithm 1, written line by line for a single-access stream."""
    S, M, G, f = OrderedDict(), OrderedDict(), OrderedDict(), {}
    miss = 0

    def evict_m():
        evicted = False
        while not evicted and len(M) > 0:
            t = next(iter(M))            # tail = oldest
            if f[t] > 0:
                M.move_to_end(t)         # insert t to head of M
                f[t] -= 1
            else:
                del M[t], f[t]
                evicted = True

    def evict_s():
        evicted = False
        while not evicted and len(S) > 0:
            t = next(iter(S))
            if f[t] > 1:
                M[t] = None
                if len(M) >= (1 - small) * B:
                    evict_m()
            else:
                G[t] = None
                while len(G) > (1 - small) * B:
                    G.popitem(last=False)
                del f[t]
                evicted = True
            del S[t]

    def evict():
        if len(S) >= small * B:
            evict_s()
        else:
            evict_m()

    for x in stream:
        if x in S or x in M:
            f[x] = min(f[x] + 1, 3)
            continue
        miss += 1
        while len(S) + len(M) >= B:
            evict()
        if x in G:
            del G[x]
            M[x] = None
        else:
            S[x] = None
        f[x] = 0
    return miss


def skewed(seed, n=600, m=40):
    rng = random.Random(seed)
    return [int(rng.paretovariate(1.2)) % m for _ in range(n)]


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("B", [2, 4, 10, 20, 50])
def test_sieve_and_s3fifo_match_classic_on_single_access(seed, B):
    stream = skewed(seed, n=1500, m=120)  # skewed stream with reuse
    R = np.array(stream)[:, None]
    assert simulate(R, None, B, "sieve")["misses"] == sieve_ref(stream, B)
    assert simulate(R, None, B, "s3fifo")["misses"] == s3fifo_ref(stream, B)


def _history(R, S, gamma, **kw):
    """Run PowerLawDecay and record, for every resident at every eviction, the mixture value and the signal
    history since admission."""
    hist, out = {}, []

    def cb(t, victims, pol):
        for p in pol.acc:
            out.append((pol.value(p), list(hist[p]), pol))

    class Rec(k2.PowerLawDecay):
        def begin(self, t, ranked, srow):
            super().begin(t, ranked, srow)
            for p in self.acc:
                hist[p].append(self.x(p))

        def admit(self, hits, misses):
            super().admit(hits, misses)
            for p in misses:
                hist[p] = [self.x(p)]

    kp.POLICIES["_rec"] = Rec
    try:
        simulate(R, S, 12, "_rec", on_evict=cb, gamma=gamma, **kw)
    finally:
        del kp.POLICIES["_rec"]
    return out


@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("kw", [{}, dict(zero="min"), dict(normalize=True)])
def test_powerlaw_matches_direct_sum(gamma, kw):
    R, S = TRACES[0]
    rows = _history(R, S, gamma, **kw)
    assert rows
    for v, xs, pol in rows:
        exact = k2.powerlaw_direct(xs, gamma)
        bound = pol.err * k2.powerlaw_direct([abs(x) for x in xs], gamma) + 1e-9
        if kw.get("normalize"):
            wsum = k2.powerlaw_direct([1.0] * len(xs), gamma)
            exact /= wsum
            # numerator and denominator each within err (relative): |v - exact| <= 2 err/(1-err) * mean|x|
            bound = 2 * pol.err / (1 - pol.err) * k2.powerlaw_direct([abs(x) for x in xs], gamma) / wsum + 1e-9
        assert abs(v - exact) <= bound


def test_powerlaw_direct_reference():
    assert k2.powerlaw_direct([1.0, 2.0, 3.0], 1.0) == pytest.approx(1 / 3 + 2 / 2 + 3 / 1)


@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0])
def test_powerlaw_fit(gamma):
    rates, w, err = k2.powerlaw_mixture(gamma)
    assert (w >= 0).all()
    assert err < 0.25  # max relative error over ages 0..1023 (reported in results)

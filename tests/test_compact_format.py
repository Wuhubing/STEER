"""Lossless eligible-sparse compact format: on random multi-layer traces (with exact score ties and -0.0 scores), every
replay listed in steer.simulate.COMPACT_EXACT and the z-signal / LRU / Belady pools give exactly the same counts on the
compact form as on the original dense form, and the stored scores are bit-identical."""
import numpy as np
import pytest

from steer.pool import pool_run
from steer.simulate import simulate
from steer.trace import (COMPACT_FORMAT, check_ranked, first_selected, load_compact, load_trace, save_compact,
                         to_compact)


def random_trace(seed, T=70, L=3, K=6, P0=12, ties=False, neg_zero=False, dtype=np.float16, pad_early=False):
    """Pages complete over time (NaN before); each step selects the top-K completed pages by score (stable order)."""
    rng = np.random.default_rng(seed)
    P = P0 + T
    R = np.full((T, L, K), -1, np.int64)
    S = np.full((T, L, P), np.nan, np.float32)
    for l in range(L):
        base = rng.normal(0, 1, P)
        for t in range(T):
            n = (3 if pad_early and t < 4 else P0) + t
            base[:n] += rng.normal(0, 0.15, n)
            row = base[:n] + rng.normal(0, 0.4, n)
            if ties:
                row = np.round(row * 2) / 2            # many exact ties (also among selected pages)
            if neg_zero:
                row[np.abs(row) < 0.3] = -0.0          # signed zeros
            S[t, l, :n] = row
            top = np.argsort(-S[t, l, :n], kind="stable")[:K]
            R[t, l, :len(top)] = top
    return R, S.astype(dtype)


TRACES = [random_trace(0), random_trace(1, ties=True), random_trace(2, neg_zero=True),
          random_trace(3, ties=True, neg_zero=True), random_trace(4, ties=True, pad_early=True),
          random_trace(5, neg_zero=True, dtype=np.float32)]
SINGLE = ["lru", "fifo", "lfu", "lru2", "arc", "random", "sieve", "s3fifo", "score", "infllm", "infllm_eq1",
          "infllm_lrus", "belady"]
PARAM = [("ema", dict(alpha=0.5)), ("ema", dict(alpha=0.0)), ("ema", dict(alpha=0.7, mode="selected")),
         ("ema", dict(alpha=0.5, signal="raw")), ("ema", dict(alpha=0.5, signal="rank")),
         ("powerlaw", dict(gamma=1.0, normalize=True)), ("powerlaw", dict(gamma=0.5)),
         ("infllm_eq1", dict(decay=0.3)), ("random", dict(seed=3))]


def dense_and_compact(R, S):
    ct = to_compact(R, S, "test/doc")
    Rc, Sc, _ = ct.dense()
    return ct, R, S.astype(np.float32), Rc, Sc


@pytest.mark.parametrize("ti", range(len(TRACES)))
def test_scores_bit_identical_and_mapping(ti):
    R, S = TRACES[ti]
    ct = to_compact(R, S, "test/doc")
    assert ct.score_values.dtype == S.dtype
    T, L, _ = R.shape
    for l in range(L):
        ids = ct.orig_ids(l)
        assert (np.diff(ids) > 0).all()                         # monotone renumbering
        Rl = check_ranked(R[:, l])
        fs = first_selected(Rl, S.shape[2])
        assert np.array_equal(ids, np.flatnonzero(fs < T))      # exactly the pages ever selected
        valid = Rl >= 0
        assert np.array_equal(ids[ct.ranked[:, l].astype(np.int64)[valid]], Rl[valid])   # orig_page_ids round trip
        Sc = ct.layer_scores(l, dtype=S.dtype)
        for c, p in enumerate(ids):
            f = fs[p]
            a, b = S[f:, l, p], Sc[f:, c]
            u = np.uint16 if S.dtype == np.float16 else np.uint32
            assert np.array_equal(a.view(u), b.view(u))         # bit for bit, including -0.0
            assert np.isnan(Sc[:f, c]).all()
    if ti in (2, 3, 5):
        assert np.signbit(ct.score_values[ct.score_values == 0]).any()   # the trace really contains -0.0


@pytest.mark.parametrize("ti", range(len(TRACES)))
@pytest.mark.parametrize("B", [6, 9, 14])
def test_single_layer_replays_equal(ti, B):
    ct, R, S, Rc, Sc = dense_and_compact(*TRACES[ti])
    for l in range(R.shape[1]):
        for name, kw in [(n, {}) for n in SINGLE] + PARAM:
            a = simulate(R[:, l], S[:, l], B, name, **kw)
            b = simulate(Rc[:, l], Sc[:, l], B, name, **kw)
            assert a == b, (name, kw, l)


@pytest.mark.parametrize("ti", range(len(TRACES)))
@pytest.mark.parametrize("B", [6, 9, 14])
def test_single_layer_eviction_sequences_equal(ti, B):
    """Stronger than equal counts: the victims of every step map back to the same original pages."""
    ct, R, S, Rc, Sc = dense_and_compact(*TRACES[ti])
    for l in range(R.shape[1]):
        ids = ct.orig_ids(l)
        for name, kw in (("lru", {}), ("belady", {}), ("ema", dict(alpha=0.5))):
            seq_a, seq_b = [], []
            simulate(R[:, l], S[:, l], B, name, on_evict=lambda t, v, p: seq_a.append((t, sorted(v))), **kw)
            simulate(Rc[:, l], Sc[:, l], B, name,
                     on_evict=lambda t, v, p: seq_b.append((t, sorted(int(ids[c]) for c in v))), **kw)
            assert seq_a == seq_b, (name, l)


@pytest.mark.parametrize("ti", range(len(TRACES)))
@pytest.mark.parametrize("kind,kw", [("lru", {}), ("belady", {}), ("ema", dict(signal="z", beta=0.0)),
                                     ("ema", dict(signal="z", beta=0.5)), ("ema", dict(signal="z", beta=2.0, alpha=0.3))])
@pytest.mark.parametrize("B", [6, 8, 12])
def test_pool_equal(ti, kind, kw, B):
    ct, R, S, Rc, Sc = dense_and_compact(*TRACES[ti])
    total = B * R.shape[1]
    assert pool_run(R, S, total, kind, **kw) == pool_run(Rc, Sc, total, kind, **kw)


def test_allrank_is_not_supported_by_construction():
    """The all-page percentile reads never-selected pages, so the compact form may change it (documented limit)."""
    diffs = 0
    for R, S in TRACES:
        ct, R, S, Rc, Sc = dense_and_compact(R, S)
        for l in range(R.shape[1]):
            diffs += (simulate(R[:, l], S[:, l], 9, "ema", alpha=0.5, signal="allrank") !=
                      simulate(Rc[:, l], Sc[:, l], 9, "ema", alpha=0.5, signal="allrank"))
    assert diffs > 0


@pytest.mark.parametrize("compress", [True, False])
def test_save_load_round_trip(tmp_path, compress):
    R, S = TRACES[3]
    ct = to_compact(R, S, "gov_report/abc", layers=[0, 2], steps=slice(10, 60))
    path = tmp_path / "x.npz"
    save_compact(path, ct, compress=compress)
    back = load_compact(path)
    assert back.rid == "gov_report/abc" and back.step0 == 10 and list(back.layers) == [0, 2]
    for f in ("ranked", "page_offsets", "orig_page_ids", "first_step", "score_offsets"):
        assert np.array_equal(getattr(back, f), getattr(ct, f))
    assert np.array_equal(back.score_values.view(np.uint16), ct.score_values.view(np.uint16))
    Rd, Sd, rid = load_trace(path)
    assert rid == "gov_report/abc" and Rd.shape == (50, 2, R.shape[2])
    with np.load(path) as z:
        assert str(z["format"]) == COMPACT_FORMAT


def test_window_slice_is_a_cold_subtrace():
    """A cut window is replayed cold: eligibility restarts inside the window, and the replay equals a dense replay of
    the same window."""
    R, S = TRACES[1]
    w = slice(20, 50)
    ct = to_compact(R, S, "d", steps=w)
    Rc, Sc, _ = ct.dense()
    Rw, Sw = R[w], S[w].astype(np.float32)
    for l in range(R.shape[1]):
        for name, kw in (("lru", {}), ("belady", {}), ("ema", dict(alpha=0.5))):
            assert simulate(Rw[:, l], Sw[:, l], 9, name, **kw) == simulate(Rc[:, l], Sc[:, l], 9, name, **kw)
    assert pool_run(Rw, Sw, 27, "ema", signal="z", beta=0.5) == pool_run(Rc, Sc, 27, "ema", signal="z", beta=0.5)


def test_load_compact_rejects_corruption(tmp_path):
    R, S = TRACES[0]
    ct = to_compact(R, S, "d")
    ct.first_step = ct.first_step.copy()
    ct.first_step[0] += 1
    save_compact(tmp_path / "bad.npz", ct)
    with pytest.raises(ValueError):
        load_compact(tmp_path / "bad.npz")

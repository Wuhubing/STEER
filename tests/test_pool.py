"""steer.pool.pool_run: bounds, reductions, and decision-for-decision parity with the research code.

The research ``pool_run`` (tests/reference/c4_pool_run_verbatim.py, verbatim from evidence-v4@e70636c) evaluates the z
signal with NumPy's own scalar promotion rules. The committed evidence used NumPy 2.4.6 (NEP 50: float32). steer.pool
spells those float32 steps out explicitly, so:
  * with NumPy >= 2 both implementations must agree exactly for every signal;
  * with any NumPy the frozen P4 signal ("allrank", pure Python float64) must agree exactly.
"""
import numpy as np
import pytest

from reference.c4_pool_run_verbatim import pool_run as legacy_pool_run
from steer.pool import pool_run
from steer.simulate import simulate
from synth import multilayer
from test_pool_spec import trace as spec_trace

NUMPY2 = int(np.__version__.split(".")[0]) >= 2


def test_pool_bounds():
    R, S = multilayer(seed=2)
    T, L, K = R.shape
    comp = sum(len({int(p) for p in R[:, l].ravel()}) for l in range(L))
    m_big, acc = pool_run(R, S, 10 ** 6, "lru")
    assert m_big == comp and acc == T * L * K
    bel, _ = pool_run(R, S, 36, "belady")
    lru, _ = pool_run(R, S, 36, "lru")
    ema, _ = pool_run(R, S, 36, "ema", signal="allrank", beta=0.5)
    emz, _ = pool_run(R, S, 36, "ema", signal="z", beta=0.5)
    assert bel <= lru and bel <= ema and bel <= emz


def test_pool_belady_single_layer_matches_belady():
    R, S = multilayer(L=1, seed=3)
    m, _ = pool_run(R, S, 12, "belady")
    assert m == simulate(R[:, 0], None, 12, "belady")["misses"]


def test_pool_rejects_unknown_kind_and_signal():
    R, S = multilayer(L=1)
    with pytest.raises(ValueError):
        pool_run(R, S, 12, "fifo")
    with pytest.raises(ValueError):
        pool_run(R, S, 12, "ema", signal="raw")


PARITY = [("lru", {}), ("belady", {})] + [("ema", dict(signal=s, beta=b, alpha=a))
                                          for s in ("z", "allrank") for b in (0.0, 0.5, 2.0) for a in (0.5, 0.3)]
PARITY_TRACES = [multilayer(seed=s) for s in range(3)] + [spec_trace(4, ties=True), spec_trace(5, P0=3, ties=True)]


@pytest.mark.parametrize("ti", range(len(PARITY_TRACES)))
@pytest.mark.parametrize("kind,kw", PARITY)
@pytest.mark.parametrize("B", [9, 12, 16])
def test_parity_with_research_pool_run(ti, kind, kw, B):
    if kw.get("signal") == "z" and not NUMPY2:
        pytest.skip("research code promotes z to float64 on NumPy 1.x; steer pins the NumPy-2 (evidence) semantics")
    R, S = PARITY_TRACES[ti]
    total = B * R.shape[1]
    assert pool_run(R, S, total, kind, **kw) == legacy_pool_run(R, S, total, kind, **kw)


def test_z_values_are_float32():
    """The explicit F32 path must produce float32 EMA values (the evidence semantics), never float64."""
    from steer import pool as P
    srow = np.array([0.3, -0.0, 1.25, 0.7], np.float32)
    x = P._z32(srow, 1, np.float32(srow[1]), np.float32(srow[2]))
    assert isinstance(x, np.float32)
    assert x == np.float32(0.0)

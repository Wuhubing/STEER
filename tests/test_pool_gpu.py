"""evidence-v4 D2: the "pool" policy of gpu_bench_batch2 (one slot pool per request shared by all layers, frozen P4 rule)
makes exactly the replay's decisions (steer.pool.pool_run on the scores the run recorded; equal to the G1
single-request pool) and generates the same tokens as LRU. CUDA only."""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu   # deselected by default; run with: pytest -m gpu

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA unavailable", allow_module_level=True)

from steer.gpu import gpu_bench_batch2 as gb2  # noqa: E402
from steer.pool import pool_run  # noqa: E402
from test_gpu_bench_batch2 import model, prompts  # noqa: E402,F401


@pytest.mark.parametrize("budgets,beta,N", [([80, 72], 0.5, 2048), ([96, 96], 2.0, 2055), ([72, 72], 0.0, 2050)])
def test_pool_equals_replay(model, budgets, beta, N):  # noqa: F811
    P = prompts(3, N, seed=21)
    steps = 40
    lru = gb2.run(model, P, "lru", steps, budgets)
    pool = gb2.run(model, P, "pool", steps, budgets, alpha=0.5, pool_beta=beta, record_scores=True)
    assert pool["gen"] == lru["gen"] and np.array_equal(pool["ranks"], lru["ranks"])
    L = 2
    for r in range(3):
        R = pool["ranks"][:, r]                                      # [T, L, K]
        pm = max(len(pool["scores"][t][l][r]) for t in range(steps) for l in range(L))
        S = np.full((steps, L, pm), np.nan, np.float32)
        for t in range(steps):
            for l in range(L):
                row = pool["scores"][t][l][r]
                S[t, l, :len(row)] = row
        ref, _ = pool_run(R, S, sum(budgets), "ema", alpha=0.5, signal="allrank", beta=beta)
        assert int(pool["misses"][r].sum()) == ref
    assert pool["step_misses"].sum() == pool["misses"].sum()


def test_run_releases_its_gpu_memory(model):  # noqa: F811
    """After run() returns, nothing of the run stays allocated (the attention registry used to keep the pool's state)."""
    import gc
    P = prompts(3, 2048, seed=5)
    gc.collect()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    for pol, kw in (("pool", dict(alpha=0.5, pool_beta=2.0, record_scores=True)), ("lru", {}), ("ema", dict(alpha=0.5))):
        gb2.run(model, P, pol, 24, [72, 72], **kw)
        gc.collect()
        torch.cuda.empty_cache()
        assert torch.cuda.memory_allocated() - base < 8 * 2**20, pol

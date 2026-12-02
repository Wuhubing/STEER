"""evidence-v4 D2: BatchBench2.pool_step (torch only) driven on CPU tensors with synthetic traces equals
steer.pool.pool_run miss for miss (the GPU test tests/test_pool_gpu.py checks the full path on a model)."""
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.gpu   # deselected by default; run with: pytest -m gpu

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from steer.gpu import gpu_bench_batch2 as gb2  # noqa: E402
from steer.pool import pool_run  # noqa: E402
from test_pool_spec import trace  # noqa: E402


def drive(traces, total, alpha, beta):
    Rn = len(traces)
    T, L, K = traces[0][0].shape
    pmax = max(s.shape[2] for _, s in traces) + 1
    b = SimpleNamespace(step=0, pool_beta=beta, src=torch.zeros((Rn, K), dtype=torch.int32),
                        dst=torch.zeros((Rn, K), dtype=torch.int32))
    b.pool = dict(L=L, total=total, layer=torch.full((Rn, total), -1, dtype=torch.long),
                  page=torch.full((Rn, total), -1, dtype=torch.long), v=torch.zeros((Rn, total), dtype=torch.float64),
                  last=torch.full((Rn, total), -1, dtype=torch.long),
                  table=torch.full((Rn, L, pmax + 1), -1, dtype=torch.long), m=torch.zeros((Rn, L), dtype=torch.float64))
    tiers = [SimpleNamespace(alpha=alpha, mgpu=torch.zeros(Rn, dtype=torch.long)) for _ in range(L)]
    for t in range(T):
        b.step = t
        for l in range(L):
            n = min(int(np.isfinite(s[t, l]).sum()) for _, s in traces)
            sc = torch.tensor(np.stack([s[t, l, :n] for _, s in traces]), dtype=torch.float32)
            ranked = torch.tensor(np.stack([r[t, l] for r, _ in traces]), dtype=torch.long)
            gb2.BatchBench2.pool_step(b, tiers[l], l, sc, ranked)
    return sum(T_.mgpu for T_ in tiers)


@pytest.mark.parametrize("seed", [0, 2, 5])
@pytest.mark.parametrize("B,beta", [(10, 0.5), (12, 2.0), (9, 0.0)])
def test_pool_step_equals_pool_run(seed, B, beta):
    R, S = trace(seed, ties=(seed == 5))
    S = S.astype(np.float32)
    L = R.shape[1]
    ok = all((R[t, l] >= 0).all() and np.isfinite(S[t, l]).sum() >= R.shape[2] for t in range(R.shape[0]) for l in range(L))
    if not ok:
        pytest.skip("trace has short rows")
    got = drive([(R, S)], B * L, 0.5, beta)
    ref, _ = pool_run(R, S, B * L, "ema", alpha=0.5, signal="allrank", beta=beta)
    assert int(got[0]) == ref


def test_slot0_hit_is_protected_when_the_same_row_has_misses():
    """Section 8.9.2 (review S4): a selected page resident in slot 0 must not be evicted when the same request also has a
    miss in this layer, even if slot 0 holds the smallest key."""
    from types import SimpleNamespace
    R, L, tot, K, pmax = 1, 1, 3, 2, 16
    b = SimpleNamespace(step=5, pool_beta=0.0, src=torch.zeros((R, K), dtype=torch.int32),
                        dst=torch.zeros((R, K), dtype=torch.int32))
    table = torch.full((R, L, pmax + 1), -1, dtype=torch.long)
    for slot, page in enumerate((5, 6, 7)):
        table[0, 0, page] = slot
    b.pool = dict(L=L, total=tot, layer=torch.zeros((R, tot), dtype=torch.long),
                  page=torch.tensor([[5, 6, 7]]), v=torch.tensor([[-1.0, 0.5, 0.2]], dtype=torch.float64),
                  last=torch.tensor([[1, 2, 3]]), table=table, m=torch.zeros((R, L), dtype=torch.float64))
    T = SimpleNamespace(alpha=1.0, mgpu=torch.zeros(R, dtype=torch.long))   # alpha 1: values unchanged by the update
    sc = torch.tensor([[0.0] * 5 + [9.0, 1.0, 2.0, 0.0, 8.0]], dtype=torch.float32)    # 10 pages; selected: 5 (hit), 9 (miss)
    ranked = torch.tensor([[5, 9]])
    gb2.BatchBench2.pool_step(b, T, 0, sc, ranked)
    assert int(b.pool["table"][0, 0, 5]) == 0            # page 5 stays in slot 0
    assert int(b.pool["table"][0, 0, 9]) >= 0            # page 9 admitted
    assert int(b.pool["table"][0, 0, 7]) == -1           # victim: page 7 (smallest key among the unprotected: v 0.2)
    assert int(T.mgpu[0]) == 1

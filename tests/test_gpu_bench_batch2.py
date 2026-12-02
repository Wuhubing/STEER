"""Fixed batched path (gpu_bench_batch2, followup-v3 E1): per-request misses equal the simulator for LRU, Belady and
EMA; ranks and tokens equal the old batched path; all-miss fetches K pages per step; the slow-tier spin only adds
time; the v2 policy kernel makes exactly the decisions of v1. CUDA only."""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu   # deselected by default; run with: pytest -m gpu

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA unavailable", allow_module_level=True)

from steer.gpu import gpu_bench_batch as gbb  # noqa: E402
from steer.gpu import gpu_bench_batch2 as gb2  # noqa: E402
from steer.simulate import simulate  # noqa: E402
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(1234)
    cfg = Qwen3Config(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                      max_position_embeddings=4096, attention_dropout=0.0)
    return Qwen3ForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()


def prompts(R, N, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(3, 256, N).tolist() for _ in range(R)]


@pytest.mark.parametrize("impl", ["v1", "v2"])
@pytest.mark.parametrize("N", [2048, 2055])
def test_misses_match_simulator_and_old_path(model, N, impl):
    P = prompts(3, N)
    steps, B = 24, [96, 80]
    lru = gb2.run(model, P, "lru", steps, B, policy_impl=impl)
    old = gbb.run(model, P, "lru", steps, B)
    assert np.array_equal(lru["ranks"], old["ranks"]) and lru["gen"] == old["gen"]
    assert np.array_equal(lru["misses"], old["misses"])
    nxt = gbb.next_use_batch(lru["ranks"])
    bel = gb2.run(model, P, "belady", steps, B, nxt=nxt, policy_impl=impl)
    ema = gb2.run(model, P, "ema", steps, B, alpha=0.5, record_scores=True, policy_impl=impl)
    assert np.array_equal(lru["ranks"], bel["ranks"]) and np.array_equal(lru["ranks"], ema["ranks"])
    assert lru["gen"] == bel["gen"] == ema["gen"]
    for r in range(3):
        for l in range(2):
            R = lru["ranks"][:, r, l]
            assert lru["misses"][r, l] == simulate(R, None, B[l], "lru")["misses"]
            assert bel["misses"][r, l] == simulate(R, None, B[l], "belady")["misses"]
            S = np.full((steps, N // 16 + steps), np.nan, np.float32)
            for t in range(steps):
                row = ema["scores"][t][l][r]
                S[t, :len(row)] = row
            sim = simulate(R, S, B[l], "ema", alpha=0.5)["misses"]
            assert abs(int(ema["misses"][r, l]) - sim) <= 2  # float32 GPU vs float64 replay near-ties
    assert lru["step_misses"].sum() == lru["misses"].sum()
    assert lru["bytes"] == int(lru["misses"].sum()) * 2 * 2 * 16 * 32 * 2


def test_allmiss_fetches_k_pages_and_keeps_tokens(model):
    P = prompts(2, 2050, seed=3)
    lru = gb2.run(model, P, "lru", 12, 96)
    am = gb2.run(model, P, "allmiss", 12, 96)
    assert np.array_equal(am["misses"], np.full((2, 2), 12 * 64))
    assert am["gen"] == lru["gen"] and np.array_equal(am["ranks"], lru["ranks"])
    nf = gb2.run(model, P, "nofetch", 12, 96)
    assert nf["lat"].shape == (12,)


def test_slow_tier_spin_adds_time_only(model):
    P = prompts(2, 2048, seed=5)
    fast = gb2.run(model, P, "lru", 16, 96, warmup=4)
    slow = gb2.run(model, P, "lru", 16, 96, warmup=4, delay_ns_per_byte=20.0)
    assert slow["gen"] == fast["gen"] and np.array_equal(slow["misses"], fast["misses"])
    # 20 ns/byte x 2 KiB pages: every missed page adds ~41 us; the first steps miss many pages
    assert slow["lat"][:4].sum() > fast["lat"][:4].sum()


@pytest.mark.parametrize("overlap", [False, True])
def test_overlap_modes_agree(model, overlap):
    P = prompts(2, 2048, seed=7)
    a = gb2.run(model, P, "ema", 20, 96, alpha=0.5, overlap=overlap)
    b = gbb.run(model, P, "ema", 20, 96, alpha=0.5)
    assert a["gen"] == b["gen"] and np.array_equal(a["ranks"], b["ranks"])


def test_timing_breakdown(model):
    P = prompts(2, 2048, seed=6)
    res = gb2.run(model, P, "ema", 10, 96, alpha=0.5, timing=True, warmup=2)
    assert res["breakdown"].shape == (10, 7) and (res["breakdown"] >= 0).all()


# --- policy kernel v2 == v1 -------------------------------------------------------------------------------------------
from steer.gpu import policy_kernel_bench as pkb  # noqa: E402


@pytest.mark.parametrize("policy", ["lru", "ema", "belady", "allmiss"])
@pytest.mark.parametrize("B,K", [(64, 64), (80, 64), (96, 64), (130, 64), (192, 128)])
def test_policy_v2_equals_v1_every_step(policy, B, K):
    """Same synthetic score sequence through both kernels: slot table, per-slot state (pos, last, hit, ema, next use),
    fetch lists, evicted pages and miss counts are identical after every step. B=64=K leaves no free slot for misses
    beyond the hits; B=130 and 192 exercise the masked tail of the power-of-two block and the 8-warp variant."""
    R, n_pages, steps = 3, 400, 80
    sc = pkb.synth_scores(R, n_pages, steps, seed=B + K)
    ranked = sc.argsort(dim=2, descending=True, stable=True)[:, :, :K].contiguous()
    nu = pkb.next_use_of(ranked, n_pages) if policy == "belady" else None
    alpha = 0.5 if policy == "ema" else 0.0
    b1, T1 = pkb.make_bench(policy, R, B, K, n_pages + 1, alpha, "v1", nu)
    b2, T2 = pkb.make_bench(policy, R, B, K, n_pages + 1, alpha, "v2", nu)
    for t in range(steps):
        for b, T in ((b1, T1), (b2, T2)):
            b.step = t
            b.policy_step(T, 0, sc[t], ranked[t])
        for x, y in zip(pkb.state_of(b1, T1), pkb.state_of(b2, T2)):
            assert torch.equal(x, y), f"step {t}"
    assert int(T1.mgpu.sum()) > 0


def test_policy_v2_ema_ties_and_signed_zero():
    """Scores with many exact ties (integers, so EMA values tie and can be -0.0 vs 0.0): v2 must still order victims
    exactly like v1's float64 comparison, falling back to (last, hit, -page, slot)."""
    R, n_pages, steps, B, K = 2, 200, 60, 80, 64
    g = torch.Generator(device="cuda").manual_seed(7)
    sc = torch.randint(-3, 4, (steps, R, n_pages), device="cuda", generator=g).float()
    sc[sc == 0] = -0.0
    ranked = sc.argsort(dim=2, descending=True, stable=True)[:, :, :K].contiguous()
    b1, T1 = pkb.make_bench("ema", R, B, K, n_pages + 1, 0.5, "v1")
    b2, T2 = pkb.make_bench("ema", R, B, K, n_pages + 1, 0.5, "v2")
    for t in range(steps):
        for b, T in ((b1, T1), (b2, T2)):
            b.step = t
            b.policy_step(T, 0, sc[t], ranked[t])
        for x, y in zip(pkb.state_of(b1, T1), pkb.state_of(b2, T2)):
            assert torch.equal(x, y), f"step {t}"


def test_policy_v2_end_to_end_identical_to_v1(model):
    P = prompts(2, 2050, seed=11)
    for pol, kw in (("lru", {}), ("ema", dict(alpha=0.5))):
        a = gb2.run(model, P, pol, 20, [96, 80], policy_impl="v1", **kw)
        c = gb2.run(model, P, pol, 20, [96, 80], policy_impl="v2", **kw)
        assert a["gen"] == c["gen"] and np.array_equal(a["ranks"], c["ranks"])
        assert np.array_equal(a["misses"], c["misses"]) and np.array_equal(a["step_misses"], c["step_misses"])


def test_policy_v2_int32_guard():
    b, T = pkb.make_bench("lru", 1, 96, 64, 2 ** 20, 0.0, "v2")
    b.step = 2 ** 10
    sc = torch.zeros((1, 100), device="cuda")
    ranked = torch.arange(64, device="cuda")[None]
    with pytest.raises(OverflowError):
        b.policy_step(T, 0, sc, ranked)

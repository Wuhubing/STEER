# Vendored verbatim from evidence-v4@e70636c:analysis_v3/policy_kernel_bench.py (GPU evidence code; only import paths changed for the
# steer.gpu package). Not refactored on purpose: the token-identity / GPU = simulator checks were run on this code.
# Optional: requires the [gpu] extra (torch, triton, transformers). Supported configuration: overlap=False.
"""Microbenchmark of the per-layer replacement-policy step of gpu_bench_batch2, in isolation from the model.

Drives BatchBench2.policy_step on synthetic, temporally correlated Quest scores (no model, no transfer) and reports
the GPU time per layer call measured with CUDA events over many back-to-back calls, plus the host time per call
(launch overhead). With --check it also runs a second implementation on the same inputs and asserts that every
output (slot table, per-slot state, fetch lists, miss counts) is identical at every step.

  python -m analysis_v3.policy_kernel_bench --R 1 16 32 --B 96 --K 64 --policies lru ema belady --impl v1 v2
"""
import argparse
import json
import time

import numpy as np
import torch

from . import gpu_bench_batch2 as gb2


def synth_scores(R, n_pages, steps, seed=0, rho=0.9):
    """Scores [steps, R, n_pages] (float32, CUDA): AR(1) in time per page, so top-K sets persist across steps."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = torch.empty((steps, R, n_pages), device="cuda")
    x = torch.randn((R, n_pages), device="cuda", generator=g)
    for t in range(steps):
        x = rho * x + (1 - rho ** 2) ** 0.5 * torch.randn((R, n_pages), device="cuda", generator=g)
        out[t] = x
    return out


def make_bench(policy, R, B, K, pmax, alpha, impl, next_use=None):
    name, _, warps = impl.partition("w")       # "v2w8": implementation v2 with 8 warps
    b = gb2.BatchBench2(policy, [B], alpha, K, policy_impl=name, policy_warps=int(warps) if warps else None)
    T = gb2.BTier2(R, 1, 16, pmax, B, torch.bfloat16, policy, alpha, host=False)
    b.tiers[0] = T
    b.src = torch.empty((R, K), dtype=torch.int32, device="cuda")
    b.dst = torch.empty((R, K), dtype=torch.int32, device="cuda")
    b.old = torch.empty((R, K), dtype=torch.long, device="cuda")
    if policy == "belady":
        b.nxt_gpu = next_use
    return b, T


def next_use_of(ranked_all, n_pages):
    """next_use [steps, R, 1, K] for Belady: next step at which each selected page is selected again (steps if never)."""
    S, R, K = ranked_all.shape
    nu = np.full((S, R, 1, K), S, dtype=np.int64)
    rk = ranked_all.cpu().numpy()
    for r in range(R):
        last = np.full(n_pages, S, dtype=np.int64)
        for t in range(S - 1, -1, -1):
            nu[t, r, 0] = last[rk[t, r]]
            last[rk[t, r]] = t
    return torch.as_tensor(nu, device="cuda")


def state_of(b, T):
    return [T.slot.clone(), T.pos.clone(), T.last.clone(), T.hit.clone(), T.ema.clone(), T.nx.clone(),
            b.src.clone(), b.dst.clone(), b.old.clone(), T.mgpu.clone()]


def run_one(policy, R, B, K, n_pages, steps, alpha, impls, check, reps):
    pmax = n_pages + 1
    sc_all = synth_scores(R, n_pages, steps)
    ranked_all = sc_all.argsort(dim=2, descending=True, stable=True)[:, :, :K].contiguous()
    nu = next_use_of(ranked_all, n_pages) if policy == "belady" else None
    benches = {i: make_bench(policy, R, B, K, pmax, alpha, i, nu) for i in impls}
    res = {}
    # correctness pass (and warm-up / compilation)
    for t in range(steps):
        outs = []
        for i, (b, T) in benches.items():
            b.step = t
            b.policy_step(T, 0, sc_all[t], ranked_all[t])
            if check:
                outs.append(state_of(b, T))
        if check and len(outs) > 1:
            for a, c in zip(outs[0], outs[1]):
                if not torch.equal(a, c):
                    raise AssertionError(f"{policy} R={R} B={B} K={K}: implementations differ at step {t}")
    torch.cuda.synchronize()
    for i, (b, T) in benches.items():
        gpu, host = [], []
        for _ in range(reps):
            # restart from a cold cache so every repetition sees the same miss pattern
            b2, T2 = make_bench(policy, R, B, K, pmax, alpha, i, nu)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            h0 = time.perf_counter()
            e0.record()
            for t in range(steps):
                b2.step = t
                b2.policy_step(T2, 0, sc_all[t], ranked_all[t])
            e1.record()
            h1 = time.perf_counter()
            torch.cuda.synchronize()
            gpu.append(e0.elapsed_time(e1) * 1e3 / steps)
            host.append((h1 - h0) * 1e6 / steps)
        res[i] = dict(gpu_us_per_call=float(np.median(gpu)), host_us_per_call=float(np.median(host)),
                      misses=int(T.mgpu.sum()), kernels_us=kernel_times(policy, R, B, K, pmax, alpha, i, nu,
                                                                        sc_all, ranked_all))
    return res


def kernel_times(policy, R, B, K, pmax, alpha, impl, nu, sc_all, ranked_all):
    """Device time per call of every kernel launched by policy_step (torch.profiler), in microseconds. Unlike the
    event interval above, this excludes the gaps in which the GPU waits for the host to launch the next kernel."""
    from torch.profiler import ProfilerActivity, profile
    b, T = make_bench(policy, R, B, K, pmax, alpha, impl, nu)
    steps = sc_all.shape[0]
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for t in range(steps):
            b.step = t
            b.policy_step(T, 0, sc_all[t], ranked_all[t])
        torch.cuda.synchronize()
    out = {}
    for ev in prof.key_averages():
        dt = getattr(ev, "device_time_total", None)
        if dt is None:
            dt = ev.cuda_time_total
        if dt > 0 and ev.key not in ("cudaDeviceSynchronize",):
            out[ev.key[:60]] = round(dt / steps, 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, nargs="+", default=[1, 16, 32])
    ap.add_argument("--B", type=int, nargs="+", default=[96])
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--pages", type=int, default=1024, help="pages per request (16K tokens = 1024 pages)")
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--policies", nargs="+", default=["lru", "ema", "belady"])
    ap.add_argument("--impl", nargs="+", default=["v1", "v2"])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    for pol in a.policies:
        for R in a.R:
            for B in a.B:
                r = run_one(pol, R, B, a.K, a.pages, a.steps, a.alpha if pol == "ema" else 0.0, a.impl, a.check,
                            a.reps)
                for i, v in r.items():
                    row = dict(policy=pol, R=R, B=B, K=a.K, pages=a.pages, impl=i, **v)
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(device=torch.cuda.get_device_name(), args=vars(a), rows=rows), f, indent=1)


if __name__ == "__main__":
    main()

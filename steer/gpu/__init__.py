"""Optional GPU evidence code (``pip install steer-kv[gpu]``): batched two-tier Quest KV cache with fused Triton
policy kernels (v1 / v2), the zero-copy page gather, and the policy-kernel micro-benchmark.

Vendored verbatim from evidence-v4@e70636c (only import paths changed); see docs/REPRODUCE_GPU.md. Nothing here is
imported by ``import steer``; importing a submodule requires torch, triton and transformers. Supported configuration
for reproduction: ``overlap=False`` (the configuration of the reported runs).

Modules: gpu_bench (batch-1 path, LenCache, host pointer helper), gpu_bench_batch (old batched path, reference for
token identity), gpu_bench_batch2 (fixed batched path used for the systems results; policies lru / ema / belady /
pool / nofetch / allmiss / fullgpu), bench_metrics, policy_kernel_bench.
"""

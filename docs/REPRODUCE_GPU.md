# Reproducing the GPU evidence (optional)

You do not need a GPU to reproduce the paper's miss-based results: replay and table recomputation are CPU-only and need
NumPy only. The GPU measurements are provided as **frozen records** in `evidence/systems/`, together with the GPU code
that produced them in `steer/gpu/`.

## What is frozen

| Record | File(s) | Content |
|---|---|---|
| Token identity | `evidence/systems/b_systems/b1_correctness.csv` | 607 of 607 valid policy runs: selected pages and generated tokens identical to the LRU reference of the same batch |
| GPU = simulator (fixed KV-slot budget runs) | `evidence/systems/d2/checks.csv` | 64 of 64 GPU miss counts equal the CPU simulator (`gpu_equals_simulator`) |
| PCIe throughput, simulated slow link | `evidence/systems/e_*/`, `evidence/systems/throughput_ratio_curve.csv` | per-configuration throughput ratio vs LRU with run-level bootstrap intervals |
| Kernel v2 end to end, pool on GPU | `evidence/systems/b5/` | throughput, policy-phase timing, net gain |
| Fixed KV-slot budget | `evidence/systems/d2/`, `evidence/systems/d2_slots/` | batch size / throughput under a KV-slot budget; 8B equal-miss slot counts |
| Real PCIe contention, PCIe peak, full-GPU reference, long context | `evidence/systems/{d4,c1b,c2,c3}/` | summaries and run conditions |

Every condition file records host load. Most second-phase runs have `cpu_contended=true` (another user's job was using
the host CPU; no other process was on the GPU).

## Environment of the frozen runs

| Item | Value |
|---|---|
| GPU | NVIDIA RTX 6000 Ada Generation (48 GB), PCIe 4.0 ×16; driver 550.90.12 (CUDA 12.4) |
| Python | 3.11.18 |
| PyTorch / Triton / Transformers | 2.6.0+cu124 / 3.2.0 / 4.53.3 (`setuptools` is needed for Triton to compile kernels) |
| NumPy | 2.4.6 |
| Models | `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`, `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218` |

```bash
pip install -e ".[gpu,test]"     # torch 2.6.*, triton 3.2.*, transformers 4.53.3
```

## Running the GPU tests

The GPU tests are marked `gpu` and are deselected by default:

```bash
CUDA_VISIBLE_DEVICES=0 pytest -m gpu
```

They check, on a tiny randomly initialised Qwen3 model:

* `tests/test_gpu_bench_batch2.py`: per-request misses of the batched path equal the CPU simulator for LRU, Bélády and
  EMA; selections and tokens equal the old batched path; the v2 policy kernel makes exactly the decisions of v1 after
  every step (including ties and −0.0); the simulated slow tier only adds time.
* `tests/test_pool_gpu.py`: the GPU pool (Torch) makes exactly the replay's decisions (`steer.pool.pool_run`) and
  generates the same tokens as LRU.
* `tests/test_pool_step_cpu.py`: the pool step driven on CPU tensors equals `pool_run` (needs torch and triton, not CUDA).

On a shared machine, pin one free GPU with `CUDA_VISIBLE_DEVICES` and follow the machine's usage rules.

## Scope of `steer/gpu/`

* The files are **vendored as-is** from the evidence commit. Only import paths changed, so that they import inside
  the package. They are deliberately not refactored: the token-identity and GPU = simulator checks were run on this code.
* Supported configuration: **`overlap=False`**. The `overlap=True` path has an unresolved race.
* The fused kernel covers LRU / EMA / Bélády and static per-layer allocation. The pool (`"pool"`) is a Torch
  implementation, with no fused kernel.
* The benchmark driver scripts that ran the timed sweeps and wrote the summary CSVs are not part of this package. The
  frozen CSVs in `evidence/systems/` are the record of those runs.

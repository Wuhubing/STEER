# STEER: Selector-Tracked Eviction for Efficient Recall

> **Status: repository skeleton (pre-release).** The one-command `reproduce.py`, the dev trace examples, the results
> table generated from `evidence/`, and the project website / demo will be added before the first release. Numbers
> below are quoted from the frozen evidence. They are not hand-maintained elsewhere.

In sparse-attention KV offloading, the selector (Quest-style page scores) decides at every decode step which KV pages
attention reads, and the GPU holds only a small page cache. STEER is a replacement policy for that cache. It refreshes
**every resident page's** selector score at every step, not only the pages that were just selected, and evicts the page
with the lowest smoothed score. On **63 unseen documents in three preregistered held-out tests** (Qwen3-0.6B and
Qwen3-8B, replay on fixed selection traces, B = 96 slots per layer), this closes about **27–28 % of the LRU-to-Bélády
miss gap** (repeat-miss reduction 10.9–11.6 %; every document had fewer misses than LRU). A cross-layer slot pool that uses no offline
per-layer statistics raises the repeat-miss reduction to **16.3 % / 20.5 %** on the third held-out set.

## Repository layout

```
steer/            core package (NumPy only)
  trace.py          dense .npz traces + lossless eligible-sparse compact format
  policies.py       policy family: LRU, FIFO, LFU, LRU-2, ARC, Random, SIEVE, S3-FIFO, score EMA (STEER),
                    selected-only EMA, power-law kernel, InfLLM / ArkVale ports, Bélády
  simulate.py       one-layer trace replay
  allocate.py       static per-layer slot allocation
  pool.py           global cross-layer slot pool (P4) with explicit float32 semantics
  audit_replay.py   independently written, stdlib-only audit replay
  stats.py tables.py  metrics, LODO, paired bootstrap; recompute the reported tables from evidence/
  gpu/              optional GPU evidence code (pip install .[gpu]); never imported by `import steer`
evidence/         frozen evidence from the research commit; 8 files privacy-redacted (MANIFEST.json, PROVENANCE.md)
docs/             METHOD.md, LIMITATIONS.md, DATA.md, REPRODUCE_GPU.md
tests/            CPU tests; GPU tests are marked `gpu` and deselected by default
tools/            freeze_evidence.py (rebuild / verify evidence/ against the original history)
```

## Quickstart (CPU, NumPy only)

```bash
pip install -e ".[test]"
python -m steer.tables          # recompute the held-out, main and ablation tables from evidence/ (tolerance 0)
pytest                          # CPU test suite (GPU tests deselected)
```

```python
import numpy as np
from steer import simulate, pool_run, load_trace

R, S, rid = load_trace("examples/<slice>.npz")          # dense or compact trace
lru   = simulate(R[:, 0], S[:, 0], 96, "lru")
ema   = simulate(R[:, 0], S[:, 0], 96, "ema", alpha=0.5, signal="z", mode="all")
opt   = simulate(R[:, 0], None,    96, "belady")
```

## Evidence and integrity

* `evidence/` holds 102 files copied from the research commit `e70636c` (sha256 per file in `evidence/MANIFEST.json`,
  checked by `tests/test_evidence_manifest.py`). `evidence/PROVENANCE.md` gives the registration → evaluation
  timeline and how to verify each file.
* Two independent replays cross-check each other (`steer.simulate` vs `steer.audit_replay`).
* Tables are recomputed from per-document × per-layer miss logs and compared byte for byte with the committed CSVs.

## Scope

All miss results are replays on fixed Quest selection traces with one selector, two models from one family and one
GPU type. The systems results (PCIe, *simulated slow link*, KV-slot budget) are reported as throughput ratios to LRU
under the stated conditions. KV-slot savings (4–12 %, 8B) are **KV-slot bytes** from a replay slot conversion, not
device memory. Read `docs/LIMITATIONS.md` before quoting any number.

## License

Code: MIT (`LICENSE`). Data and evidence (`evidence/`, `examples/`, released traces): CC-BY-4.0 (`LICENSE-DATA`).

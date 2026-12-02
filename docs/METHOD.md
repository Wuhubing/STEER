# Method

STEER (**S**elector-**T**racked **E**viction for **E**fficient **R**ecall) is a replacement policy for the GPU page
cache of sparse-attention KV offloading. It has three parts, and each part's origin and gain are stated separately below.

## Setting

* **Selector.** Quest-style page scores, 16-token pages, top-64 pages per decode step and layer. Two models from one
  family: Qwen3-0.6B (28 layers) and Qwen3-8B (36 layers).
* **Cache semantics.** Selection does not depend on which pages are resident, and every selected page must be on the
  GPU. A decode step is therefore a batch of compulsory admissions. A policy only chooses which unselected resident
  pages to evict. Default budget: B = 96 GPU slots per layer ("B96"); B128 is the secondary budget.
* **Replay.** Miss results are replays on fixed selection traces (`steer.simulate`). Changing the policy never
  regenerates tokens. Bélády (evict the page whose next use is furthest away) is the offline reference in the replay.
  It is not a task-quality ground truth.
* **Metrics.** *Repeat-miss reduction* = (LRU repeat misses − policy repeat misses) / LRU repeat misses, where repeat
  misses = all misses − first misses. *Gap closed* G = (LRU misses − policy misses) / (LRU misses − Bélády misses).
  Both are pooled over layers and documents before the ratio is taken. CIs are 2000-resample document bootstraps
  (seed 0, paired).

## Part 1: observation rule (refresh unselected residents)

At every step, **every resident page** (not only the selected ones) updates one EMA with its current normalised
selector score, and the resident page with the lowest EMA is evicted:

    z = (s − s_K) / (s_1 − s_K + 1e-6)        s_1, s_K: top-1 and K-th selected scores at this step
    v ← α · v + (1 − α) · z                    a newly admitted page starts at v = z

`steer.policies.ScoreEMA(signal="z", mode="all")`. α is tuned per model on the 14 dev documents
(leave-one-document-out).

* **Effect (preregistered held-out tests, B96).** G = 0.281 (v1, 0.6B), 0.272 (8B), 0.281 / 0.277 (v3, 0.6B / 8B):
  about 27–28 % of the LRU-to-Bélády miss gap. In repeat-miss reduction this is 11.6 % / 10.9 % / 11.4 % / 11.1 %.
  Every document had fewer misses than LRU (21/21 in each set). These are three held-out sets with 63 distinct
  documents; the third set's 21 documents are evaluated on both models. Not every model was tested on all three sets.
* **Mechanism (dev ablation, tuning-stage analysis, B96).** The tested *selected-only* rule (only selected pages update
  their EMA; unselected pages keep their old value) is worse than random eviction: −67.6 % (0.6B) / −85.6 % (8B) vs
  random −26.3 % / −28.9 %. This applies to that one rule only. Updating the selected pages plus the 16 lowest-scored
  unselected residents keeps about 90 % of the full-update G at B96 (83–85 % at B128, 47–58 % at B256), so updating
  every resident every step is **not** a necessary condition.
* **Origin.** Evicting by the selector's current score has prior work (e.g. ArkVale, FlashOffloading), and so does EMA
  aggregation. This project contributes the observation rule of refreshing *unselected* resident pages and its
  ablations.
* **Variant.** A normalised power-law age kernel (`PowerLawDecay(normalize=True)`, "P2") improves on the EMA on the third
  held-out set only (G 0.328 / 0.320; +0.048 / +0.043 over the EMA).

## Part 2: cross-layer capacity

**(a) Static per-layer allocation** (`steer.allocate.allocate`). Greedy allocation of the total slots from the dev
documents' per-layer EMA miss curves. This is **not claimed as novel**: per-layer and per-head cache budgets exist in
prior work (e.g. KVDrive; PyramidKV and MOSAIC in KV compression). With equal total slots, allocation + EMA gives a
repeat-miss reduction of 16.6 % (v1), 21.0 % (8B) and 16.5 % / 21.4 % (v3), against 10.9–11.6 % for the EMA alone
(preregistered).

**(b) Global percentile pool, "P4"** (`steer.pool.pool_run(kind="ema", signal="allrank")`). All layers share one pool
of L·B slots. A page's value is the EMA (α = 0.5) of its score percentile among all pages of its layer, plus
β × that layer's running miss rate. The pool moves slots across layers online during decoding, using no offline
per-layer miss curves and no precomputed budget table. β was chosen on dev documents and frozen (0.6B: 0.5 at B96,
2.0 at B128; 8B: 2.0). The exact semantics are in the appendix of `evidence/prereg/preregistration_v3.md` and are
tested in `tests/test_pool_spec.py`.

*What `reproduce.py` replays live.* The frozen P4 rule reads the percentile of **every** completed page, so it needs
dense traces. The example slices in `examples/` are compact (selected pages only), so `reproduce.py` replays the
pool live with the dev z-signal variant (`pool-z`, `pool_run(kind="ema", signal="z")`) on 128-step all-layer windows,
and shows the frozen `allrank` P4 value from `examples/golden.json` (computed on the original dense trace) next to it,
marked golden only. The held-out P4 numbers come from the frozen miss tables in `evidence/heldout/`, not from either
of these dev-slice replays.

* **Effect (v3 held-out, preregistered H3, B96).** Repeat-miss reduction 16.3 % (0.6B) / 20.5 % (8B), against 11.4 % /
  11.1 % for uniform-budget EMA. ΔG vs uniform EMA +0.119 [0.114, 0.125] / +0.233 [0.217, 0.249], 21/21 documents.
  The pool reaches 96 % / 91 % of the static offline allocation's extra gain at B96 (76 % / 63 % at B128). We do not
  claim it matches or beats the offline allocation.
* **Origin.** We did not find the same design in the work we searched. This is a search result, not a proof that no
  such design exists.

## Part 3: fused exact policy kernel (v2)

A Triton kernel that makes **bit-for-bit the same decisions** as the v1 kernel. The tests compare all state after every
step, including ties and −0.0, and a tiny Qwen3 model generates the same tokens. In a micro-benchmark the EMA's extra
cost over LRU drops from about 14 µs to about 4.4 µs per layer and step (B96). The kernel covers LRU / EMA / Bélády and
static allocation. **The P4 pool's GPU path is a Torch implementation, not part of the fused kernel.** The confirmatory
pool replays use the NumPy / Python `pool_run`. Code: `steer/gpu/` (optional, see `docs/REPRODUCE_GPU.md`).

## What the systems measurements show (frozen in `evidence/systems/`)

* **Outputs unchanged in this implementation.** Under this implementation's interface, in 607 of 607 valid policy runs
  the selected pages and generated tokens were identical to the LRU reference run of the same batch.
* **PCIe 4.0 (RTX 6000 Ada).** The regression-estimated visible transfer share of an LRU step is 5.2–11.4 % at batch ≥ 16.
  In clean large-batch configurations the EMA's throughput ratio vs LRU has point estimates from 0.995 to 1.008, with
  negative values on 8B. Small-batch intervals are wide.
* **Simulated slow link** (real-hardware timing with delay injected per missed byte; not a real slow link and no
  bandwidth contention). For 0.6B at batch 32 with transfer share 21–69 %, the throughput ratio vs LRU is 1.013–1.072
  for the EMA and 1.023–1.113 for allocation + EMA. Under real PCIe contention (D4) the transfer share only reached
  about 12 %.
* **KV-slot bytes** (8B, slot-equivalent conversion in replay, not device memory). The smallest searched slot count
  with no more misses than LRU is 4.2 % (EMA) / 6.25 % (allocation + EMA) below LRU at B96 and 5.5 % / 11.8 % below at
  B128, i.e. 4–12 % fewer KV-slot bytes.
* **Fixed KV-slot budget (D2).** With the same KV-slot budget, EMA / allocation + EMA fit 1–4 more sequences; the
  throughput ratio vs LRU is 0.998–1.025. The budget covers KV slots only, not total device memory.
* **Pool on GPU (Torch implementation).** End-to-end throughput is 0.49–0.79 × LRU (B5) and 0.66–0.74 × LRU (D2): the
  pool avoids misses, but this implementation's policy overhead is much larger than the transfer it saves.

Most second-phase systems runs were on a host whose CPU was contended by another user's job (`cpu_contended=true` in
the condition files). See `docs/LIMITATIONS.md` for the full list of scope limits.

## Code map

| Module | Contents |
|---|---|
| `steer.trace` | dense `.npz` loader and validation; lossless eligible-sparse compact format (`to_compact`, `save_compact`, `load_compact`, `load_trace`) |
| `steer.policies` | policy family: LRU, FIFO, LFU, LRU-2, ARC, Random, SIEVE, S3-FIFO, current score, score EMA (STEER / selected-only / raw / rank / percentile), power-law kernel, InfLLM ports, decayed sum, ArkVale port, Bélády |
| `steer.simulate` | one-layer replay (`simulate`), per-document helper |
| `steer.allocate` | static per-layer allocation (greedy; exact knapsack and proportional variants for comparison) |
| `steer.pool` | global slot pool (P4) and global LRU / Bélády anchors, with explicit float32 semantics for the z signal |
| `steer.audit_replay` | an independently written replay, standard library only, that cross-checks LRU / FIFO / Bélády |
| `steer.stats`, `steer.tables` | pooled metrics, LODO, paired bootstrap; recomputation of the held-out, main and ablation tables from `evidence/` |
| `steer.gpu` | optional GPU evidence code (vendored as-is) |

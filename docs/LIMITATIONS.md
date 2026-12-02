# Limitations and scope

This list covers what the evidence does **not** support. Each item names the narrower statement that it does support.
It follows the project's claims audit (version 5, final review round passed on 2026-12-01).

## Eviction information (Part 1)

* **Refreshing every resident page every step is not shown to be necessary.** Updating the selected pages plus the 16
  lowest-scored unselected residents keeps about 90 % of the full-update gain at B96 (83–85 % at B128; 58 % / 47 % at
  B256). Periodic, event-driven and approximate refreshes were not tested. We say: *in the tested setting, refreshing
  the current scores of unselected resident pages gives the main gain.*
* **"16 pages are enough" holds only at B96.** The share falls as the budget grows.
* **The LRU-to-optimal gap was not first measured here.** HiSparse already compared LRU / FIFO / Random / Bélády on a
  sparse-attention hot cache. We analyse which signals recover part of that gap.
* **InfLLM and ArkVale rows are our ports to a fixed Quest selection trace, not comparisons with the original systems.**
  The InfLLM row uses the paper's Eq. 1 with a softmax proxy over the selected pages. The ArkVale row is our
  simplified adaptation (two sink and two recent pages pinned); we did not verify that this pinning rule comes from the
  original paper. We do not say how InfLLM treats unselected units. Our selected-only result concerns only our
  selected-only z-EMA rule and does not explain any other system.
* **Published rules are not shown to be weaker than the EMA in general.** The statement is limited to the rules as
  ported to the fixed Quest selection traces.
* **Attention as an eviction signal** was worse than random only for 0.6B, B96 and dense counterfactual attention. At
  B128 it is close to random. Attention as observed by sparse attention was not tested.
* **Selector scores were evaluated against re-selection within the next 32 steps**, not against selection at the next
  step.
* **The power-law kernel was tested on one held-out set only** (the third). Cross-hardware re-collection covers only
  the first set. Not every model was tested on all three sets.
* **Classic policies:** none of the *seven tested* classic policies beats LRU here. This does not extend to all classic
  policies.
* **Averaging forms differ little only at B96.** The size of the memory effect is stated at B96.
* **Learned features.** We make no claim about richer learned eviction features. The linear policy is not shown to be
  significantly better than the EMA (point estimates only).

## Outputs, compute and memory (Part 1 in the implementation)

* **Not free of cost.** The policy adds a small amount of state-update arithmetic (an analytic estimate), and the v1
  policy kernel's cost at 0.6B batch 16 is of the same order as the transfer it saves.
* **State is one value per page in the algorithm; the implementation double-buffers it (two values).**
* **Drop-in replacement holds only under this implementation's interface**: selection does not depend on cache
  contents, and selected pages are always loaded.
* **Tail latency:** no clear extra tail was seen at 0.6B batch 32, but at batch 4 the EMA's p99.9 was higher, and
  samples are limited. We do not say there is no tail effect.
* **Held-out generalisation:** every one of the 63 held-out documents had fewer misses than LRU. This does not mean
  new documents can never be worse. The 84 evaluations are not 84 independent documents.
* **KV-slot bytes are slot equivalents in replay, not device memory.** The 4–12 % figure is the 8B replay-slot
  conversion (smallest searched slot count with no more misses than LRU). It is not a global minimum and not a total
  memory or batch-size gain. The two slot-saving computations (interpolated LRU slots for equal misses; smallest
  searched budget that does not exceed LRU's misses) are reported separately and not mixed.
* **Fixed KV-slot budget (D2)** measures batch size under a KV-slot budget. It excludes the Quest page summaries
  (about 302 MB per request) and activation memory. We do not say "the same memory serves x more requests" without
  that qualifier. At LRU's p50 TPOT, 8 of 14 combinations had no measured candidate and the rest were 0.999–1.003 × LRU,
  so we make no throughput claim at equal latency. The per-step policy effect at equal batch size is 0.997–1.002; any
  gain comes from fitting more sequences. The equal-miss check held for 37 of 41 configurations (the 4 exceptions are
  all B128 EMA).
* Compute and state-memory shares (B2 / B3) are **analytic estimates**, not measurements.

## When a better policy pays off (systems)

* **No unqualified end-to-end throughput claim.** We report throughput as a ratio to LRU under stated conditions.
* **PCIe:** we do not give an upper bound such as "below 1 %". At batch 1, 8B EMA was +2.1 % [−0.2, +5.8] and 0.6B
  allocation + EMA +1.0 % [+0.02, +2.9]. The supported statement is: *clean large-batch point estimates −0.5 % to +0.8 %;
  wide intervals at small batch.*
* **Transfer share** s = 5.2–11.4 % is a regression estimate of the *visible* transfer share, at batch ≥ 16. It does not
  mean transfer is free at small batch.
* **The 1/(1 − s·r) formula** is an ideal reference under a linear cost model that ignores policy overhead. It is not an
  upper bound and not an independently validated prediction.
* **The cost accounting closes only for the EMA at batch 16.** It does not close for Bélády at the same batch. Bélády
  also runs a policy kernel (it reads a precomputed next-use table).
* **The simulated slow link** is real-hardware timing with injected delay. It is not a real slow link and has no
  bandwidth contention. Under real PCIe contention (D4) the transfer share stayed at 11.4–12.1 %, so the
  high-transfer-share regime is supported only by the simulated slow link. We do not say more contention gives more
  gain.
* **Full-GPU reference (C2):** the 7.3–21.9 % offload cost is a loose reference bound only under a stated cost model,
  measured only at batch sizes that fit on the GPU. It is not an unconditional bound on any policy.
* **PCIe peak (C1b):** 83.5 % of the theoretical PCIe 4.0 ×16 rate. Pages are 64 / 128 / 256 KiB depending on the
  configuration.
* **Kernel v2 end to end (B5):** v2 / v1 is resolvable in some configurations, but EMA ÷ LRU in the best-resolved
  configuration is only 1.004 and the host CPU was contended. Isolated large ratios from contended runs are not quoted.
* **Long context (24K / 32K):** the transfer share is 12.1 % at both lengths and the EMA effect is not resolved. We do not
  say gains grow with context length.
* The systems conclusions cover the EMA, allocation + EMA and Bélády only. They do not cover every replacement policy.
* Most second-phase systems runs had a CPU-contended host (`cpu_contended=true`); we do not call them clean runs.

## Global pool (Part 2b)

* **The pool is not end-to-end beneficial in its current GPU implementation.** The Torch implementation runs at
  0.49–0.79 × LRU (B5) and 0.66–0.74 × LRU (D2). The pool reduces misses (C4.2), but this implementation's policy
  overhead is much larger than the transfer it saves.
* We do not claim the slowness is inherent to the algorithm, or that a fused implementation would match LRU. There is no
  fused implementation, so neither claim has evidence.
* The pool's own global LRU / Bélády replays were not audited by the independent audit replay. The anchors used for G
  (per-layer LRU / Bélády) were audited.

## Evidence and process

* **"Evaluated only once" is not claimed.** The timeline supports registration before evaluation. The number of
  executions has no independently checkable log (see `evidence/PROVENANCE.md`).
* **"All parameters were committed before data existed" is not claimed for v1.** The v1 freeze is only shown to predate
  reading the held-out outputs.
* **Held-out results were used after evaluation.** The v3 H1 threshold was informed by the first two held-out sets.
  Later read-only analyses and a cross-hardware re-collection used held-out sets that had already been evaluated.
* No numbers from the online per-layer reallocation experiment (which had a known bug), from unmerged teammate
  hardware runs or from uncommitted results are used anywhere in this repository.
* All results come from one selector (Quest-style) and two models from one family (Qwen3-0.6B, Qwen3-8B). The systems
  throughput measurements cover one GPU type (RTX 6000 Ada, PCIe 4.0); the selector traces of v1 were collected on an NVIDIA L4 and
  re-collected on an RTX 6000 Ada (cross-hardware re-collection, see above).

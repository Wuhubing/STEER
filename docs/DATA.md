# Data

## What is in this repository

| Data | Where | License |
|---|---|---|
| Frozen evidence: per-document × per-layer miss tables, committed result tables, systems summaries, preregistration files | `evidence/` | CC-BY-4.0 (`LICENSE-DATA`) |
| Dev trace slices (one dev document per model, compact format; 4 slices, 5.78 MB in total) | `examples/` (`MANIFEST.json`, `golden.json`) | CC-BY-4.0 |
| Whole dev traces (compact format, `*_full_compact.npz`) | GitHub Release assets, used by `python reproduce.py --full` (not tracked in git) | CC-BY-4.0 |

Only **dev (tuning) documents** are published as traces. **Held-out traces are not published.** The held-out results
can be recomputed exactly from the miss tables in `evidence/heldout/` without any trace, and keeping the held-out
documents separate from dev is part of the preregistration protocol. Researchers who need raw held-out traces can
contact the authors.

### Example slices in `examples/`

| File | Content | Used by |
|---|---|---|
| `qwen3_06b_hero3.npz` | Qwen3-0.6B dev document, layers 0 / 11 / 23, all 950 decode steps | `reproduce.py` [1/3] hero-layer replays |
| `qwen3_8b_hero3.npz` | Qwen3-8B dev document, layers 0 / 27 / 33, all 1023 decode steps | `reproduce.py` [1/3] hero-layer replays |
| `qwen3_06b_win128.npz` | Qwen3-0.6B, all 28 layers, a 128-step window (decode steps 411–539) | live pool-z replay (cold cache) |
| `qwen3_8b_win128.npz` | Qwen3-8B, all 36 layers, a 128-step window (decode steps 447–575) | live pool-z replay (cold cache) |

`examples/golden.json` holds the expected miss counts and eviction-sequence / per-step miss sha256 for every replay
of these slices; `examples/MANIFEST.json` holds their sha256. The slices are compact traces, so the frozen P4 rule
(`signal="allrank"`, which reads never-selected pages) cannot be replayed on them: the live 128-step pool replay uses
the dev z-signal pool (`pool-z`), and the frozen P4 row appears in `golden.json` only as a value computed on the
original dense trace. Neither is a held-out result.

Upstream sources: document texts come from LongBench (MIT per its repository). Traces were collected with Qwen3-0.6B
and Qwen3-8B (Apache-2.0). Model revisions and the dataset revision are recorded in `evidence/prereg/splits/*.json`.

## Dense trace format (`.npz`)

One file per document, as written by the trace collector (uncompressed `np.savez`):

| Array | Type / shape | Meaning |
|---|---|---|
| `ranked` | int16 `[T, L, K]` | top-K page ids per decode step and layer, best first; −1 = padding (early steps can select fewer than K pages) |
| `scores` | float16 `[T, L, P]` | Quest selector score of every completed historical page; NaN for pages not completed yet. P = (prompt tokens + 1024) // 16 |
| `rid` | str | document id, e.g. `gov_report/0708332f…` |

`steer.trace.load` validates the schema (unique pages per step, finite scores for every page from its first selection
on) and returns scores as **float32**, matching the research loader.

## Compact format: `steer-eligible-sparse/1` (lossless for the supported replays)

**Idea.** Only pages that have been selected can ever be resident. The z signal reads only selected and resident pages
(its normaliser uses the top-1 and K-th *selected* scores). So per layer we keep only the pages selected at least once
in the slice, and for each kept page only its scores from its first selection onwards.

**Renumbering.** Kept pages are renumbered **monotonically** per layer (compact id c < c′ ⇔ original id p < p′). The
policies' tie-breaks compare page ids (`-p` in the LRU-family keys, `p` in Bélády and in the pool keys), so they keep
the same order. `orig_page_ids` maps compact ids back for display (e.g. "page 1071").

| Array | Type / shape | Meaning |
|---|---|---|
| `format` | str | `"steer-eligible-sparse/1"` |
| `rid` | str | document id |
| `ranked` | int16 (int32 if P ≥ 32768) `[T, L, K]` | selections in compact ids, −1 = padding |
| `page_offsets` | int64 `[L + 1]` | layer l owns kept pages g ∈ [page_offsets[l], page_offsets[l+1]); compact id c = g − page_offsets[l] |
| `orig_page_ids` | int32 `[N]` | original page id of kept page g (strictly increasing within a layer) |
| `first_step` | int32 `[N]` | step (within the slice) at which page g is first selected |
| `score_offsets` | int64 `[N + 1]` | page g's scores are `score_values[score_offsets[g] : score_offsets[g+1]]`, one per step `first_step[g] … T−1` |
| `score_values` | float16 (source dtype) `[M]` | scores copied bit for bit (−0.0 preserved), page-major |
| `layers` | int32 `[L]` | original layer index of each stored layer |
| `step0` | int64 scalar | original decode step of the slice's step 0 |

A slice (a subset of layers and/or a step window) is a **new trace replayed from a cold cache**: eligibility is
recomputed inside the slice. Replays of a window are therefore *not* reproductions of whole-document numbers.

**Exactness (tested in `tests/test_compact_format.py` on random traces with exact ties and −0.0).** Dense and compact
replays give identical counts, and identical per-step victims mapped back to original ids, for: LRU, FIFO, LFU, LRU-2,
ARC, Random, SIEVE, S3-FIFO, current score, score EMA with signal `z` / `raw` / `rank` (modes `all` and `selected`),
power-law kernel with `zero="kth"`, the InfLLM ports, Bélády, and the global pool with kinds `lru` / `belady` / `ema`
with signal `z`.

**Not supported on the compact form** (these read scores of never-selected pages):

* the all-page percentile signal (`signal="allrank"`), and therefore **the frozen P4 pool rule**. Live P4 replays need
  dense traces; the held-out P4 numbers come from the frozen miss tables;
* the ArkVale port (it counts completed pages);
* the decayed softmax sum (`dsum`; its softmax sum runs over a set whose iteration order depends on page ids);
* the power-law kernel with `zero="median"` / `"min"`.

## Numeric semantics

* `steer.simulate` converts each score row with `.tolist()`, so every single-layer policy computes in Python float64,
  independent of the NumPy version.
* `steer.pool` with signal `z` computes in **float32** and writes each step explicitly. All committed evidence was
  produced with NumPy 2.4.6 (NEP 50: `float32 ⊕ Python float → float32`). Under NumPy 1.x the research expression
  would have been promoted to float64. The explicit form gives the evidence semantics on NumPy 1.24+ and 2.x alike
  (`tests/test_pool.py`, `tests/test_pool_spec.py`).
* `steer.pool` with signal `allrank` (frozen P4) is Python float64 throughout and never depended on the NumPy version.
* Tested NumPy versions: 2.4.6 (the evidence environment) and 1.26.4.

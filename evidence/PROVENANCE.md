# Evidence provenance

Everything under `evidence/` is a frozen copy of files from the original research repository at commit
**`e70636c9f8f6e35c1db47428eb003c5bc1ec88e0`** (`e70636c`, committed 2026-12-01T09:52:45−08:00). The commit SHA is
given only as a **verification anchor**. This repository does not depend on the original repository, and nothing
here links to it.

## What "frozen" means

* Every file was read with `git show e70636c:<path>`, so the bytes come from the commit and not from a working tree.
* Files that were uncompressed CSVs in the original are stored gzip-compressed (`.csv.gz`, mtime 0). For each file,
  `MANIFEST.json` (schema `steer-evidence-manifest/2`) records
  * `origin_sha256` / `origin_bytes`: the hash and size of the **original committed bytes**. This is the value that
    `git show e70636c:<origin_path> | sha256sum` prints.
  * `sha256` / `bytes`: the hash and size of the content published here (decompressed for `.gz` copies). It equals
    `origin_sha256` for every file except the 8 redacted files listed below.
  * `stored_sha256` / `stored_bytes`: the same for the file as stored on disk.
  * `origin_path`, `origin_commit`, `stored_as` (`verbatim`, `gzip(original)` or `redacted`), `redactions` (redacted
    files only: placeholder → number of occurrences), and `used_for` (the claim or table that reads the file).
* 94 of the 102 files are byte-for-byte copies of the original content. The other 8, including two preregistration
  documents, differ **only** by the redactions below. Nothing else in them was edited, including internal references
  to paths of the original repository.
* `tests/test_evidence_manifest.py` checks every file against `MANIFEST.json` (all hashes, no extra or missing files,
  no GPU UUID or personal path left). `python -m steer.tables` recomputes the held-out table, the dev main table and
  the ablation from the frozen miss tables and compares them with the committed CSVs byte for byte (tolerance 0). No
  redacted file is an input to those tables.

## Redactions (privacy, before publication)

Before publication, identifying details of the shared lab machine and its users were replaced by neutral placeholders
in square brackets. Square brackets are used instead of angle brackets so that the placeholders also render in Markdown.
The replacement is byte-level, and nothing else in these files changed:

| Category | Placeholder | Applied to |
|---|---|---|
| Host name of the shared lab workstation | `[lab-workstation]` | `prereg/preregistration_8b.md` (3), `prereg/preregistration_v3.md` (2) |
| GPU UUID of card 0 (the card of the 8B preregistration and of the PCIe-peak runs) | `[gpu-uuid-redacted-card0]` | `prereg/preregistration_8b.md` (1), `systems/c1b/c1b_conditions.csv` (2) |
| GPU UUID of the second card (D2 preparation runs) | `[gpu-uuid-redacted-card1]` | `systems/d2/checks.csv` (64, column `prep_source`) |
| Account names of other users of the shared machine (host-load columns `top_other_users`) | `[other-user-1]`, `[other-user-2]` (one placeholder per person, used consistently across files) | `systems/b5/conditions.csv` (7 + 1), `systems/d2/cond.csv` (8 + 4), `systems/c2/c2_conditions.csv` (5), `systems/c3/c3_conditions.csv` (2) |
| Personal paths (`/data/<user>`, `/home/<user>`, local home directories) | `[data-root]`, `[home-dir]`, `[local-home]` | none present after the freeze (the two console logs that contained such paths were not frozen) |

System account names in the same columns (`root`, `messagebus`) and the CPU percentages are unchanged. The two cards
remain distinguishable, so statements such as "the second card had another job" still read correctly. No number used by
any claim was changed.

Hashes of the redacted files (original at `e70636c` → published):

| File | `origin_sha256` (e70636c) | `sha256` (published) | Placeholders × occurrences |
|---|---|---|---|
| `systems/b5/conditions.csv` | `8284be53511922d04bd18c61ba020eedfbf2bf0c3bcd3d9850a45e4466de306f` | `24e9dfb06bb9daa1a77035fde7ff78eec4b086dbb4233be2eca731807984feb0` | `[other-user-1]` × 7; `[other-user-2]` × 1 |
| `systems/d2/checks.csv` | `b1979988ebfff295539be728e59916dd3223c717248ba20390e479525e602b24` | `5064263fa3197f92a0320ffdb44923f9ffc8414abf8960701c32d627f41c8af7` | `[gpu-uuid-redacted-card1]` × 64 |
| `systems/d2/cond.csv` | `ace027cbb1dab7badc005b284405a15fa44fc8fbfc0082a395b5b374e08ad12f` | `f0e117538bc4e4ffcc80f7787ef3f524af2b584187bd1ad7802b4398c768db7b` | `[other-user-1]` × 8; `[other-user-2]` × 4 |
| `systems/c1b/c1b_conditions.csv` | `fa87c5749e456cde9dbb064e85dbf25a55be95e78433368e0eae81e4f7cb9ce8` | `3bfe0ba5bbd4047b7d892e4d999bd5049db8a3590853a3f247b62e3fc485bf05` | `[gpu-uuid-redacted-card0]` × 2 |
| `systems/c2/c2_conditions.csv` | `13a76a34c41076a5e4ba0bc87b25661f4a5a93a1ab79618964bccc471e886f08` | `e64748ed5c4c6fd31e23b1fccfcd42ecf533e5f63f9bbb8748bbf5effc9f6ae5` | `[other-user-1]` × 5 |
| `systems/c3/c3_conditions.csv` | `766897d31502a656758dec8baa4f328bf1c5d154d176307b3ee1a50f5de67c3a` | `be17e5311a8c20fcf5d01d917d63914f3439538ca2eae5368cecbb7a79795278` | `[other-user-1]` × 2 |
| `prereg/preregistration_8b.md` | `1cca687458302c15fef11a3784bf55b00aa2c6b17973933fcd5b45a96e394e4b` | `939f0167862bb2e2d6bc88319b05f4f4b120d4f54df1339d0d4ce107160d697f` | `[lab-workstation]` × 3; `[gpu-uuid-redacted-card0]` × 1 |
| `prereg/preregistration_v3.md` | `8f56f1d74f8442aaca4d4309c340bb193b3be8d87ea1f3ed0185c52c0c37ecbb` | `0375e2bb53532b3594919eb9d25d3ef58664784cb110fd7732ed9102030df434` | `[lab-workstation]` × 2 |

For the preregistration documents this means the published text is not byte-identical to the registered text. The
`origin_sha256` above is the hash of the registered file at `e70636c`, so the registered version can still be checked
against the original history (see below). The literal redacted values are kept by the maintainers outside this
repository. They are not needed to recompute any result.

Contents: 102 files, about 13 MB on disk.

| Folder | What | Used for |
|---|---|---|
| `heldout/` | Per-document × per-layer miss tables of the three preregistered held-out evaluations (63 distinct unseen documents; the third set is evaluated on both models), the v3 criteria files, and the committed held-out table `final_tests.csv` | C1.0, C1.1, C1.8, C4.1–C4.3 |
| `dev/` | Miss tables of the 14 tuning (dev) documents per model, learned-policy totals, and the committed main table, LODO choices and ablation | C1.2–C1.10 (tuning-stage analyses) |
| `pool/` | `results_v3/c4/{dev,8b}`: per-(document, layer, budget) curves of LRU / Bélády / score EMA and whole-document pool runs on dev, plus their summaries | golden reference for live dev replays |
| `systems/` | Frozen GPU measurement summaries: PCIe throughput and simulated slow link (`e_*`, `throughput_ratio_curve.csv`), B1–B4 / C1 (`b_systems/`), B5 kernel v2 (`b5/`), D2 batch under a KV-slot budget (`d2/`), 8B equal-miss KV slots (`d2_slots/`), D4 real PCIe contention (`d4/`), C1b PCIe peak (`c1b/`), C2 full-GPU reference (`c2/`), C3 long context (`c3/`) | C2.1–C2.9, C3.1–C3.10, C4.4–C4.5 |
| `prereg/` | `preregistration.md`, `preregistration_8b.md`, `preregistration_v3.md`, `heldout_results.md`, frozen held-out configurations `splits/heldout_frozen_{v1,8b,v3}.json` and split metadata (document lists, no traces) | timeline below |

Held-out raw traces are not included. The held-out results can be recomputed exactly from the per-document ×
per-layer miss tables above, and no held-out trace is needed for that.

## Timeline that git supports

The original commit history supports **registration before evaluation** for each held-out set. Times are commit
times as recorded by git.

| Test | Registration / freeze | Results | What it shows |
|---|---|---|---|
| v1 (0.6B, L4) | plan approved `bb0ce87` (2026-11-23 11:35 −05) → frozen allocation and linear coefficients `f87e982` (12:34) | report `91f7041` (12:43) → CSV `083f758` (18:58) | The frozen files were committed before the held-out outputs were read (`prereg/heldout_results.md`). No equally detailed record of when raw L4 collection started exists, so we do **not** say "all parameters were committed before the data existed". |
| 8B | registration + freeze `328059e` (2026-11-25 00:35 −08) | `92e70c2` (02:11) | Registration predates the collection start time recorded in the committed manifests. |
| v3 (both models) | registration + freeze `087d53f` (2026-11-26T00:15:29Z) | manifests `1ab7860` → evaluation script `c70f94f` → results `1a96239` | The earliest manifest `started_at` (00:15:47Z) is after registration. Replay, policies and frozen files did not change between `087d53f` and `c70f94f`. |

**What this does not show.** Git cannot rule out reruns that were never committed. The execution logs cited by the v3
report are not in the repository, so the number of executions cannot be checked independently, and the v3 evaluation
script allowed overwriting its outputs. We therefore say only that *the timeline supports registration before
evaluation*. We do not say "evaluated only once". The v3 criterion H1 threshold (0.20) was set after looking at the
first two held-out results; this is a sequential design for a new held-out set, not leakage from the target set. After
the original evaluations, the used held-out sets were also used for read-only post-hoc analyses and for a cross-hardware
re-collection (v1 re-collected on an RTX 6000 Ada).

The appendix "Exact semantics of the global slot pool" in `prereg/preregistration_v3.md` was added on 2026-11-27, after
the v3 evaluation, in response to a code review. It states the semantics of the already-frozen implementation; the
preregistration text before the appendix was not changed.

## How to verify independently

Anyone with a clone of the original repository can check every file:

```bash
python tools/freeze_evidence.py verify --source /path/to/original/clone
# or, for one file (see MANIFEST.json for origin_path and origin_sha256):
git -C /path/to/original/clone show e70636c:<origin_path> | sha256sum
```

`verify` checks `origin_sha256` for every file. For the 8 redacted files it also re-applies the redaction to the
original bytes and checks the published `sha256` and the placeholder counts. That step needs the maintainers' local
list of redacted values; without the list, `verify` checks the original hash only and says so. Anyone can diff a
redacted file against `git show e70636c:<origin_path>`: the only differences are the placeholders listed above.

Git timestamps are self-reported. They show the timeline as recorded in the repository and are not a third-party
timestamp.

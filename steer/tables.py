"""Recompute the reported tables from the frozen per-document x per-layer miss tables in evidence/ (no replay).

    python -m steer.tables            # recompute all tables and compare them with the committed CSVs, byte for byte

Three tables, each a straight port of the research scripts at evidence-v4@e70636c with only the input paths changed:

* held-out  (analysis_v4/final_tests.py): the three preregistered held-out tests (63 unseen documents) re-expressed as
  repeat-miss reduction vs LRU, plus G, with 95 % document-bootstrap CIs.
* main      (analysis_v4/main_table.py): dev main table, both models, B = 96 / 128 (tuning-stage analysis).
* ablation  (analysis_v4/ablation.py): score-EMA ablation, both models (tuning-stage analysis).

The ``source`` column keeps the *original* repository path of each input (as in the committed CSVs); the mapping to
files under evidence/ is evidence/MANIFEST.json.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .stats import Misses, boot_idx, lodo, with_ci, write_csv

EVIDENCE = Path(__file__).resolve().parent.parent / "evidence"


def _origin_map(evidence):
    man = json.loads((Path(evidence) / "MANIFEST.json").read_text())
    return {str((Path(evidence) / e["path"]).resolve()): e["origin_path"] for e in man["files"]}


def _relabel(m, evidence):
    """Replace evidence/ paths in Misses.src by the original repository paths (for the source column)."""
    omap = _origin_map(evidence)
    m.src = {k: omap.get(str(Path(v).resolve()), v) for k, v in m.src.items()}
    return m


# ------------------------------------------------------------------------------------------------------- held-out

HELDOUT_SETS = [
    ("Held-out v1 (0.6B, 21 docs; L4, 2026-11-23)", "heldout/v1_l4_06b_misses.csv.gz",
     "docs/results/longctx_heldout/misses.csv", "docs/heldout_results.md, splits/heldout_frozen_v1.json"),
    ("Held-out v1 re-collected (RTX 6000 Ada, replication-v2)", "heldout/v1_recollected_06b_misses.csv.gz",
     "results_v2/heldout/eval/misses.csv",
     "docs/rerun/s5_replication.md (same frozen configs, same 21 documents, traces re-collected)"),
    ("Held-out 8B (21 docs)", "heldout/8b_misses.csv.gz", "results_v2/ext/8b_heldout/eval/misses.csv",
     "docs/preregistration_8b.md, splits/heldout_frozen_8b.json"),
    ("Held-out v3, 0.6B (21 docs, 2026-11-26)", "heldout/v3_06b_misses.csv.gz", "results_v3/f3/06b/misses.csv.gz",
     "docs/v3/f3_heldout.md, docs/preregistration_v3.md"),
    ("Held-out v3, 8B (21 docs, 2026-11-26)", "heldout/v3_8b_misses.csv.gz", "results_v3/f3/8b/misses.csv.gz",
     "docs/v3/f3_heldout.md, docs/preregistration_v3.md"),
]
HELDOUT_LABELS = {
    "ema": "Score EMA (frozen α), uniform budgets",
    "p2": "Normalised power-law kernel (P2), uniform budgets",
    "alloc_ema": "Per-layer allocation (frozen offline) + EMA, equal total slots",
    "p4": "Global percentile pool (P4), equal total slots",
    "linear": "Linear imitation (frozen, 7 features)",
    "score": "Current score only",
    "dsum": "Decayed softmax sum (InfLLM-style, all residents)",
    "dcount": "Decayed count",
    "lru_same_alloc": "LRU at the offline allocation's per-layer budgets",
    "belady_same_alloc": "Bélády at the offline allocation's per-layer budgets",
    "belady": "Bélády, uniform budgets",
}
HELDOUT_HEADER = ["set", "B", "config", "method", "docs", "repeat_drop", "repeat_drop_lo", "repeat_drop_hi", "G",
                  "G_lo", "G_hi", "miss_rate", "docs_better", "docs_worse", "lru_miss_rate", "first_share", "source",
                  "preregistration"]


def heldout_rows(evidence=EVIDENCE):
    rows = []
    for name, path, origin, prereg in HELDOUT_SETS:
        m = Misses().add_table(Path(evidence) / path)
        for B in (96, 128):
            docs = m.docs(B)
            lru, opt = m.vec("lru", B, docs), m.vec("belady", B, docs)
            comp, acc = m.vec("lru", B, docs, 2), m.vec("lru", B, docs, 0)
            idx = boot_idx(len(docs))
            for c in HELDOUT_LABELS:
                if not m.has(c, B):
                    continue
                st = with_ci(m.vec(c, B, docs), lru, opt, comp, acc, idx)
                rows.append(dict(set=name, B=B, config=c, method=HELDOUT_LABELS[c], docs=len(docs),
                                 lru_miss_rate=lru.sum() / acc.sum(), first_share=comp.sum() / acc.sum(),
                                 **st, source=origin, preregistration=prereg))
    return rows


# ------------------------------------------------------------------------------------------------------- dev tables

def load_06b(evidence=EVIDENCE):
    e = Path(evidence)
    m = Misses()
    m.add_table(e / "dev/06b_s4_misses.csv.gz")
    m.add_table(e / "dev/06b_fixes_misses.csv.gz", configs={"lru", "belady", "s3fifo_alg1"}, prefixes={"holt_std"})
    m.add_table(e / "dev/06b_efficient_dev_misses.csv.gz", configs={"lru", "belady"}, prefixes={"rank"})
    m.add_table(e / "dev/06b_efficient_dev_misses_ext.csv.gz", prefixes={"ema_sel", "ema_rank"})
    m.add_table(e / "dev/06b_b1_misses.csv.gz", configs={"lru", "belady"}, prefixes={"pow_norm_kth"})
    m.add_learned(e / "dev/06b_linear13_learned.csv", "linear13", "misses_dagger")
    m.add_learned(e / "dev/06b_efficient_dev_learned.csv", "linear7", "misses", model="dagger")
    return _relabel(m, e)


def load_8b(evidence=EVIDENCE):
    e = Path(evidence)
    m = Misses()
    m.add_table(e / "dev/8b_replay_misses.csv.gz")
    m.add_table(e / "dev/8b_replay_emarank_misses.csv.gz")
    m.add_table(e / "dev/8b_b1_misses.csv.gz", configs={"lru", "belady", "ema_z"}, prefixes={"pow_norm_kth"})
    m.add_table(e / "dev/8b_dev_misses.csv.gz", configs={"lru", "belady"})
    m.add_learned(e / "dev/8b_linear13_learned.csv", "linear13", "misses_dagger")
    return _relabel(m, e)


def load_models(evidence=EVIDENCE):
    return {"Qwen3-0.6B": load_06b(evidence), "Qwen3-8B": load_8b(evidence)}


MAIN_ROWS = [
    ("FIFO", "fixed", "fifo"),
    ("LFU", "fixed", "lfu"),
    ("Random (5 seeds, mean)", "mean", [f"random:{s}" for s in range(5)]),
    ("S3-FIFO (Algorithm 1, fixed)", "fixed", "s3fifo_alg1"),
    ("LRU-2", "fixed", "lru2"),
    ("SIEVE", "fixed", "sieve"),
    ("ARC", "fixed", "arc"),
    ("**LRU**", "fixed", "lru"),
    ("InfLLM (paper Eq. 1)", "lodo", "infllm_eq1"),
    ("ArkVale (2 + 2 pinned pages)", "fixed", "arkvale:2:2"),
    ("Linear imitation (13 features, DAgger)", "fixed", "linear13"),
    ("**Score EMA (ours)**", "lodo", "ema_z"),
    ("**Normalised power-law kernel (ours)**", "lodo", "pow_norm_kth"),
    ("Bélády (offline optimum)", "fixed", "belady"),
]
MAIN_APPENDIX_ROWS = [
    ("Rank policy (appendix only)", "lodo", "rank"),
    ("Linear imitation (7 features)", "fixed", "linear7"),
    ("InfLLM (code, lru-s)", "lodo", "infllm_lrus"),
    ("Current score only", "fixed", "score"),
]
MAIN_HEADER = ["model", "B", "method", "kind", "repeat_drop", "repeat_drop_lo", "repeat_drop_hi", "miss_rate",
               "miss_rate_lo", "miss_rate_hi", "G", "G_lo", "G_hi", "misses", "docs_better", "docs_worse",
               "lodo_choice", "source"]


def _plain(label):
    return label.replace("*", "")


def _cell(m, kind, arg, B, docs):
    if kind == "fixed":
        if not m.has(arg, B):
            return None, None
        return m.vec(arg, B, docs), None
    if kind == "mean":
        if not all(m.has(c, B) for c in arg):
            return None, None
        return np.mean([m.vec(c, B, docs) for c in arg], axis=0), None
    cfgs = m.configs(arg)
    if not any(m.has(c, B) for c in cfgs):
        return None, None
    return lodo(m, cfgs, B, docs)


def main_rows(models, B):
    """(rows, lodo choices) of the dev main table at budget B (analysis_v4.main_table.build)."""
    rows, choices = [], []
    for name, m in models.items():
        docs = m.docs(B)
        lru, opt = m.vec("lru", B, docs), m.vec("belady", B, docs)
        comp, acc = m.vec("lru", B, docs, 2), m.vec("lru", B, docs, 0)
        idx = boot_idx(len(docs))
        for label, kind, arg in MAIN_ROWS + MAIN_APPENDIX_ROWS:
            pol, ch = _cell(m, kind, arg, B, docs)
            if pol is None:
                rows.append(dict(model=name, B=B, method=_plain(label), source="missing"))
                continue
            st = with_ci(pol, lru, opt, comp, acc, idx)
            if ch is not None:
                cnt = Counter(ch)
                st["lodo_choice"] = " ".join(f"{c}x{n}" for c, n in sorted(cnt.items()))
                choices += [dict(model=name, B=B, method=_plain(label), doc=d, chosen=c) for d, c in zip(docs, ch)]
            src = sorted({m.src.get((c, B), "") for c in ([arg] if kind == "fixed" else
                                                            arg if kind == "mean" else set(ch))})
            rows.append(dict(model=name, B=B, method=_plain(label), kind=kind, **st,
                             source=";".join(s for s in src if s)))
    return rows, choices


ABLATION_ROWS = [
    ("Current score only (no memory)", "fixed", "score"),
    ("EMA of the raw score", "lodo", "ema_raw"),
    ("EMA of the percentile rank only", "lodo", "ema_allrank"),
    ("EMA updated on selected pages only (z)", "lodo", "ema_sel"),
    ("EMA of the rank among the selected pages only (unselected = 0)", "lodo", "ema_rank"),
    ("Holt level + trend, PRR form", "lodo", "holt"),
    ("Holt level + trend, textbook form", "lodo", "holt_std"),
    ("**Score EMA (z, every resident page, every step)**", "lodo", "ema_z"),
]


def ablation_rows(models):
    """Rows of the score-EMA ablation (analysis_v4.ablation)."""
    rows = []
    for name, m in models.items():
        for B in (96, 128):
            docs = m.docs(B)
            lru, opt = m.vec("lru", B, docs), m.vec("belady", B, docs)
            comp, acc = m.vec("lru", B, docs, 2), m.vec("lru", B, docs, 0)
            idx = boot_idx(len(docs))
            ema, _ = lodo(m, m.configs("ema_z"), B, docs)
            for label, kind, arg in ABLATION_ROWS:
                if kind == "fixed":
                    pol, ch = m.vec(arg, B, docs), None
                    grid = [arg]
                else:
                    grid = m.configs(arg)
                    pol, ch = lodo(m, grid, B, docs)
                st = with_ci(pol, lru, opt, comp, acc, idx)
                rep_lru = lambda i: lru[i].sum() - comp[i].sum()  # noqa: E731
                d = lambda i: (ema[i].sum() - pol[i].sum()) / rep_lru(i)  # noqa: E731
                all_i = np.arange(len(docs))
                ds = [d(i) for i in idx]
                rows.append(dict(model=name, B=B, method=label.replace("*", ""), config_family=arg,
                                 grid_size=len(grid), **st, minus_ema=d(all_i),
                                 minus_ema_lo=np.percentile(ds, 2.5), minus_ema_hi=np.percentile(ds, 97.5),
                                 lodo_choice=" ".join(f"{c}x{n}" for c, n in sorted(Counter(ch).items())) if ch else "",
                                 source=";".join(sorted({m.src[(c, B)] for c in (set(ch) if ch else grid)}))))
    return rows


# ------------------------------------------------------------------------------------------------------- checks

def _csv_bytes(rows, header=None):
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.csv"
        write_csv(p, rows, header)
        return p.read_bytes()


def recompute_all(evidence=EVIDENCE):
    """{evidence-relative path of the committed CSV: recomputed bytes}."""
    out = {"heldout/final_tests.csv": _csv_bytes(heldout_rows(evidence), HELDOUT_HEADER)}
    models = load_models(evidence)
    for B in (96, 128):
        rows, choices = main_rows(models, B)
        out[f"dev/main_table_B{B}.csv"] = _csv_bytes(rows, MAIN_HEADER)
        out[f"dev/lodo_choices_B{B}.csv"] = _csv_bytes(choices)
    out["dev/ablation.csv"] = _csv_bytes(ablation_rows(models))
    return out


def check_all(evidence=EVIDENCE):
    """[(path, identical, n_lines)] comparing recomputed tables with the committed CSVs (tolerance 0)."""
    res = []
    for rel, got in recompute_all(evidence).items():
        want = (Path(evidence) / rel).read_bytes()
        res.append((rel, got == want, got.count(b"\n")))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evidence", type=Path, default=EVIDENCE)
    a = ap.parse_args(argv)
    res = check_all(a.evidence)
    for rel, ok, n in res:
        print(f"{'PASS' if ok else 'FAIL'}  {rel}  ({n} lines, tolerance 0)")
    return 0 if all(ok for _, ok, _ in res) else 1


if __name__ == "__main__":
    sys.exit(main())

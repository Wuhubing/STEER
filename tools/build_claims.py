"""Build site/claims.json, every number recomputed from evidence/ (no hand-copied result numbers).

    python tools/build_claims.py                  # write site/claims.json
    python tools/build_claims.py --stdout         # print the JSON instead of writing it
    python tools/build_claims.py --md             # print Markdown table fragments (README / EVIDENCE embedding)
    python tools/build_claims.py --write-md DIR   # write those fragments to DIR/*.md (never touches README.md)

Sources (all under evidence/, sha256 in evidence/MANIFEST.json):

* held-out (63 unseen documents) and dev tables: recomputed from the per-document x per-layer miss logs with
  steer.tables / steer.stats (the same code that reproduces the committed CSVs byte for byte); the ΔG intervals use
  the same paired document bootstrap (2000 reps, seed 0);
* systems: the frozen measurement summaries (they are the lowest level that was committed), read and reduced here;
* layer heterogeneity: recomputed from pool/c4_{dev,8b}_rows.csv.gz (LRU / Bélády curve rows).

Each number is a record {id, claim_id, value, display, evidence_file, evidence_columns, evidence_strength, status}.
`claim_id` is the PAPER_CLAIMS (v5) row the number belongs to; `status` says whether PAPER_CLAIMS quotes it
("quoted_in_paper_claims"), only relates to it ("related_not_quoted"), or is a dev-set descriptive statistic that is
not in PAPER_CLAIMS at all ("dev_descriptive_not_in_paper_claims"). The output is deterministic (no timestamps), so
tools/check_claims.py can rebuild it and compare with tolerance 0.
"""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from steer import tables  # noqa: E402
from steer.stats import Misses, boot_idx, with_ci  # noqa: E402

EVIDENCE = ROOT / "evidence"
OUT = ROOT / "site" / "claims.json"
SCHEMA = "steer-claims/1"

QUOTED = "quoted_in_paper_claims"
RELATED = "related_not_quoted"
DEV_DESC = "dev_descriptive_not_in_paper_claims"
STATUSES = (QUOTED, RELATED, DEV_DESC)

STRENGTHS = {
    "preregistered_test": "preregistered held-out test (criteria, code and parameters committed before evaluation)",
    "tuning_stage_analysis": "tuning-stage analysis on the 14 dev documents per model (exploratory)",
    "system_measurement": "system measurement on real hardware (not preregistered; intervals over runs)",
    "simulated_slow_link": "simulated slow link: real-hardware timing with delay injected per missed byte "
                           "(not a real slow link, no bandwidth contention)",
    "component_timing": "component timing (CUDA events in separate runs)",
    "replay_slot_conversion": "slot-equivalent conversion in replay — not device memory",
    "analytic_estimate": "analytic estimate (formula, not a measurement)",
    "dev_descriptive": "dev-set descriptive statistic (not in PAPER_CLAIMS; not a causal claim)",
}

MINUS = "−"
KV_SLOT_LABEL = "slot-equivalent conversion in replay — not device memory"
SLOW_LINK_LABEL = "simulated slow link (real-hardware timing, delay injected per missed byte; not a real slow link)"


# ------------------------------------------------------------------------------------------------ formatting

def _neg(s):
    return s.replace("-", MINUS)


def f_num(nd):
    return lambda v: _neg(f"{v:.{nd}f}")


def f_signed(nd):
    return lambda v: _neg(f"{v:+.{nd}f}")


def f_pct(nd=1, sign=False):
    return lambda v: _neg(f"{100 * v:{'+' if sign else ''}.{nd}f}%")


def f_pct_short(v):
    """Percent with 1 decimal, or 2 when the value is exact at 2 decimals (0.0625 -> '6.25%', 0.04167 -> '4.2%')."""
    x = 100 * v
    return _neg(f"{x:.2f}%" if abs(x * 100 - round(x * 100)) < 1e-9 and abs(x * 10 - round(x * 10)) > 1e-9
                else f"{x:.1f}%")


def f_rel(nd=1):
    """Throughput ratio r displayed as the relative change r - 1 (e.g. 1.0010 -> '+0.1%')."""
    return lambda v: _neg(f"{100 * (v - 1):+.{nd}f}%")


def f_int(v):
    return f"{int(round(v))}"


def _ci_text(fmt, ci):
    if ci is None:
        return None
    lo, hi = (fmt(x) for x in ci)
    return f"[{lo.rstrip('%')}, {hi.rstrip('%')}]" if lo.endswith("%") else f"[{lo}, {hi}]"


def _f(x):
    """Plain float for JSON (numpy scalars -> float)."""
    return None if x is None else float(x)


class Records:
    """Collects records; ids must be unique."""

    def __init__(self):
        self.ids = set()

    def __call__(self, id, claim_id, value, fmt, evidence_file, columns, strength, status, ci=None, unit=None,
                 note=None, extra=None):
        assert id not in self.ids, f"duplicate claim record id {id}"
        assert strength in STRENGTHS and status in STATUSES, (id, strength, status)
        self.ids.add(id)
        value = _f(value)
        ci = None if ci is None else [_f(ci[0]), _f(ci[1])]
        r = {"id": id, "claim_id": claim_id, "value": value, "display": fmt(value)}
        if ci is not None:
            r["ci95"] = ci
            r["display_ci"] = _ci_text(fmt, ci)
        if unit:
            r["unit"] = unit
        r.update({"evidence_file": evidence_file, "evidence_columns": columns, "evidence_strength": strength,
                  "status": status})
        if note:
            r["note"] = note
        if extra:
            r.update(extra)
        return r


def _read_csv(rel):
    p = EVIDENCE / rel
    with (gzip.open(p, "rt") if str(p).endswith(".gz") else open(p)) as f:
        return list(csv.DictReader(f))


def _read_json(rel):
    return json.loads((EVIDENCE / rel).read_text())


def _pick(rows, **kw):
    out = [r for r in rows if all(str(r[k]) == str(v) for k, v in kw.items())]
    assert len(out) == 1, (kw, len(out))
    return out[0]


def _G(lru, pol, opt, i):
    return (lru[i].sum() - pol[i].sum()) / (lru[i].sum() - opt[i].sum())


# ------------------------------------------------------------------------------------------------ held-out

HELDOUT = [  # key, evidence file, label, model
    ("v1", "heldout/v1_l4_06b_misses.csv.gz", "Held-out v1 (Qwen3-0.6B, 21 docs, preregistered)", "Qwen3-0.6B"),
    ("8b", "heldout/8b_misses.csv.gz", "Held-out 8B (Qwen3-8B, 21 docs, preregistered)", "Qwen3-8B"),
    ("v3_06b", "heldout/v3_06b_misses.csv.gz", "Held-out v3 (Qwen3-0.6B, 21 docs, preregistered)", "Qwen3-0.6B"),
    ("v3_8b", "heldout/v3_8b_misses.csv.gz", "Held-out v3 (Qwen3-8B, same 21 docs, preregistered)", "Qwen3-8B"),
    ("v1_recollected", "heldout/v1_recollected_06b_misses.csv.gz",
     "Held-out v1 re-collected (same 21 docs and frozen configs, traces re-collected; replication)", "Qwen3-0.6B"),
]
METHODS_HELDOUT = [  # config, key, display name, PAPER_CLAIMS row
    ("ema", "steer", "STEER (score EMA, every resident page, every step)", "C1.0"),
    ("p2", "p2", "STEER observation rule + P2 normalised power-law kernel", "C1.1"),
    ("alloc_ema", "alloc_steer", "Static per-layer alloc + STEER (equal total slots)", "C4.1"),
    ("p4", "steer_pool", "STEER-Pool (P4 global percentile pool, equal total slots)", "C4.2"),
    ("score", "current_score", "Current score only", "C1.4"),
    ("dsum", "decayed_sum", "Decayed softmax sum (InfLLM-style, all residents)", "C1.5"),
    ("belady", "belady", "Bélády (offline optimum, replay reference)", "C4.3"),
]
# (set, config) quoted by PAPER_CLAIMS at B = 96
QUOTED_96 = {("v1", "ema"), ("8b", "ema"), ("v3_06b", "ema"), ("v3_8b", "ema"), ("v3_06b", "p2"), ("v3_8b", "p2"),
             ("v1", "alloc_ema"), ("8b", "alloc_ema"), ("v3_06b", "alloc_ema"), ("v3_8b", "alloc_ema"),
             ("v3_06b", "p4"), ("v3_8b", "p4"), ("v3_06b", "belady"), ("v3_8b", "belady"), ("v1", "score"),
             ("8b", "score"), ("v1", "dsum"), ("8b", "dsum"), ("v1_recollected", "ema")}
DELTAS = [  # key, a, b, sets, PAPER_CLAIMS row, quoted budgets
    ("dG_alloc_steer_minus_steer", "alloc_ema", "ema", ("v1", "8b", "v3_06b", "v3_8b", "v1_recollected"), "C4.1",
     {("v1", 96), ("8b", 96)}),
    ("dG_steer_pool_minus_steer", "p4", "ema", ("v3_06b", "v3_8b"), "C4.2",
     {("v3_06b", 96), ("v3_8b", 96), ("v3_06b", 128), ("v3_8b", 128)}),
    ("dG_p2_minus_steer", "p2", "ema", ("v3_06b", "v3_8b"), "C1.1", {("v3_06b", 96), ("v3_8b", 96)}),
]


def build_heldout(R):
    out = {"description": "Preregistered held-out tests: 63 distinct unseen documents (v1 21 on Qwen3-0.6B, 8B 21 on "
                          "Qwen3-8B, v3 the same 21 on both models). Replay on fixed Quest selection traces. "
                          "G = share of the LRU-to-Bélády miss gap closed; repeat-miss reduction vs LRU. "
                          "95% CIs: paired document bootstrap (2000 reps, seed 0). B = GPU slots per layer "
                          "(96 primary, 128 secondary).",
           "sets": {}, "deltas": {}, "summary": {}}
    misses = {k: Misses().add_table(EVIDENCE / p) for k, p, *_ in HELDOUT}
    strength = "preregistered_test"
    for key, path, label, model in HELDOUT:
        m = misses[key]
        sset = {"label": label, "model": model, "evidence_file": path, "budgets": {}}
        for B in (96, 128):
            docs = m.docs(B)
            lru, opt = m.vec("lru", B, docs), m.vec("belady", B, docs)
            comp, acc = m.vec("lru", B, docs, 2), m.vec("lru", B, docs, 0)
            idx = boot_idx(len(docs))
            blk = {"docs": len(docs),
                   "lru_miss_rate": R(f"heldout.{key}.B{B}.lru.miss_rate", "C1.0", lru.sum() / acc.sum(), f_pct(2),
                                      path, "misses/accesses (config lru, summed over docs and layers)", strength,
                                      RELATED),
                   "methods": {}}
            for cfg, mkey, name, cid in METHODS_HELDOUT:
                if not m.has(cfg, B):
                    continue
                st = with_ci(m.vec(cfg, B, docs), lru, opt, comp, acc, idx)
                status = QUOTED if (B == 96 and (key, cfg) in QUOTED_96) else RELATED
                cid_eff = "C1.8" if key == "v1_recollected" else cid
                base = f"heldout.{key}.B{B}.{mkey}"
                cols = f"config={cfg}, B={B}: accesses, misses, compulsory (per doc x layer)"
                blk["methods"][mkey] = {
                    "name": name, "config": cfg,
                    "G": R(base + ".G", cid_eff, st["G"], f_num(3), path, cols, strength, status,
                           ci=(st["G_lo"], st["G_hi"])),
                    "repeat_miss_reduction": R(base + ".repeat_miss_reduction", cid_eff, st["repeat_drop"],
                                               f_pct(1), path, cols, strength, status,
                                               ci=(st["repeat_drop_lo"], st["repeat_drop_hi"])),
                    "docs_better_than_lru": R(base + ".docs_better", cid_eff, st["docs_better"], f_int, path, cols,
                                              strength, status, extra={"of": len(docs)}),
                    "docs_worse_than_lru": R(base + ".docs_worse", cid_eff, st["docs_worse"], f_int, path, cols,
                                             strength, status, extra={"of": len(docs)}),
                }
            sset["budgets"][str(B)] = blk
        out["sets"][key] = sset

    for dkey, a, b, sets, cid, quoted in DELTAS:
        for key in sets:
            m, path = misses[key], dict((h[0], h[1]) for h in HELDOUT)[key]
            for B in (96, 128):
                docs = m.docs(B)
                lru, opt = m.vec("lru", B, docs), m.vec("belady", B, docs)
                x, y = m.vec(a, B, docs), m.vec(b, B, docs)
                allidx = np.arange(len(docs))
                bs = [_G(lru, x, opt, i) - _G(lru, y, opt, i) for i in boot_idx(len(docs))]
                status = QUOTED if (key, B) in quoted else RELATED
                cols = f"configs {a}, {b}, lru, belady at B={B}; ΔG = G({a}) − G({b}), paired doc bootstrap"
                rec = R(f"heldout.{key}.B{B}.{dkey}", "C1.8" if key == "v1_recollected" else cid,
                        _G(lru, x, opt, allidx) - _G(lru, y, opt, allidx), f_signed(3), path, cols,
                        "preregistered_test", status, ci=tuple(np.percentile(bs, [2.5, 97.5])),
                        extra={"docs_fewer_misses": int((x < y).sum()), "of": len(docs)})
                out["deltas"].setdefault(dkey, {}).setdefault(key, {})[str(B)] = rec
                if dkey == "dG_steer_pool_minus_steer":
                    al = m.vec("alloc_ema", B, docs)
                    share = (_G(lru, x, opt, allidx) - _G(lru, y, opt, allidx)) / \
                            (_G(lru, al, opt, allidx) - _G(lru, y, opt, allidx))
                    out["deltas"].setdefault("steer_pool_share_of_offline_alloc_gain", {}).setdefault(key, {})[
                        str(B)] = R(f"heldout.{key}.B{B}.steer_pool_share_of_offline_alloc_gain", "C4.2", share,
                                    f_pct(0), path, "(G(p4) − G(ema)) / (G(alloc_ema) − G(ema))",
                                    "preregistered_test", QUOTED)

    # summary over the three preregistered tests (v1, 8B, v3 on both models)
    test_sets = ("v1", "8b", "v3_06b", "v3_8b")
    docs = set()
    for k in test_sets:
        docs |= set(misses[k].docs(96))
    files = [dict((h[0], h[1]) for h in HELDOUT)[k] for k in test_sets]
    st = {k: out["sets"][k]["budgets"]["96"]["methods"]["steer"] for k in test_sets}
    s = out["summary"]
    s["distinct_heldout_docs"] = R("heldout.summary.distinct_docs", "C1.0", len(docs), f_int, files,
                                   "distinct doc ids over v1, 8B, v3 (v3 shared by both models)",
                                   "preregistered_test", QUOTED)
    s["doc_model_evaluations"] = R("heldout.summary.doc_model_evaluations", "C2.5",
                                   sum(out["sets"][k]["budgets"]["96"]["docs"] for k in test_sets), f_int, files,
                                   "docs per set summed over v1, 8B, v3-0.6B, v3-8B", "preregistered_test", QUOTED)
    s["steer_docs_worse_than_lru"] = R("heldout.summary.steer_docs_worse", "C2.5",
                                       sum(st[k]["docs_worse_than_lru"]["value"] for k in test_sets), f_int, files,
                                       "config ema, B=96: docs with more misses than LRU", "preregistered_test",
                                       QUOTED)
    for name, field, fmt in (("G", "G", f_num(3)), ("repeat_miss_reduction", "repeat_miss_reduction", f_pct(1))):
        vals = [st[k][field]["value"] for k in test_sets]
        s[f"steer_{name}_min"] = R(f"heldout.summary.steer_{name}_min", "C1.0", min(vals), fmt, files,
                                   f"config ema, B=96, min over the 4 set x model evaluations", "preregistered_test",
                                   QUOTED)
        s[f"steer_{name}_max"] = R(f"heldout.summary.steer_{name}_max", "C1.0", max(vals), fmt, files,
                                   f"config ema, B=96, max over the 4 set x model evaluations", "preregistered_test",
                                   QUOTED)
    return out


# ------------------------------------------------------------------------------------------------ dev

DEV_MAIN = {  # main-table label -> (key, PAPER_CLAIMS row, quoted at B96)
    "FIFO": ("fifo", "C1.9", True), "LFU": ("lfu", "C1.9", True),
    "Random (5 seeds, mean)": ("random", "C1.9", True),
    "S3-FIFO (Algorithm 1, fixed)": ("s3fifo", "C1.9", True), "LRU-2": ("lru2", "C1.9", True),
    "SIEVE": ("sieve", "C1.9", True), "ARC": ("arc", "C1.9", True), "LRU": ("lru", "C1.10", True),
    "InfLLM (paper Eq. 1)": ("infllm_port_eq1", "C1.10", True),
    "ArkVale (2 + 2 pinned pages)": ("arkvale_port", "C1.10", True),
    "Linear imitation (13 features, DAgger)": ("linear13", "C1.11", True),
    "Score EMA (ours)": ("steer", "C1.10", True),
    "Normalised power-law kernel (ours)": ("p2", "C1.10", True),
    "Bélády (offline optimum)": ("belady", "C1.10", True),
    "Rank policy (appendix only)": ("rank_policy", "C1.10", False),
    "Linear imitation (7 features)": ("linear7", "C1.11", False),
    "InfLLM (code, lru-s)": ("infllm_port_lrus", "C1.10", True),
    "Current score only": ("current_score", "C1.4", True),
}
DEV_NAMES = {
    "steer": "STEER (score EMA)", "p2": "P2 normalised power-law kernel", "belady": "Bélády (offline optimum)",
    "infllm_port_eq1": "InfLLM port (paper Eq. 1)", "infllm_port_lrus": "InfLLM port (code, lru-s)",
    "arkvale_port": "ArkVale port (2 + 2 pinned pages)", "current_score": "Current score only", "lru": "LRU",
    "random": "Random (5 seeds, mean)",
}
DEV_FILES = {"Qwen3-0.6B": ["dev/06b_s4_misses.csv.gz", "dev/06b_fixes_misses.csv.gz",
                            "dev/06b_efficient_dev_misses.csv.gz", "dev/06b_efficient_dev_misses_ext.csv.gz",
                            "dev/06b_b1_misses.csv.gz", "dev/06b_linear13_learned.csv",
                            "dev/06b_efficient_dev_learned.csv"],
             "Qwen3-8B": ["dev/8b_replay_misses.csv.gz", "dev/8b_replay_emarank_misses.csv.gz",
                          "dev/8b_b1_misses.csv.gz", "dev/8b_dev_misses.csv.gz", "dev/8b_linear13_learned.csv"]}
MODEL_KEY = {"Qwen3-0.6B": "0.6b", "Qwen3-8B": "8b"}
POOL_FILES = {"Qwen3-0.6B": "pool/c4_dev", "Qwen3-8B": "pool/c4_8b"}


def _dev_rec(R, base, cid, st, ev, cols, status, strength="tuning_stage_analysis"):
    d = {"G": R(base + ".G", cid, st["G"], f_num(3), ev, cols, strength, status,
                ci=(st["G_lo"], st["G_hi"]) if "G_lo" in st else None),
         "repeat_miss_reduction": R(base + ".repeat_miss_reduction", cid, st["repeat_drop"], f_pct(1), ev, cols,
                                    strength, status,
                                    ci=(st["repeat_drop_lo"], st["repeat_drop_hi"]) if "repeat_drop_lo" in st
                                    else None)}
    if "docs_better" in st:
        d["docs_better_than_lru"] = R(base + ".docs_better", cid, st["docs_better"], f_int, ev, cols, strength,
                                      status, extra={"of": 14})
        d["docs_worse_than_lru"] = R(base + ".docs_worse", cid, st["docs_worse"], f_int, ev, cols, strength,
                                     status, extra={"of": 14})
    return d


def build_dev(R):
    models = tables.load_models(EVIDENCE)
    main = {"description": "Dev main table: 14 dev documents per model, parameters chosen leave-one-document-out "
                           "(LODO). Tuning-stage analysis, not a held-out result. Recomputed from the dev miss logs "
                           "(identical to evidence/dev/main_table_B{96,128}.csv).", "models": {}}
    by_model = {}
    for B in (96, 128):
        rows, _ = tables.main_rows(models, B)
        for r in rows:
            if r.get("source") == "missing":
                continue
            key, cid, q = DEV_MAIN[r["method"]]
            mk = MODEL_KEY[r["model"]]
            ev = DEV_FILES[r["model"]]
            cols = f"method '{r['method']}' ({r['kind']}), B={B}; committed copy dev/main_table_B{B}.csv"
            status = QUOTED if (q and B == 96) else RELATED
            entry = {"name": DEV_NAMES.get(key, r["method"]), "table_label": r["method"],
                     **_dev_rec(R, f"dev.main.{mk}.B{B}.{key}", cid, r, ev, cols, status)}
            if r.get("lodo_choice"):
                entry["lodo_choice"] = r["lodo_choice"]
            main["models"].setdefault(mk, {"model": r["model"], "budgets": {}})["budgets"].setdefault(str(B), {})[
                key] = entry
            by_model.setdefault((r["model"], B), {})[key] = r

    abl = tables.ablation_rows(models)
    abl_sel = {(r["model"], r["B"]): r for r in abl if r["config_family"] == "ema_sel"}

    ladder = {"description": "Information ablation ladder at B = 96 (dev, tuning-stage). Ordered from no / wrong "
                             "information to the offline optimum. 'Selected-only' = the z-EMA updated only on "
                             "selected pages (unselected pages keep a stale value, no decay); it says nothing about "
                             "other selected-only rules (InfLLM-style decay ≈ LRU here).",
              "order": ["selected_only", "random", "lru", "infllm_port_lrus", "infllm_port_eq1", "arkvale_port",
                        "current_score", "steer", "p2", "alloc_steer", "belady"],
              "models": {}}
    for model in ("Qwen3-0.6B", "Qwen3-8B"):
        mk, B = MODEL_KEY[model], 96
        rows = by_model[(model, B)]
        steps = {}
        r = abl_sel[(model, B)]
        steps["selected_only"] = {
            "name": "Selected-only z-EMA (stale unselected pages)",
            **_dev_rec(R, f"dev.ladder.{mk}.B96.selected_only", "C1.2", r, DEV_FILES[model],
                       "ablation row 'EMA updated on selected pages only (z)' (config family ema_sel), B=96; "
                       "committed copy dev/ablation.csv", QUOTED)}
        for key in ("random", "lru", "infllm_port_lrus", "infllm_port_eq1", "arkvale_port", "current_score", "steer",
                    "p2", "belady"):
            steps[key] = main["models"][mk]["budgets"]["96"][key]
        steps["alloc_steer"] = _dev_alloc(R, model, rows["lru"], rows["belady"])
        ladder["models"][mk] = {"model": model, "steps": steps}
    return main, ladder


def _dev_alloc(R, model, lru_row, opt_row):
    """Static offline (LODO) per-layer allocation + STEER on dev, from the C4 dev summary (not cited by PAPER_CLAIMS;
    the static allocation of C4 is unaffected by the online-branch bug). Repeat-miss reduction uses the compulsory
    misses of the curve rows; LRU / Bélády totals are cross-checked against the dev main table."""
    base = POOL_FILES[model]
    summ = {r["policy"]: r for r in _read_csv(base + "_summary.csv") if r["B"] == "96"}
    comp = 0
    for r in _read_csv(base + "_rows.csv.gz"):
        if r["kind"] == "curve" and r["config"] == "lru" and r["B"] == "96":
            comp += int(r["compulsory"])
    lru, opt, pol = (int(summ[k]["misses"]) for k in ("lru_uniform", "belady_uniform", "alloc_offline_lodo+ema"))
    if lru != int(round(lru_row["misses"])) or opt != int(round(opt_row["misses"])):
        raise ValueError(f"{base}_summary.csv LRU/Bélády totals differ from the dev main table ({model})")
    st = {"G": float(summ["alloc_offline_lodo+ema"]["G_uniform_anchors"]),
          "G_lo": float(summ["alloc_offline_lodo+ema"]["lo"]), "G_hi": float(summ["alloc_offline_lodo+ema"]["hi"]),
          "repeat_drop": (lru - pol) / (lru - comp)}
    d = _dev_rec(R, f"dev.ladder.{MODEL_KEY[model]}.B96.alloc_steer", "C4.1", st,
                 [base + "_summary.csv", base + "_rows.csv.gz"],
                 "policy 'alloc_offline_lodo+ema', B=96: G_uniform_anchors, lo, hi, misses; compulsory from curve "
                 "rows (config lru, B=96)", RELATED)
    d["docs_better_than_uniform_steer"] = R(f"dev.ladder.{MODEL_KEY[model]}.B96.alloc_steer.docs_better_than_steer",
                                            "C4.1", int(summ["alloc_offline_lodo+ema"]["docs_better_than_uniform_ema"]),
                                            f_int, base + "_summary.csv", "docs_better_than_uniform_ema",
                                            "tuning_stage_analysis", RELATED, extra={"of": 14})
    return {"name": "Static per-layer alloc (offline, LODO) + STEER", **d,
            "note": "C4 dev summary; PAPER_CLAIMS quotes no dev number for this row"}


# ------------------------------------------------------------------------------------------------ KV-slot bytes (8B)

def build_kv_slots(R):
    out = {"model": "Qwen3-8B", "label": KV_SLOT_LABEL,
           "description": "Equal-miss slot budgets in trace replay: the fewest per-sequence KV slots at which each "
                          "policy has no more misses than LRU at B slots/layer, converted to bytes at 64 KiB per page "
                          "per layer (16 tok x K,V x 8 heads x 128 dim x bf16). ×batch is a linear conversion. "
                          "Not computed for 0.6B.",
           "not_computed_for": ["Qwen3-0.6B"], "budgets": {}}
    page = int(_pick(_read_csv("systems/b_systems/c1_bandwidth.csv"), config="batch_8b_rerun", batch="1")[
                   "page_bytes"])
    b3 = _pick(_read_csv("systems/b_systems/b3_memory.csv"), model="Qwen3-8B", context="16384", batch="1")
    s = "replay_slot_conversion"
    out["page_bytes_per_layer"] = R("kv_slots.8b.page_bytes", "C2.8", page, f_int,
                                    "systems/b_systems/c1_bandwidth.csv", "page_bytes (config batch_8b_rerun)", s,
                                    QUOTED, unit="bytes")
    for B, rel in ((96, "systems/d2_slots/slots.json"), (128, "systems/d2_slots/slots_B128.json")):
        j = _read_json(rel)
        assert j["target_lru_B"] == B
        lru = j["lru_slots_per_seq"]
        if B == 96 and int(b3["gpu_kv_slots_bytes"]) != lru * page:
            raise ValueError("b3_memory gpu_kv_slots_bytes != lru_slots_per_seq x page_bytes")
        blk = {"lru_slots_per_seq": R(f"kv_slots.8b.B{B}.lru.slots", "C2.7", lru, f_int, rel, "lru_slots_per_seq", s,
                                      QUOTED),
               "lru_mib_per_seq": R(f"kv_slots.8b.B{B}.lru.mib", "C2.8", lru * page / 2 ** 20, f_num(2), rel,
                                    "lru_slots_per_seq x page_bytes / 2^20", s, QUOTED, unit="MiB"),
               "policies": {}}
        for pk, key, name in (("ema", "steer", "STEER"), ("alloc+ema", "alloc_steer", "Static alloc + STEER")):
            slots = j["B_pi"][pk]["slots_per_seq"]
            saved = lru - slots
            base = f"kv_slots.8b.B{B}.{key}"
            blk["policies"][key] = {
                "name": name,
                "slots_per_seq": R(base + ".slots", "C2.7", slots, f_int, rel, f"B_pi.{pk}.slots_per_seq", s, QUOTED),
                "saved_slots": R(base + ".saved_slots", "C2.8", saved, f_int, rel,
                                 f"lru_slots_per_seq − B_pi.{pk}.slots_per_seq", s, QUOTED),
                "saved_mib_per_seq": R(base + ".saved_mib", "C2.8", saved * page / 2 ** 20, f_num(2), rel,
                                       "saved slots x page_bytes / 2^20", s, QUOTED, unit="MiB"),
                "saved_share": R(base + ".saved_share", "C2.7", saved / lru, f_pct_short, rel,
                                 "saved slots / lru_slots_per_seq", s, QUOTED,
                                 note="fewer KV-slot bytes (slot-equivalent in replay), not device memory"),
                "saved_mib_batch32": R(base + ".saved_mib_batch32", "C2.8", 32 * saved * page / 2 ** 20, f_num(1),
                                       rel, "32 x saved slots x page_bytes / 2^20 (linear conversion)", s,
                                       QUOTED if B == 96 else RELATED, unit="MiB"),
            }
        out["budgets"][str(B)] = blk
    shares = [p["saved_share"]["value"] for b in out["budgets"].values() for p in b["policies"].values()]
    out["saved_share_range"] = {
        "min": R("kv_slots.8b.saved_share_min", "C2.7", min(shares), f_pct(1),
                 ["systems/d2_slots/slots.json", "systems/d2_slots/slots_B128.json"], "min saved share", s, QUOTED),
        "max": R("kv_slots.8b.saved_share_max", "C2.7", max(shares), f_pct(1),
                 ["systems/d2_slots/slots.json", "systems/d2_slots/slots_B128.json"], "max saved share", s, QUOTED),
    }
    out["ema_state_bytes_per_seq"] = R("kv_slots.8b.ema_state_bytes", "C2.8", int(b3["ema_state_bytes"]), f_int,
                                       "systems/b_systems/b3_memory.csv", "ema_state_bytes (Qwen3-8B, batch 1)",
                                       "analytic_estimate", QUOTED, unit="bytes")
    return out


# ------------------------------------------------------------------------------------------------ systems

def _ratio_rec(R, id, cid, row, ev, strength, status, cols, vcol="ratio", lo="lo", hi="hi"):
    return R(id, cid, float(row[vcol]), f_rel(1), ev, cols, strength, status, ci=(float(row[lo]), float(row[hi])),
             unit="throughput ÷ LRU", extra={"ratio_display": f_num(3)(float(row[vcol]))})


def build_systems(R):
    sysm = {"description": "System measurements on one GPU type (RTX 6000 Ada, PCIe 4.0 x16). Reported only as "
                           "throughput ÷ LRU under the stated conditions; intervals are over runs (paired bootstrap), "
                           "not over documents. Many runs were on a CPU-contended host (see PAPER_CLAIMS)."}
    sm = "system_measurement"

    # PCIe 4.0 points (real link)
    pts = []
    for rel in ("systems/e_batch_06b/throughput_ratio_curve.csv", "systems/e_batch_8b_rerun/throughput_ratio_curve.csv",
                "systems/e_rest/throughput_ratio_curve.csv"):
        for r in _read_csv(rel):
            if r["policy"] == "lru" or r["simulated"] != "False":
                continue
            quoted = (r["config"], r["R"], r["policy"]) in {
                ("batch_06b", "32", "ema"), ("batch_06b", "32", "alloc_ema"), ("batch_06b", "32", "belady"),
                ("batch_8b", "16", "ema"), ("batch_8b_12k", "32", "ema")}
            pid = f"systems.pcie.{r['config']}.R{r['R']}.{r['policy']}"
            pts.append({"config": r["config"], "batch": int(r["R"]), "policy": r["policy"],
                        "transfer_share_lru": R(pid + ".transfer_share", "C3.1", float(r["transfer_share_lru"]),
                                                f_pct(1), rel, "transfer_share_lru", sm, RELATED),
                        "throughput_ratio": _ratio_rec(R, pid + ".ratio", "C3.2", r, rel, sm,
                                                       QUOTED if quoted else RELATED, "ratio, lo, hi"),
                        "predicted_ratio": R(pid + ".predicted", "C3.3", float(r["d2_predicted_ratio"]), f_rel(1),
                                             rel, "d2_predicted_ratio (linear cost model; not a measurement)",
                                             "analytic_estimate", RELATED)})
    peak = _pick(_read_csv("systems/c1b/c1b_summary.csv"), kind="copy", block_KiB="1048576")
    p64 = _pick(_read_csv("systems/c1b/c1b_summary.csv"), kind="copy", block_KiB="64")
    sysm["pcie4"] = {
        "label": "PCIe 4.0 x16 (real link)",
        "measured_peak_GBps": R("systems.pcie.peak_GBps", "C3.9", float(peak["GBps_median"]), f_num(2),
                                "systems/c1b/c1b_summary.csv", "GBps_median (copy, 1048576 KiB blocks)", sm, QUOTED,
                                unit="GB/s"),
        "measured_peak_share": R("systems.pcie.peak_share", "C3.9", float(peak["share_of_pcie4_x16"]), f_pct(1),
                                 "systems/c1b/c1b_summary.csv", "share_of_pcie4_x16 (copy, 1048576 KiB)", sm, QUOTED),
        "copy_64KiB_GBps": R("systems.pcie.copy64_GBps", "C3.9", float(p64["GBps_median"]), f_num(2),
                             "systems/c1b/c1b_summary.csv", "GBps_median (copy, 64 KiB blocks)", sm, QUOTED,
                             unit="GB/s"),
        "points": pts,
    }

    # simulated slow link (batch 32, the quoted curve)
    rel = "systems/throughput_ratio_curve.csv"
    slow = [r for r in _read_csv(rel) if r["simulated"] == "True"]
    spts = []
    for r in slow:
        pid = f"systems.slow_link.R{r['R']}.d{r['delay_ns_per_byte']}.{r['policy']}"
        spts.append({"config": r["config"], "batch": int(r["R"]), "delay_ns_per_byte": float(r["delay_ns_per_byte"]),
                     "policy": r["policy"],
                     "transfer_share_lru": R(pid + ".transfer_share", "C3.4", float(r["transfer_share_lru"]), f_pct(0),
                                             rel, "transfer_share_lru", "simulated_slow_link", QUOTED),
                     "throughput_ratio": _ratio_rec(R, pid + ".ratio", "C3.4", r, rel, "simulated_slow_link", QUOTED,
                                                    "ratio, lo, hi"),
                     "predicted_ratio": R(pid + ".predicted", "C3.4", float(r["d2_predicted_ratio"]), f_rel(1), rel,
                                          "d2_predicted_ratio (linear cost model; not a measurement)",
                                          "analytic_estimate", RELATED)})
    shares = sorted({float(r["transfer_share_lru"]) for r in slow})
    rng = {"transfer_share_min": R("systems.slow_link.transfer_share_min", "C3.4", shares[0], f_pct(0), rel,
                                   "min transfer_share_lru (simulated)", "simulated_slow_link", QUOTED),
           "transfer_share_max": R("systems.slow_link.transfer_share_max", "C3.4", shares[-1], f_pct(0), rel,
                                   "max transfer_share_lru (simulated)", "simulated_slow_link", QUOTED)}
    for pol in ("ema", "alloc_ema", "belady"):
        rs = sorted((float(r["transfer_share_lru"]), float(r["ratio"])) for r in slow if r["policy"] == pol)
        rng[f"{pol}_ratio_at_min_share"] = R(f"systems.slow_link.{pol}.ratio_at_min_share", "C3.4", rs[0][1],
                                             f_rel(1), rel, f"ratio (policy {pol}, lowest transfer share)",
                                             "simulated_slow_link", QUOTED)
        rng[f"{pol}_ratio_at_max_share"] = R(f"systems.slow_link.{pol}.ratio_at_max_share", "C3.4", rs[-1][1],
                                             f_rel(1), rel, f"ratio (policy {pol}, highest transfer share)",
                                             "simulated_slow_link", QUOTED)
    sysm["simulated_slow_link"] = {"label": SLOW_LINK_LABEL, "policy_names": {
        "ema": "STEER", "alloc_ema": "Static alloc + STEER", "belady": "Bélády"}, "points": spts, "range": rng}

    # D4 real bandwidth contention
    rel = "systems/d4/d4_summary.csv"
    d4 = _read_csv(rel)
    lv = []
    for level in ("control", "25", "50", "75"):
        rows = {r["policy"]: r for r in d4 if r["level"] == level}
        any_r = rows["lru"]
        lid = f"systems.d4.{level}"
        e = {"level": level,
             "interferer_GBps": R(lid + ".interferer_GBps", "C3.7", float(any_r["interferer_gbps"]), f_num(2), rel,
                                  "interferer_gbps", sm, QUOTED, unit="GB/s"),
             "us_per_missed_page": R(lid + ".us_per_miss", "C3.7", float(any_r["d2_us_per_miss"]), f_num(2), rel,
                                     "d2_us_per_miss", sm, QUOTED, unit="µs"),
             "lru_transfer_share": R(lid + ".transfer_share", "C3.7", float(any_r["lru_transfer_share"]), f_pct(1),
                                     rel, "lru_transfer_share", sm, QUOTED),
             "policies": {}}
        for pol in ("ema", "alloc_ema", "belady"):
            r = rows[pol]
            e["policies"][pol] = {
                "throughput_ratio": R(f"{lid}.{pol}.ratio", "C3.7", float(r["ratio_vs_lru"]), f_num(4), rel,
                                      "ratio_vs_lru, ratio_lo, ratio_hi", sm, QUOTED,
                                      ci=(float(r["ratio_lo"]), float(r["ratio_hi"])), unit="throughput ÷ LRU"),
                "measured_minus_predicted_pp": R(f"{lid}.{pol}.measured_minus_predicted", "C3.7",
                                                 100 * (float(r["ratio_vs_lru"]) - float(r["predicted_ratio"])),
                                                 f_signed(2), rel, "100 x (ratio_vs_lru − predicted_ratio)", sm,
                                                 RELATED, unit="percentage points")}
        lv.append(e)
    contended = [e for e in lv if e["level"] != "control"]
    diffs = [p["measured_minus_predicted_pp"]["value"] for e in lv for p in e["policies"].values()]
    sysm["d4_real_contention"] = {
        "label": "Real PCIe bandwidth contention (25–75% of peak by an interfering copy stream)",
        "levels": lv,
        "max_lru_transfer_share": R("systems.d4.max_transfer_share", "C3.7",
                                    max(e["lru_transfer_share"]["value"] for e in contended), f_pct(1), rel,
                                    "max lru_transfer_share over contention levels", sm, QUOTED),
        "measured_minus_predicted_min_pp": R("systems.d4.mmp_min", "C3.7", min(diffs), f_signed(2), rel,
                                             "min over levels and policies", sm, QUOTED, unit="percentage points"),
        "measured_minus_predicted_max_pp": R("systems.d4.mmp_max", "C3.7", max(diffs), f_signed(2), rel,
                                             "max over levels and policies", sm, QUOTED, unit="percentage points"),
        "note": "Real contention kept the LRU transfer share at or below about 12%; the high-transfer-share "
                "points exist only for the simulated slow link.",
    }

    # kernel v2 (B5) — policy phase, 8B 12K batch 32
    rel = "systems/b5/policy_phase.csv"
    pp = _read_csv(rel)
    cfg = {"config": "Qwen3-8B 12K", "R": "32"}
    kv = {"config": "Qwen3-8B, 12K context, batch 32"}
    for impl in ("v1", "v2"):
        r = _pick(pp, policy="lru", impl=impl, **cfg)
        kv[f"lru_policy_phase_ms_{impl}"] = R(f"systems.kernel.lru_policy_ms_{impl}", "C3.6",
                                              float(r["policy_phase_ms"]), f_num(3), rel, "policy_phase_ms, lo, hi",
                                              "component_timing", QUOTED, ci=(float(r["lo"]), float(r["hi"])),
                                              unit="ms/step")
        r = _pick(pp, policy="ema", impl=impl, **cfg)
        kv[f"steer_minus_lru_policy_phase_ms_{impl}"] = R(
            f"systems.kernel.steer_minus_lru_ms_{impl}", "C3.6", float(r[f"minus_lru_{impl}_ms"]), f_num(3), rel,
            f"minus_lru_{impl}_ms, _lo, _hi", "component_timing", QUOTED,
            ci=(float(r[f"minus_lru_{impl}_lo"]), float(r[f"minus_lru_{impl}_hi"])), unit="ms/step")
    rel_t = "systems/b5/throughput.csv"
    tp = _read_csv(rel_t)
    for pol, key in (("ema", "steer"), ("alloc_ema", "alloc_steer")):
        for impl in ("v1", "v2"):
            r = _pick(tp, policy=pol, impl=impl, lru_ref=impl, **cfg)
            kv[f"{key}_throughput_ratio_{impl}"] = R(f"systems.kernel.{key}_ratio_{impl}", "C3.6",
                                                     float(r["ratio_vs_lru"]), f_num(3), rel_t,
                                                     "ratio_vs_lru, ratio_lo, ratio_hi", sm, QUOTED,
                                                     ci=(float(r["ratio_lo"]), float(r["ratio_hi"])),
                                                     unit="throughput ÷ LRU")
    sysm["kernel_v2"] = kv

    # STEER-Pool (P4) Torch path, end to end (C4.5) — honest negative
    pool = []
    for r in tp:
        if r["policy"] == "pool":
            pid = f"systems.pool_torch.{r['config'].replace(' ', '_')}.R{r['R']}.ref_{r['lru_ref']}"
            pool.append({"config": r["config"], "batch": int(r["R"]), "lru_ref": r["lru_ref"],
                         "throughput_ratio": R(pid, "C4.5", float(r["ratio_vs_lru"]), f_num(3), rel_t,
                                               "ratio_vs_lru, ratio_lo, ratio_hi (policy pool, impl torch)", sm,
                                               QUOTED, ci=(float(r["ratio_lo"]), float(r["ratio_hi"])),
                                               unit="throughput ÷ LRU")})
    sysm["steer_pool_torch_end_to_end"] = {
        "label": "STEER-Pool GPU path is a Torch implementation, not in the fused kernel; it is slower than LRU "
                 "end to end (implementation overhead)", "points": pool}

    # correctness / equality checks
    b1 = _read_csv("systems/b_systems/b1_correctness.csv")
    runs = sum(int(r["runs"]) for r in b1)
    chk = _read_csv("systems/d2/checks.csv")
    eqm = _read_csv("systems/d2/equal_miss.csv")
    sysm["checks"] = {
        "token_identical_runs": R("systems.checks.token_identical", "C2.1", sum(int(r["tokens_equal"]) for r in b1),
                                  f_int, "systems/b_systems/b1_correctness.csv", "sum(tokens_equal)", sm, QUOTED,
                                  extra={"of": runs, "display_of": f"{sum(int(r['tokens_equal']) for r in b1)}/{runs}",
                                         "configs": len(b1)}),
        "selected_pages_identical_runs": R("systems.checks.ranks_identical", "C2.1",
                                           sum(int(r["ranks_equal"]) for r in b1), f_int,
                                           "systems/b_systems/b1_correctness.csv", "sum(ranks_equal)", sm, QUOTED,
                                           extra={"of": runs}),
        "token_mismatches": R("systems.checks.token_mismatches", "C2.1", sum(int(r["tokens_unequal"]) for r in b1),
                              f_int, "systems/b_systems/b1_correctness.csv", "sum(tokens_unequal)", sm, QUOTED),
        "gpu_equals_simulator": R("systems.checks.gpu_equals_simulator", "C2.9",
                                  sum(r["gpu_equals_simulator"] == "True" for r in chk), f_int,
                                  "systems/d2/checks.csv", "count(gpu_equals_simulator == True)", sm, QUOTED,
                                  extra={"of": len(chk), "display_of":
                                         f"{sum(r['gpu_equals_simulator'] == 'True' for r in chk)}/{len(chk)}"}),
        "equal_miss_gpu_checks": R("systems.checks.equal_miss", "C2.9",
                                   sum(r["policy_not_above_lru_all"] == "True" for r in eqm), f_int,
                                   "systems/d2/equal_miss.csv", "count(policy_not_above_lru_all == True)", sm, QUOTED,
                                   extra={"of": len(eqm), "display_of":
                                          f"{sum(r['policy_not_above_lru_all'] == 'True' for r in eqm)}/{len(eqm)}",
                                          "exceptions": sorted(f"{r['group']}:{r['config']}" for r in eqm
                                                               if r["policy_not_above_lru_all"] != "True")}),
    }

    # D2: batch under a fixed KV-slot budget (8B)
    rel = "systems/d2/budget.csv"
    bud = _read_csv(rel)
    groups = []
    for g in dict.fromkeys(r["group"] for r in bud):
        rows = {r["policy"]: r for r in bud if r["group"] == g}
        e = {"group": g, "B": rows["lru"]["B"], "lru_seqs": int(rows["lru"]["M_lru_seqs"]), "policies": {}}
        for pol in ("ema", "alloc_ema", "pool"):
            if pol not in rows:
                continue
            r = rows[pol]
            e["policies"][pol] = {
                "seqs": int(r["R"]),
                "throughput_ratio": R(f"systems.d2.{g}.{pol}.ratio", "C4.5" if pol == "pool" else "C2.9",
                                      float(r["ratio_vs_lru"]), f_num(3), rel, "ratio_vs_lru, ratio_lo, ratio_hi",
                                      sm, QUOTED, ci=(float(r["ratio_lo"]), float(r["ratio_hi"])),
                                      unit="throughput ÷ LRU")}
        groups.append(e)
    st = [r for r in bud if r["policy"] in ("ema", "alloc_ema")]
    sysm["d2_kv_slot_budget"] = {
        "label": "Batch under a fixed KV-slot budget (Qwen3-8B): each policy runs the largest batch whose KV slots "
                 "fit the LRU budget", "groups": groups,
        "steer_ratio_min": R("systems.d2.ratio_min", "C2.9", min(float(r["ratio_vs_lru"]) for r in st), f_num(3), rel,
                             "min ratio_vs_lru (ema, alloc_ema)", sm, QUOTED, unit="throughput ÷ LRU"),
        "steer_ratio_max": R("systems.d2.ratio_max", "C2.9", max(float(r["ratio_vs_lru"]) for r in st), f_num(3), rel,
                             "max ratio_vs_lru (ema, alloc_ema)", sm, QUOTED, unit="throughput ÷ LRU"),
        "extra_seqs_min": R("systems.d2.extra_seqs_min", "C2.9", min(int(r["R"]) - int(r["M_lru_seqs"]) for r in st),
                            f_int, rel, "min(R − M_lru_seqs) (ema, alloc_ema)", sm, QUOTED),
        "extra_seqs_max": R("systems.d2.extra_seqs_max", "C2.9", max(int(r["R"]) - int(r["M_lru_seqs"]) for r in st),
                            f_int, rel, "max(R − M_lru_seqs) (ema, alloc_ema)", sm, QUOTED),
    }
    return sysm


# ------------------------------------------------------------------------------------------------ layer heterogeneity

def build_heterogeneity(R):
    out = {"status": DEV_DESC, "label": "dev-set descriptive statistic",
           "description": "Per-layer LRU miss rate on the 14 dev documents per model (LRU curve rows, summed over "
                          "documents). Descriptive only: not in PAPER_CLAIMS, not a held-out result, and not a "
                          "causal explanation of the cross-layer gain.",
           "allowed_wording": "8B layers are more heterogeneous on dev documents (max/min per-layer LRU miss rate "
                              "{8b} vs {06b}), and the cross-layer gain is larger on the preregistered test "
                              "(ΔG {dg8b} vs {dg06b}).",
           "forbidden_wording": "Any causal sentence ('because the layers are heterogeneous, the gain is larger').",
           "models": {}}
    for model, mk in (("Qwen3-0.6B", "0.6b"), ("Qwen3-8B", "8b")):
        rel = POOL_FILES[model] + "_rows.csv.gz"
        A = defaultdict(lambda: np.zeros(2, np.int64))
        for r in _read_csv(rel):
            if r["kind"] == "curve" and r["config"] in ("lru", "belady"):
                A[r["config"], int(r["B"]), int(r["layer"])] += [int(r["accesses"]), int(r["misses"])]
        L = 1 + max(k[2] for k in A)
        budgets = sorted({k[1] for k in A})
        rate = {B: np.array([A["lru", B, l][1] / A["lru", B, l][0] for l in range(L)]) for B in budgets}
        r96 = rate[96]
        gap = np.array([A["lru", 96, l][1] - A["belady", 96, l][1] for l in range(L)], np.float64)
        top = np.argsort(-r96, kind="stable")[: L // 4]
        base = f"dev.layer_heterogeneity.{mk}"
        cols = "kind=curve, config lru (and belady for the gap), B=96: misses / accesses per layer, summed over docs"
        sd = "dev_descriptive"
        out["models"][mk] = {
            "model": model, "layers": L,
            "max_over_min_lru_miss_rate": R(base + ".max_over_min", "DEV.layer_heterogeneity", r96.max() / r96.min(),
                                            lambda v: f"{v:.1f}×", rel, cols, sd, DEV_DESC),
            "coefficient_of_variation": R(base + ".cv", "DEV.layer_heterogeneity", r96.std() / r96.mean(), f_num(2),
                                          rel, cols + " (population std / mean)", sd, DEV_DESC),
            "top_quarter_layers_share_of_lru_belady_gap": R(
                base + ".top_quarter_gap_share", "DEV.layer_heterogeneity", gap[top].sum() / gap.sum(), f_pct(0),
                rel, cols + f"; top {L // 4} layers by LRU miss rate", sd, DEV_DESC),
            "lru_miss_rate_max": R(base + ".miss_rate_max", "DEV.layer_heterogeneity", r96.max(), f_pct(1), rel, cols,
                                   sd, DEV_DESC),
            "lru_miss_rate_min": R(base + ".miss_rate_min", "DEV.layer_heterogeneity", r96.min(), f_pct(2), rel, cols,
                                   sd, DEV_DESC),
            "curves": {"status": DEV_DESC, "claim_id": "DEV.layer_heterogeneity", "evidence_file": rel,
                       "evidence_columns": "kind=curve, config lru: misses / accesses per (layer, B), summed over docs",
                       "B": budgets,
                       "lru_miss_rate_by_layer": {str(B): [round(float(x), 6) for x in rate[B]] for B in budgets},
                       "median_layer_at_B96": int(np.argsort(r96, kind="stable")[L // 2])},
        }
    return out


# ------------------------------------------------------------------------------------------------ assemble

def build(evidence=EVIDENCE):
    assert Path(evidence).resolve() == EVIDENCE.resolve(), "build_claims reads the repository evidence/ only"
    R = Records()
    man = json.loads((EVIDENCE / "MANIFEST.json").read_text())
    heldout = build_heldout(R)
    dev_main, ladder = build_dev(R)
    het = build_heterogeneity(R)
    d = heldout["deltas"]["dG_steer_pool_minus_steer"]
    het["allowed_wording"] = het["allowed_wording"].format(
        **{"8b": het["models"]["8b"]["max_over_min_lru_miss_rate"]["display"],
           "06b": het["models"]["0.6b"]["max_over_min_lru_miss_rate"]["display"],
           "dg8b": d["v3_8b"]["96"]["display"], "dg06b": d["v3_06b"]["96"]["display"]})
    return {
        "schema": SCHEMA,
        "generated_by": "tools/build_claims.py",
        "evidence": {"manifest_sha256": hashlib.sha256((EVIDENCE / "MANIFEST.json").read_bytes()).hexdigest(),
                     "origin_commit": man["origin_commit"], "origin_commit_short": man["origin_commit_short"],
                     "files": len(man["files"])},
        "paper_claims_version": "PAPER_CLAIMS v5 (R5 round 3 PASS, 2026-12-01)",
        "naming": {"STEER": "score EMA of the normalised selector score, every resident page, every step "
                            "(config ema / ema_z)",
                   "Static alloc + STEER": "frozen offline per-layer allocation + STEER, equal total slots "
                                           "(config alloc_ema)",
                   "STEER-Pool": "global percentile pool P4, equal total slots, no offline per-layer statistics "
                                 "(config p4 / pool)",
                   "P2": "normalised power-law kernel on the same signal (config p2 / pow_norm_kth)"},
        "statuses": {QUOTED: "the number is quoted in PAPER_CLAIMS v5 (row claim_id)",
                     RELATED: "same evidence and analysis as row claim_id, but PAPER_CLAIMS does not quote this "
                              "number (e.g. secondary budget); label it accordingly",
                     DEV_DESC: "dev-set descriptive statistic, not in PAPER_CLAIMS; must be labelled "
                               "'dev-set descriptive statistic' and never stated as a cause"},
        "evidence_strengths": STRENGTHS,
        "labels": {"kv_slot_bytes": KV_SLOT_LABEL, "slow_link": SLOW_LINK_LABEL,
                   "replay": "replay on fixed Quest selection traces (changing the policy does not regenerate tokens)",
                   "dev": "dev trace · not held-out"},
        "heldout": heldout,
        "dev_main": dev_main,
        "dev_ladder": ladder,
        "kv_slot_bytes_8b": build_kv_slots(R),
        "systems": build_systems(R),
        "layer_heterogeneity": het,
    }


def dumps(obj):
    return json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=False) + "\n"


# ------------------------------------------------------------------------------------------------ Markdown fragments

def _cell(rec, ci=True):
    if rec is None:
        return "—"
    s = rec["display"]
    if ci and rec.get("display_ci"):
        s += f" {rec['display_ci']}"
    return s


def markdown(c):
    frags = {}
    h = c["heldout"]
    lines = ["| Held-out set | Model | Method | G (gap closed) | Repeat-miss reduction | Docs better than LRU |",
             "|---|---|---|---|---|---|"]
    for key in ("v1", "8b", "v3_06b", "v3_8b"):
        s = h["sets"][key]
        for mk in ("steer", "p2", "alloc_steer", "steer_pool", "belady"):
            m = s["budgets"]["96"]["methods"].get(mk)
            if m is None or (mk == "belady" and not key.startswith("v3")):
                continue
            lines.append(f"| {key} | {s['model']} | {m['name']} | {_cell(m['G'])} | "
                         f"{_cell(m['repeat_miss_reduction'])} | {m['docs_better_than_lru']['display']}/"
                         f"{m['docs_better_than_lru']['of']} |")
    lines.append("")
    lines.append("B = 96 slots per layer; replay on fixed Quest selection traces; 95% CIs from a paired document "
                 "bootstrap. Generated by `tools/build_claims.py` from `evidence/`.")
    frags["heldout"] = "\n".join(lines) + "\n"

    lines = ["| Comparison | Set | ΔG [95% CI] | Docs with fewer misses |", "|---|---|---|---|"]
    names = {"dG_alloc_steer_minus_steer": "Static alloc + STEER − STEER",
             "dG_steer_pool_minus_steer": "STEER-Pool − STEER", "dG_p2_minus_steer": "P2 − STEER"}
    for dk, nm in names.items():
        for key, per in h["deltas"][dk].items():
            if key == "v1_recollected":
                continue
            r = per["96"]
            lines.append(f"| {nm} | {key} | {_cell(r)} | {r['docs_fewer_misses']}/{r['of']} |")
    frags["heldout_deltas"] = "\n".join(lines) + "\n"

    lines = ["| Rung (dev, B = 96) | 0.6B repeat-miss reduction | 0.6B G | 8B repeat-miss reduction | 8B G |",
             "|---|---|---|---|---|"]
    lad = c["dev_ladder"]
    for k in lad["order"]:
        a, b = lad["models"]["0.6b"]["steps"][k], lad["models"]["8b"]["steps"][k]
        lines.append(f"| {a['name']} | {_cell(a['repeat_miss_reduction'], False)} | {_cell(a['G'], False)} | "
                     f"{_cell(b['repeat_miss_reduction'], False)} | {_cell(b['G'], False)} |")
    lines.append("")
    lines.append("Tuning-stage analysis on 14 dev documents per model (LODO parameter choice); not a held-out result.")
    frags["dev_ladder"] = "\n".join(lines) + "\n"

    kv = c["kv_slot_bytes_8b"]
    lines = [f"| Qwen3-8B, budget | Policy | KV slots / seq | Saved MiB / seq | Saved share |", "|---|---|---|---|---|"]
    for B, blk in kv["budgets"].items():
        lines.append(f"| B{B} | LRU | {blk['lru_slots_per_seq']['display']} | — | — |")
        for p in blk["policies"].values():
            lines.append(f"| B{B} | {p['name']} | {p['slots_per_seq']['display']} | {p['saved_mib_per_seq']['display']}"
                         f" | {p['saved_share']['display']} |")
    lines.append("")
    lines.append(f"KV-slot bytes: {KV_SLOT_LABEL}.")
    frags["kv_slot_bytes"] = "\n".join(lines) + "\n"

    sl = c["systems"]["simulated_slow_link"]
    lines = ["| LRU transfer share | STEER | Static alloc + STEER | Bélády |", "|---|---|---|---|"]
    by_share = defaultdict(dict)
    for p in sl["points"]:
        by_share[p["transfer_share_lru"]["display"]][p["policy"]] = p["throughput_ratio"]
    for share, d in by_share.items():
        lines.append(f"| {share} | {_cell(d['ema'])} | {_cell(d['alloc_ema'])} | {_cell(d['belady'])} |")
    lines.append("")
    lines.append(f"Throughput ÷ LRU (relative change, 95% CI over runs), Qwen3-0.6B batch 32, {SLOW_LINK_LABEL}.")
    frags["simulated_slow_link"] = "\n".join(lines) + "\n"

    het = c["layer_heterogeneity"]
    lines = ["| Dev-set descriptive statistic (B = 96) | Qwen3-0.6B | Qwen3-8B |", "|---|---|---|"]
    for k, nm in (("max_over_min_lru_miss_rate", "Max / min per-layer LRU miss rate"),
                  ("coefficient_of_variation", "Coefficient of variation"),
                  ("top_quarter_layers_share_of_lru_belady_gap", "Top-quarter layers' share of the LRU–Bélády gap")):
        lines.append(f"| {nm} | {het['models']['0.6b'][k]['display']} | {het['models']['8b'][k]['display']} |")
    lines.append("")
    lines.append("dev-set descriptive statistic — not in PAPER_CLAIMS, not a causal claim.")
    frags["layer_heterogeneity"] = "\n".join(lines) + "\n"
    return frags


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--stdout", action="store_true", help="print the JSON instead of writing it")
    ap.add_argument("--md", action="store_true", help="print Markdown table fragments")
    ap.add_argument("--write-md", type=Path, metavar="DIR", help="write Markdown fragments to DIR/<name>.md")
    a = ap.parse_args(argv)
    c = build()
    if a.md or a.write_md:
        frags = markdown(c)
        if a.write_md:
            a.write_md.mkdir(parents=True, exist_ok=True)
            for k, v in frags.items():
                (a.write_md / f"{k}.md").write_text(v)
            print(f"wrote {len(frags)} fragments to {a.write_md}")
        else:
            for k, v in frags.items():
                print(f"<!-- claims:{k} -->\n{v}")
        return 0
    text = dumps(c)
    if a.stdout:
        sys.stdout.write(text)
        return 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text)
    print(f"wrote {a.out.relative_to(ROOT) if a.out.is_relative_to(ROOT) else a.out} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

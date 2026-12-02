"""Claims gate: G1 (numbers + provenance) and G1b (banned / qualifier wording) for the README, docs and site.

    python tools/check_claims.py                          # G1 on site/claims.json + G1b on README.md, docs/*.md
    python tools/check_claims.py site/dist/index.html     # also lint (and check data-claim spans in) given files
    python tools/check_claims.py --lint-only FILE ...     # G1b only (no rebuild), e.g. for a quick pre-commit run
    python tools/check_claims.py --json report.json       # machine-readable report as well

G1  numbers and provenance
    * site/claims.json is identical (tolerance 0, every value and display string) to a fresh rebuild from evidence/
      by tools/build_claims.py, and was built from the current evidence/MANIFEST.json;
    * every record carries id, claim_id, value, display, evidence_file, evidence_columns, evidence_strength, status;
      evidence files exist; status / strength are known; dev descriptive statistics are flagged as such;
    * independent cross-checks: the committed tables in evidence/ reproduce byte for byte (steer.tables); held-out,
      dev-main and ablation records equal the committed CSVs at their printed precision; ΔG records equal the frozen
      v3 criteria.json (|diff| < 1e-12); a list of numbers quoted in PAPER_CLAIMS v5 is matched at display precision;
    * in HTML inputs, every <... data-claim="id"> element must name a known record and show its display value.
G1b wording
    * FAIL on unqualified 'faster', 'speedup' / 'speed-up', 'zero-cost', 'first to quantify', 'for free',
      'cost-free' — unless the sentence explicitly negates it ('not faster', 'we do not claim a speedup') or quotes it
      as a banned word;
    * FAIL on status placeholders ('coming soon', 'in progress', 'TBD') and lab-sensitive residue (the lab
      workstation's host name, the lab account name in account / path context, 'GPU-' as in GPU UUIDs, plus every token / UUID listed in the
      maintainer's local tools/redactions.local.json when present) — never exempt;
    * FAIL when 'slow link' is not labelled simulated, when a 4–12 % figure is not labelled KV-slot bytes, when
      'memory saving' appears without 'slot-equivalent' / 'KV-slot', or when one sentence pairs 'held-out', 'trace'
      and 'demo' without negating it.
"""
import argparse
import csv
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

CLAIMS = ROOT / "site" / "claims.json"
EVIDENCE = ROOT / "evidence"
REQUIRED = ("id", "claim_id", "value", "display", "evidence_file", "evidence_columns", "evidence_strength", "status")
CLAIM_ID = re.compile(r"^(C\d+(\.\d+)?|DEV\.[a-z_]+)$")

# numbers as quoted in PAPER_CLAIMS v5 (R5 round 3 PASS): record id -> display string expected
PAPER_ANCHORS = {
    # C1.0 held-out G and repeat-miss reduction, B96
    "heldout.v1.B96.steer.G": "0.281", "heldout.8b.B96.steer.G": "0.272", "heldout.v3_06b.B96.steer.G": "0.281",
    "heldout.v3_8b.B96.steer.G": "0.277",
    "heldout.v1.B96.steer.repeat_miss_reduction": "11.6%", "heldout.8b.B96.steer.repeat_miss_reduction": "10.9%",
    "heldout.v3_06b.B96.steer.repeat_miss_reduction": "11.4%",
    "heldout.v3_8b.B96.steer.repeat_miss_reduction": "11.1%",
    "heldout.summary.distinct_docs": "63", "heldout.summary.doc_model_evaluations": "84",
    "heldout.summary.steer_docs_worse": "0",
    # C1.1 P2
    "heldout.v3_06b.B96.p2.G": "0.328", "heldout.v3_8b.B96.p2.G": "0.320",
    "heldout.v3_06b.B96.dG_p2_minus_steer": "+0.048", "heldout.v3_8b.B96.dG_p2_minus_steer": "+0.043",
    # C4.1 / C4.2 / C4.3
    "heldout.v1.B96.dG_alloc_steer_minus_steer": "+0.120", "heldout.8b.B96.dG_alloc_steer_minus_steer": "+0.252",
    "heldout.v1.B96.alloc_steer.repeat_miss_reduction": "16.6%",
    "heldout.8b.B96.alloc_steer.repeat_miss_reduction": "21.0%",
    "heldout.v3_06b.B96.alloc_steer.repeat_miss_reduction": "16.5%",
    "heldout.v3_8b.B96.alloc_steer.repeat_miss_reduction": "21.4%",
    "heldout.v3_06b.B96.dG_steer_pool_minus_steer": "+0.119", "heldout.v3_8b.B96.dG_steer_pool_minus_steer": "+0.233",
    "heldout.v3_06b.B128.dG_steer_pool_minus_steer": "+0.200", "heldout.v3_8b.B128.dG_steer_pool_minus_steer": "+0.253",
    "heldout.v3_06b.B96.steer_pool.G": "0.400", "heldout.v3_8b.B96.steer_pool.G": "0.510",
    "heldout.v3_06b.B96.steer_pool.repeat_miss_reduction": "16.3%",
    "heldout.v3_8b.B96.steer_pool.repeat_miss_reduction": "20.5%",
    "heldout.v3_06b.B96.steer_pool_share_of_offline_alloc_gain": "96%",
    "heldout.v3_8b.B96.steer_pool_share_of_offline_alloc_gain": "91%",
    "heldout.v3_06b.B128.steer_pool_share_of_offline_alloc_gain": "76%",
    "heldout.v3_8b.B128.steer_pool_share_of_offline_alloc_gain": "63%",
    "heldout.v3_06b.B96.belady.repeat_miss_reduction": "40.6%",
    "heldout.v3_8b.B96.belady.repeat_miss_reduction": "40.1%",
    "heldout.v1.B96.current_score.G": "0.246", "heldout.8b.B96.current_score.G": "0.222",
    "heldout.v1.B96.decayed_sum.G": "0.270", "heldout.8b.B96.decayed_sum.G": "0.271",
    "heldout.v1_recollected.B96.steer.G": "0.279",
    # C1.2 / C1.9 / C1.10 / C1.11 dev, B96
    "dev.ladder.0.6b.B96.selected_only.repeat_miss_reduction": "−67.6%",
    "dev.ladder.8b.B96.selected_only.repeat_miss_reduction": "−85.6%",
    "dev.ladder.0.6b.B96.selected_only.docs_worse": "14", "dev.ladder.8b.B96.selected_only.docs_worse": "14",
    "dev.main.0.6b.B96.random.repeat_miss_reduction": "−26.3%", "dev.main.8b.B96.random.repeat_miss_reduction": "−28.9%",
    "dev.main.0.6b.B96.fifo.repeat_miss_reduction": "−41.3%", "dev.main.8b.B96.fifo.repeat_miss_reduction": "−45.5%",
    "dev.main.0.6b.B96.infllm_port_eq1.repeat_miss_reduction": "1.1%",
    "dev.main.8b.B96.infllm_port_eq1.repeat_miss_reduction": "1.0%",
    "dev.main.0.6b.B96.infllm_port_lrus.repeat_miss_reduction": "0.4%",
    "dev.main.8b.B96.infllm_port_lrus.repeat_miss_reduction": "0.2%",
    "dev.main.0.6b.B96.arkvale_port.repeat_miss_reduction": "8.9%",
    "dev.main.8b.B96.arkvale_port.repeat_miss_reduction": "7.8%",
    "dev.main.0.6b.B96.current_score.repeat_miss_reduction": "10.0%",
    "dev.main.8b.B96.current_score.repeat_miss_reduction": "8.9%",
    "dev.main.0.6b.B96.steer.repeat_miss_reduction": "11.6%", "dev.main.8b.B96.steer.repeat_miss_reduction": "10.9%",
    "dev.main.0.6b.B96.p2.repeat_miss_reduction": "13.3%", "dev.main.8b.B96.p2.repeat_miss_reduction": "12.8%",
    "dev.main.0.6b.B96.belady.repeat_miss_reduction": "41.5%", "dev.main.8b.B96.belady.repeat_miss_reduction": "40.2%",
    "dev.main.0.6b.B96.linear13.repeat_miss_reduction": "13.0%",
    "dev.main.8b.B96.linear13.repeat_miss_reduction": "12.4%",
    "dev.main.0.6b.B96.steer.G": "0.279", "dev.main.8b.B96.steer.G": "0.272",
    "dev.main.0.6b.B96.p2.G": "0.320", "dev.main.8b.B96.p2.G": "0.319",
    # C2.1 / C2.7 / C2.8 / C2.9
    "systems.checks.token_identical": "607", "systems.checks.token_mismatches": "0",
    "systems.checks.gpu_equals_simulator": "64", "systems.checks.equal_miss": "37",
    "kv_slots.8b.B96.lru.slots": "3456", "kv_slots.8b.B96.steer.slots": "3312",
    "kv_slots.8b.B96.alloc_steer.slots": "3240", "kv_slots.8b.B128.lru.slots": "4608",
    "kv_slots.8b.B128.steer.slots": "4356", "kv_slots.8b.B128.alloc_steer.slots": "4064",
    "kv_slots.8b.B96.steer.saved_share": "4.2%", "kv_slots.8b.B96.alloc_steer.saved_share": "6.25%",
    "kv_slots.8b.B128.steer.saved_share": "5.5%", "kv_slots.8b.B128.alloc_steer.saved_share": "11.8%",
    "kv_slots.8b.B96.lru.mib": "216.00", "kv_slots.8b.B96.steer.saved_mib": "9.00",
    "kv_slots.8b.B96.alloc_steer.saved_mib": "13.50", "kv_slots.8b.B128.steer.saved_mib": "15.75",
    "kv_slots.8b.B128.alloc_steer.saved_mib": "34.00", "kv_slots.8b.B96.steer.saved_mib_batch32": "288.0",
    "kv_slots.8b.B96.alloc_steer.saved_mib_batch32": "432.0", "kv_slots.8b.ema_state_bytes": "13824",
    "systems.d2.ratio_min": "0.998", "systems.d2.ratio_max": "1.025", "systems.d2.extra_seqs_min": "1",
    "systems.d2.extra_seqs_max": "4",
    # C3.2 / C3.4 / C3.6 / C3.7 / C3.9 / C4.5
    "systems.pcie.batch_06b.R32.ema.ratio": "+0.1%", "systems.pcie.batch_06b.R32.alloc_ema.ratio": "+0.6%",
    "systems.pcie.batch_06b.R32.belady.ratio": "+4.2%", "systems.pcie.batch_8b.R16.ema.ratio": "−0.5%",
    "systems.pcie.batch_8b_12k.R32.ema.ratio": "−0.2%",
    "systems.slow_link.transfer_share_min": "21%", "systems.slow_link.transfer_share_max": "69%",
    "systems.slow_link.ema.ratio_at_min_share": "+1.3%", "systems.slow_link.ema.ratio_at_max_share": "+7.2%",
    "systems.slow_link.alloc_ema.ratio_at_min_share": "+2.3%",
    "systems.slow_link.alloc_ema.ratio_at_max_share": "+11.3%",
    "systems.slow_link.belady.ratio_at_min_share": "+8.1%", "systems.slow_link.belady.ratio_at_max_share": "+33.6%",
    "systems.kernel.lru_policy_ms_v1": "1.913", "systems.kernel.lru_policy_ms_v2": "0.767",
    "systems.kernel.steer_minus_lru_ms_v1": "0.726", "systems.kernel.steer_minus_lru_ms_v2": "0.316",
    "systems.kernel.steer_ratio_v1": "0.995", "systems.kernel.steer_ratio_v2": "1.004",
    "systems.kernel.alloc_steer_ratio_v1": "1.004", "systems.kernel.alloc_steer_ratio_v2": "1.008",
    "systems.d4.25.interferer_GBps": "6.57", "systems.d4.50.interferer_GBps": "13.12",
    "systems.d4.75.interferer_GBps": "19.61", "systems.d4.control.us_per_miss": "2.82",
    "systems.d4.control.ema.ratio": "1.0101", "systems.d4.25.ema.ratio": "1.0089", "systems.d4.75.belady.ratio": "1.0457",
    "systems.d4.max_transfer_share": "12.1%", "systems.d4.mmp_min": "−0.32", "systems.d4.mmp_max": "−0.14",
    "systems.pcie.peak_GBps": "26.29", "systems.pcie.peak_share": "83.5%", "systems.pcie.copy64_GBps": "17.86",
    "systems.d2.b128_m24.pool.ratio": "0.660", "systems.d2.b128_m32.pool.ratio": "0.742",
    # dev descriptive (brainstorm §3.4; not in PAPER_CLAIMS)
    "dev.layer_heterogeneity.0.6b.max_over_min": "15.7×", "dev.layer_heterogeneity.8b.max_over_min": "34.8×",
    "dev.layer_heterogeneity.0.6b.cv": "0.69", "dev.layer_heterogeneity.8b.cv": "0.76",
    "dev.layer_heterogeneity.0.6b.top_quarter_gap_share": "47%",
    "dev.layer_heterogeneity.8b.top_quarter_gap_share": "51%",
}


# ================================================================================================= G1

def iter_records(obj, path="$"):
    """Yield (json path, record) for every claim record (a dict with 'claim_id' and 'value') and for every
    provenance-bearing data block (a dict with 'claim_id' and 'evidence_file' but no 'value', e.g. curves)."""
    if isinstance(obj, dict):
        if "claim_id" in obj and ("value" in obj or "evidence_file" in obj):
            yield path, obj
            return
        for k, v in obj.items():
            yield from iter_records(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from iter_records(v, f"{path}[{i}]")


def _diff(a, b, path="$", out=None, limit=20):
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if type(a) is not type(b):
        out.append(f"{path}: type {type(a).__name__} != {type(b).__name__}")
    elif isinstance(a, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{path}.{k}: {'missing in file' if k not in a else 'not in rebuild'}")
            else:
                _diff(a[k], b[k], f"{path}.{k}", out, limit)
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            _diff(x, y, f"{path}[{i}]", out, limit)
    elif a != b:
        out.append(f"{path}: file {a!r} != rebuild {b!r}")
    return out


def _g6(x):
    return f"{float(x):.6g}"


def check_g1(claims_path, rebuild=True):
    errors, notes = [], []
    import build_claims as bc
    try:
        text = Path(claims_path).read_text()
        claims = json.loads(text)
    except (OSError, json.JSONDecodeError) as e:
        return [f"G1 cannot read {claims_path}: {e}"], notes
    if claims.get("schema") != bc.SCHEMA:
        errors.append(f"G1 schema {claims.get('schema')!r} != {bc.SCHEMA!r}")

    # provenance completeness
    recs = list(iter_records(claims))
    by_id, n_blocks, n_dup = {}, 0, 0
    for path, r in recs:
        if "value" in r:
            missing = [k for k in REQUIRED if k not in r or r[k] in (None, "", [])]
            if missing:
                errors.append(f"G1 provenance {path} ({r.get('id')}): missing {', '.join(missing)}")
            rid = r.get("id")
            if rid in by_id:
                n_dup += 1
                if by_id[rid] != r:
                    errors.append(f"G1 duplicate record id {rid} with different content ({path})")
            by_id[rid] = r
        else:
            n_blocks += 1
            missing = [k for k in ("claim_id", "evidence_file", "evidence_columns", "status") if not r.get(k)]
            if missing:
                errors.append(f"G1 provenance {path}: data block missing {', '.join(missing)}")
        if not CLAIM_ID.match(str(r.get("claim_id", ""))):
            errors.append(f"G1 provenance {path}: claim_id {r.get('claim_id')!r} is not a PAPER_CLAIMS row or DEV.*")
        if r.get("status") not in bc.STATUSES:
            errors.append(f"G1 provenance {path}: unknown status {r.get('status')!r}")
        if "value" in r and r.get("evidence_strength") not in bc.STRENGTHS:
            errors.append(f"G1 provenance {path}: unknown evidence_strength {r.get('evidence_strength')!r}")
        is_dev = str(r.get("claim_id", "")).startswith("DEV.")
        if is_dev != (r.get("status") == bc.DEV_DESC):
            errors.append(f"G1 provenance {path}: DEV.* claim ids and status {bc.DEV_DESC} must go together")
        files = r.get("evidence_file")
        for f in ([files] if isinstance(files, str) else files or []):
            if not (EVIDENCE / f).is_file():
                errors.append(f"G1 provenance {path}: evidence file evidence/{f} does not exist")
    het = claims.get("layer_heterogeneity", {})
    if het.get("status") != bc.DEV_DESC:
        errors.append(f"G1 layer_heterogeneity.status must be {bc.DEV_DESC!r}")
    for path, r in iter_records(het, "$.layer_heterogeneity"):
        if r.get("status") != bc.DEV_DESC:
            errors.append(f"G1 {path}: heterogeneity statistic not flagged {bc.DEV_DESC}")
    notes.append(f"G1 provenance: {len(by_id)} unique records ({n_dup} identical repeats, e.g. ladder rungs copied "
                 f"from the main table) and {n_blocks} curve data blocks checked")

    # manifest
    import hashlib
    sha = hashlib.sha256((EVIDENCE / "MANIFEST.json").read_bytes()).hexdigest()
    if claims.get("evidence", {}).get("manifest_sha256") != sha:
        errors.append("G1 site/claims.json was built from a different evidence/MANIFEST.json (rebuild it)")

    # PAPER_CLAIMS anchors
    bad = 0
    for rid, want in PAPER_ANCHORS.items():
        r = by_id.get(rid)
        if r is None:
            errors.append(f"G1 anchor {rid}: record missing")
            bad += 1
        elif r["display"] != want:
            errors.append(f"G1 anchor {rid}: display {r['display']!r} != PAPER_CLAIMS {want!r}")
            bad += 1
    notes.append(f"G1 PAPER_CLAIMS anchors: {len(PAPER_ANCHORS) - bad}/{len(PAPER_ANCHORS)} match")

    # independent cross-checks against committed evidence tables
    errors += _cross_check(by_id, notes)

    if rebuild:
        fresh = bc.build()
        d = _diff(claims, fresh)
        if d:
            errors.append(f"G1 site/claims.json differs from a fresh rebuild from evidence/ ({len(d)}+ differences); "
                          "run python tools/build_claims.py")
            errors += ["G1   " + x for x in d]
        elif bc.dumps(fresh) != text:
            errors.append("G1 site/claims.json content equal but not in canonical form; run tools/build_claims.py")
        else:
            notes.append("G1 rebuild: site/claims.json == rebuild from evidence/ (tolerance 0)")
    return errors, notes


def _cross_check(by_id, notes):
    errors = []
    from steer import tables
    res = tables.check_all(EVIDENCE)
    bad = [rel for rel, ok, _ in res if not ok]
    if bad:
        errors.append(f"G1 committed tables do not reproduce from the miss logs: {', '.join(bad)}")
    notes.append(f"G1 steer.tables: {len(res) - len(bad)}/{len(res)} committed tables reproduce byte for byte")

    # held-out records vs committed final_tests.csv
    set_names = {"v1": "Held-out v1 (0.6B", "v1_recollected": "Held-out v1 re-collected", "8b": "Held-out 8B",
                 "v3_06b": "Held-out v3, 0.6B", "v3_8b": "Held-out v3, 8B"}
    cfg_key = {"ema": "steer", "p2": "p2", "alloc_ema": "alloc_steer", "p4": "steer_pool", "score": "current_score",
               "dsum": "decayed_sum", "belady": "belady"}
    n = 0
    with open(EVIDENCE / "heldout/final_tests.csv") as f:
        for row in csv.DictReader(f):
            key = next((k for k, p in set_names.items() if row["set"].startswith(p)), None)
            mk = cfg_key.get(row["config"])
            if key is None or mk is None:
                continue
            base = f"heldout.{key}.B{row['B']}.{mk}"
            for col, rid, part in (("G", ".G", "value"), ("G_lo", ".G", 0), ("G_hi", ".G", 1),
                                   ("repeat_drop", ".repeat_miss_reduction", "value"),
                                   ("repeat_drop_lo", ".repeat_miss_reduction", 0),
                                   ("repeat_drop_hi", ".repeat_miss_reduction", 1),
                                   ("docs_better", ".docs_better", "value"), ("docs_worse", ".docs_worse", "value")):
                r = by_id.get(base + rid)
                if r is None:
                    errors.append(f"G1 final_tests.csv row {key}/{row['B']}/{row['config']}: record {base + rid} missing")
                    continue
                v = r["value"] if part == "value" else r["ci95"][part]
                if _g6(v) != _g6(row[col]):
                    errors.append(f"G1 {base + rid} {col}: {_g6(v)} != final_tests.csv {row[col]}")
                n += 1
    notes.append(f"G1 held-out vs evidence/heldout/final_tests.csv: {n} values compared at printed precision")

    # dev main vs committed main tables, selected-only vs ablation.csv
    import build_claims as bc
    n = 0
    for B in (96, 128):
        with open(EVIDENCE / f"dev/main_table_B{B}.csv") as f:
            for row in csv.DictReader(f):
                if row["source"] == "missing":
                    continue
                key = bc.DEV_MAIN[row["method"]][0]
                base = f"dev.main.{bc.MODEL_KEY[row['model']]}.B{B}.{key}"
                for col, rid, part in (("G", ".G", "value"), ("G_lo", ".G", 0), ("G_hi", ".G", 1),
                                       ("repeat_drop", ".repeat_miss_reduction", "value"),
                                       ("docs_better", ".docs_better", "value")):
                    r = by_id.get(base + rid)
                    if r is None:
                        errors.append(f"G1 main_table_B{B}.csv {row['model']}/{row['method']}: {base + rid} missing")
                        continue
                    v = r["value"] if part == "value" else r["ci95"][part]
                    if _g6(v) != _g6(row[col]):
                        errors.append(f"G1 {base + rid} {col}: {_g6(v)} != main_table_B{B}.csv {row[col]}")
                    n += 1
    with open(EVIDENCE / "dev/ablation.csv") as f:
        for row in csv.DictReader(f):
            if row["config_family"] != "ema_sel" or row["B"] != "96":
                continue
            base = f"dev.ladder.{bc.MODEL_KEY[row['model']]}.B96.selected_only"
            for col, rid in (("G", ".G"), ("repeat_drop", ".repeat_miss_reduction"), ("docs_worse", ".docs_worse")):
                r = by_id.get(base + rid)
                if r is None or _g6(r["value"]) != _g6(row[col]):
                    errors.append(f"G1 {base + rid} != ablation.csv {col} {row[col]}")
                n += 1
    notes.append(f"G1 dev vs evidence/dev/main_table_B*.csv + ablation.csv: {n} values compared at printed precision")

    # ΔG and P4 share vs frozen v3 criteria.json
    n = 0
    for key, rel in (("v3_06b", "heldout/v3_06b_criteria.json"), ("v3_8b", "heldout/v3_8b_criteria.json")):
        crit = json.loads((EVIDENCE / rel).read_text())["budgets"]
        for B, c in crit.items():
            pairs = [(f"heldout.{key}.B{B}.dG_steer_pool_minus_steer", c["p4_minus_uniform_ema"], "docs_p4_fewer"),
                     (f"heldout.{key}.B{B}.dG_p2_minus_steer", c["p2_minus_ema"], "docs_p2_fewer")]
            for rid, cc, docs_key in pairs:
                r = by_id.get(rid)
                if r is None:
                    errors.append(f"G1 {rid} missing")
                    continue
                for got, want in ((r["value"], cc["dG"]), (r["ci95"][0], cc["ci"][0]), (r["ci95"][1], cc["ci"][1])):
                    if abs(got - want) > 1e-12:
                        errors.append(f"G1 {rid}: {got!r} != {rel} {want!r}")
                if r["docs_fewer_misses"] != cc[docs_key]:
                    errors.append(f"G1 {rid}: docs_fewer_misses {r['docs_fewer_misses']} != {rel} {cc[docs_key]}")
                n += 4
            r = by_id.get(f"heldout.{key}.B{B}.steer_pool_share_of_offline_alloc_gain")
            if r is None or abs(r["value"] - c["p4_share_of_offline_gain"]) > 1e-12:
                errors.append(f"G1 {key} B{B} P4 share != {rel} p4_share_of_offline_gain")
            for cfg, mk in (("ema", "steer"), ("p2", "p2"), ("alloc_ema", "alloc_steer"), ("p4", "steer_pool")):
                r = by_id.get(f"heldout.{key}.B{B}.{mk}.G")
                if r is None or abs(r["value"] - c[cfg]["G"]) > 1e-12:
                    errors.append(f"G1 heldout.{key}.B{B}.{mk}.G != {rel} {cfg}.G")
                n += 1
            n += 1
    notes.append(f"G1 v3 ΔG / G / P4 share vs frozen criteria.json: {n} values compared (|diff| < 1e-12)")
    return errors


# ================================================================================================= G1b

NEGATABLE = [
    ("faster", re.compile(r"\bfaster\b", re.I)),
    ("speedup", re.compile(r"\bspeed[- ]?ups?\b", re.I)),
    ("zero-cost", re.compile(r"\bzero[- ]cost\b", re.I)),
    ("first to quantify", re.compile(r"\bfirst\s+to\s+quantify\b", re.I)),
    ("for free", re.compile(r"\bfor\s+free\b|\bcost[- ]free\b", re.I)),
]
NEVER_EXEMPT = [
    ("coming soon", re.compile(r"\bcoming\s+soon\b", re.I)),
    ("in progress", re.compile(r"\bin[- ]progress\b", re.I)),
    ("TBD", re.compile(r"\bTBD\b")),
    # host / account names are assembled from fragments so that this public file does not itself contain them
    ("lab host name", re.compile("wu" + "lab", re.I)),
    # account name only in account / path context, so the author's full name ("W. Wang" spelled out) is allowed
    ("lab account name", re.compile(r"(?:/(?:data|home|users|Users)/|~|\busers/|-u\s+|\buser(?:name)?[=:]\s*)"
                                    + "wei" + "bing" + r"\b|\b" + "wei" + "bing" + r"\d*@", re.I)),
    ("GPU UUID prefix 'GPU-'", re.compile(r"GPU-")),
]
LOCAL_RULES = ROOT / "tools" / "redactions.local.json"


def _local_tokens():
    """Literal values from the maintainer's local redaction rules (absent in public clones)."""
    try:
        rules = json.loads(LOCAL_RULES.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    return [("redacted literal (tools/redactions.local.json)", re.compile(re.escape(k), re.I))
            for k in (*rules.get("tokens", {}), *rules.get("gpu_uuids", {}))]
NEGATION = re.compile(r"\b(not|no|never|nor|without|cannot|can't|don't|doesn't|isn't|aren't|won't|neither|"
                      r"avoid|avoids|banned|forbidden|instead\s+of|rather\s+than)\b|n't\b", re.I)
QUOTED_BANNED = re.compile(r"\b(banned|forbidden|avoid|lint|wording|do not use|never use|not use)\b", re.I)


def _line(text, pos):
    return text.count("\n", 0, pos) + 1


_BOUNDARY = re.compile(r"[.!?][\"')\]*_]*\s+|\n\s*\n|\||\n\s*(?:[*#>-]|\d+\.)\s")


def _sentences(text):
    """[(start, end)] sentence spans: ends at . ! ? + whitespace, blank lines, table cells, list items, headings."""
    spans, start = [], 0
    for m in _BOUNDARY.finditer(text):
        spans.append((start, m.end()))
        start = m.end()
    spans.append((start, len(text)))
    return spans


def _sentence(text, pos, end, spans=None, prev=0):
    """(sentence text containing pos, its start); prev > 0 also prepends that many preceding sentences."""
    spans = spans or _sentences(text)
    i = next(k for k, (a, b) in enumerate(spans) if a <= pos < b or (k == len(spans) - 1))
    a = spans[max(0, i - prev)][0]
    b = spans[i][1]
    while b < end and i + 1 < len(spans):
        i += 1
        b = spans[i][1]
    return text[a:b], a


def _exempt(text, m, limitations, spans):
    sent, s0 = _sentence(text, m.start(), m.end(), spans)
    before = text[max(s0, m.start() - 80):m.start()]
    if NEGATION.search(before):
        return "negated in the same sentence"
    pre, post = text[max(0, m.start() - 1):m.start()], text[m.end():m.end() + 1]
    if pre in "'\"`‘“" and post in "'\"`’”" and QUOTED_BANNED.search(sent):
        return "quoted as a banned word"
    if limitations and NEGATION.search(sent):
        return "LIMITATIONS.md sentence with a negation"
    return None


def lint_text(text, name):
    """[(severity, rule, line, excerpt, reason)]; severity FAIL or EXEMPT."""
    out = []
    flat = text
    limitations = Path(name).name == "LIMITATIONS.md"
    spans = _sentences(flat)
    for rule, rx in NEGATABLE:
        for m in rx.finditer(flat):
            why = _exempt(flat, m, limitations, spans)
            out.append(("EXEMPT" if why else "FAIL", rule, _line(flat, m.start()), _excerpt(flat, m), why or ""))
    for rule, rx in NEVER_EXEMPT + _local_tokens():
        for m in rx.finditer(flat):
            out.append(("FAIL", rule, _line(flat, m.start()), _excerpt(flat, m), ""))
    for m in re.finditer(r"slow\s+link", flat, re.I):
        window = " ".join(flat[max(0, m.start() - 60):m.end()].split())
        if not re.search(r"simulated|not\s+a\s+real|real\s+slow\s+link", window, re.I):
            out.append(("FAIL", "'slow link' not labelled simulated", _line(flat, m.start()), _excerpt(flat, m), ""))
    for m in re.finditer(r"\b4\s*[–-]\s*12\s*%", flat):
        window = " ".join(_sentence(flat, m.start(), m.end(), spans, prev=1)[0].split())   # this + previous sentence
        if "KV-slot" not in window:
            out.append(("FAIL", "4–12 % not labelled KV-slot bytes", _line(flat, m.start()), _excerpt(flat, m), ""))
    for m in re.finditer(r"memory\s+savings?", flat, re.I):
        window = " ".join(_sentence(flat, m.start(), m.end(), spans)[0].split())
        if not re.search(r"slot-equivalent|KV-slot", window):
            out.append(("FAIL", "'memory saving' without slot-equivalent / KV-slot", _line(flat, m.start()),
                        _excerpt(flat, m), ""))
    for m in re.finditer(r"held[- ]out", flat, re.I):
        sent, _ = _sentence(flat, m.start(), m.end(), spans)
        if re.search(r"\btraces?\b", sent, re.I) and re.search(r"\bdemo\b", sent, re.I) and not NEGATION.search(sent):
            out.append(("FAIL", "'held-out' + 'trace' + 'demo' in one sentence", _line(flat, m.start()),
                        _excerpt(flat, m), ""))
    return sorted(out, key=lambda x: (x[2], x[1]))


def _excerpt(text, m, w=50):
    return " ".join(text[max(0, m.start() - w):m.end() + w].split())


def html_to_text(src):
    src = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", src)
    src = re.sub(r"(?s)<!--.*?-->", " ", src)
    src = re.sub(r"(?i)<br\s*/?>|</(p|div|li|h\d|tr|section|figcaption)>", "\n", src)
    return html.unescape(re.sub(r"<[^>]+>", " ", src))


def json_to_text(obj):
    out = []

    def walk(o):
        if isinstance(o, str):
            out.append(o)
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(obj)
    return "\n\n".join(out)


def check_data_claims(src, by_id):
    """G1 for HTML: every data-claim element must reference a record and display its value."""
    errors, n = [], 0
    for m in re.finditer(r'<(\w+)[^>]*\bdata-claim="([^"]+)"[^>]*>(.*?)</\1>', src, re.S):
        rid, inner = m.group(2), " ".join(html_to_text(m.group(3)).split())
        n += 1
        r = by_id.get(rid)
        if r is None:
            errors.append(f"G1 data-claim {rid!r}: no such record in site/claims.json")
            continue
        shown = {r["display"], r.get("display_of", ""), r.get("ratio_display", "")} - {""}
        if inner and not any(s in inner for s in shown):
            errors.append(f"G1 data-claim {rid!r}: shows {inner!r}, claims.json display is {r['display']!r}")
    return errors, n


def lint_paths(paths, by_id=None):
    results, g1 = {}, []
    for p in paths:
        p = Path(p)
        src = p.read_text()
        if p.suffix in (".html", ".htm"):
            text = html_to_text(src)
            if by_id is not None:
                e, n = check_data_claims(src, by_id)
                g1 += e
                if n:
                    g1.append(f"NOTE data-claim spans checked in {p}: {n}")
        elif p.suffix == ".json":
            text = json_to_text(json.loads(src))
        else:
            text = src
        results[str(p)] = lint_text(text, p.name)
    return results, g1


def default_targets():
    return [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]


def _rel(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path, help="extra files to lint (.md, .html, .json)")
    ap.add_argument("--claims", type=Path, default=CLAIMS)
    ap.add_argument("--lint-only", action="store_true", help="G1b only, on the given files (default targets if none)")
    ap.add_argument("--no-rebuild", action="store_true", help="G1 without the full rebuild comparison")
    ap.add_argument("--no-defaults", action="store_true", help="lint only the files given")
    ap.add_argument("--json", type=Path, help="also write a machine-readable report")
    a = ap.parse_args(argv)

    errors, notes = [], []
    by_id = None
    if not a.lint_only:
        e, n = check_g1(a.claims, rebuild=not a.no_rebuild)
        errors += e
        notes += n
        try:
            by_id = {r["id"]: r for _, r in iter_records(json.loads(a.claims.read_text())) if "value" in r}
        except (OSError, json.JSONDecodeError):
            by_id = {}
    targets = ([] if (a.no_defaults or (a.lint_only and a.files)) else default_targets()) + list(a.files)
    if not a.lint_only and a.claims.exists():
        targets.append(a.claims)                                   # labels / names inside claims.json are linted too
    lint, g1html = lint_paths(targets, by_id)
    errors += [x for x in g1html if not x.startswith("NOTE")]
    notes += [x[5:] for x in g1html if x.startswith("NOTE")]

    print("== G1 numbers and provenance" + (" (skipped: --lint-only)" if a.lint_only else ""))
    for n in notes:
        print(f"  ok   {n}")
    for e in errors:
        print(f"  FAIL {e}")
    print("== G1b wording")
    n_fail = n_exempt = 0
    for path, hits in lint.items():
        fails = [h for h in hits if h[0] == "FAIL"]
        ex = [h for h in hits if h[0] == "EXEMPT"]
        n_fail += len(fails)
        n_exempt += len(ex)
        print(f"  {'FAIL' if fails else 'PASS'} {_rel(path)}" + (f"  ({len(ex)} exempted)" if ex else ""))
        for sev, rule, line, exc, why in hits:
            tag = "FAIL  " if sev == "FAIL" else "exempt"
            print(f"      {tag} line {line}: [{rule}] …{exc}…" + (f"  ({why})" if why else ""))
    ok = not errors and n_fail == 0
    print(f"== {'PASS' if ok else 'FAIL'}: G1 {len(errors)} error(s); G1b {n_fail} banned / unqualified hit(s), "
          f"{n_exempt} exempted, {len(lint)} file(s) linted")
    if a.json:
        a.json.write_text(json.dumps({"pass": ok, "g1_errors": errors, "g1_notes": notes,
                                      "g1b": {_rel(p): [dict(zip(("severity", "rule", "line", "excerpt", "reason"), h))
                                                        for h in hits] for p, hits in lint.items()}},
                                     indent=1, ensure_ascii=False) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

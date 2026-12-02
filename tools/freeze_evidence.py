"""Freeze or verify evidence/ against the original research repository at a fixed commit.

    python tools/freeze_evidence.py freeze --source /path/to/original/clone      # (maintainers) rebuild evidence/
    python tools/freeze_evidence.py verify --source /path/to/original/clone      # anyone with the original history

Every file is read with `git show <commit>:<path>` (never from a working tree), so the bytes are the committed
ones. Uncompressed CSVs are stored gzip-compressed (mtime 0, deterministic); MANIFEST.json records the sha256 of
the *original, uncompressed* bytes (`origin_sha256`, what `git show <commit>:<path> | sha256sum` prints) and of the
content published here (`sha256`). Files that were already .gz in the original repository are copied byte for byte.

Redaction: before publication, lab host names, GPU UUIDs, other users' account names and personal paths are replaced
by neutral placeholders. The literal values live in the gitignored tools/redactions.local.json (never committed); this
script only knows the generic GPU-UUID pattern and refuses to write a file that still contains a /data, /home or
/Users path.

Only the standard library is used.
"""
import argparse
import datetime as dt
import gzip
import hashlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE = ROOT / "evidence"
COMMIT = "e70636c"
COMMIT_FULL_HINT = "evidence-v4 branch head on 2026-12-01"

# (stored path under evidence/, original path at COMMIT, used for)
FILES = []


def add(dest, origin, use):
    FILES.append((dest, origin, use))


# --- preregistered held-out tests (63 unseen documents) -------------------------------------------------------------
add("heldout/v1_l4_06b_misses.csv.gz", "docs/results/longctx_heldout/misses.csv", "held-out v1 (0.6B, L4), C1.0")
add("heldout/v1_recollected_06b_misses.csv.gz", "results_v2/heldout/eval/misses.csv",
    "held-out v1 re-collected on RTX 6000 Ada, C1.8")
add("heldout/8b_misses.csv.gz", "results_v2/ext/8b_heldout/eval/misses.csv", "held-out 8B, C1.0")
for m in ("06b", "8b"):
    add(f"heldout/v3_{m}_misses.csv.gz", f"results_v3/f3/{m}/misses.csv.gz", "held-out v3, C1.0 / C1.1 / C4.2")
    add(f"heldout/v3_{m}_criteria.json", f"results_v3/f3/{m}/criteria.json", "held-out v3 criteria H1-H3")
    add(f"heldout/v3_{m}_criteria.txt", f"results_v3/f3/{m}/criteria.txt", "held-out v3 criteria (text)")
    add(f"heldout/v3_{m}_audit.txt", f"results_v3/f3/{m}/audit.txt", "held-out v3 audit")
add("heldout/final_tests.csv", "results_v4/final_tests/final_tests.csv", "committed held-out table (T1 target)")

# --- dev (tuning-stage) main table and ablation ------------------------------------------------------------------------
add("dev/06b_s4_misses.csv.gz", "results_v2/dev/s4/misses.csv.gz", "0.6B dev baselines")
add("dev/06b_fixes_misses.csv.gz", "results_v2/dev/fixes/misses.csv.gz", "0.6B dev S3-FIFO fix, textbook Holt")
add("dev/06b_efficient_dev_misses.csv.gz", "results_v2/dev/efficient_dev/misses.csv", "0.6B dev rank policy")
add("dev/06b_efficient_dev_misses_ext.csv.gz", "results_v2/dev/efficient_dev/misses_ext.csv",
    "0.6B dev selected-only / rank-only EMA")
add("dev/06b_efficient_dev_learned.csv", "results_v2/dev/efficient_dev/learned.csv", "0.6B linear (7 features)")
add("dev/06b_b1_misses.csv.gz", "results_v3/b1/b1_dev/misses.csv.gz", "0.6B dev normalised power law")
add("dev/06b_linear13_learned.csv", "results_v3/learn/linear_dev/learned.csv", "0.6B linear (13 features)")
add("dev/8b_replay_misses.csv.gz", "results_v4/replay_8b/misses.csv.gz", "8B dev baselines")
add("dev/8b_replay_emarank_misses.csv.gz", "results_v4/replay_8b_emarank/misses.csv.gz", "8B dev rank-only EMA")
add("dev/8b_b1_misses.csv.gz", "results_v3/b1/b1_8b/misses.csv.gz", "8B dev normalised power law")
add("dev/8b_dev_misses.csv.gz", "results_v2/ext/8b_dev/misses.csv.gz", "8B dev LRU / Belady cross-check")
add("dev/8b_linear13_learned.csv", "results_v3/learn/linear_8b/learned.csv", "8B linear (13 features)")
for B in (96, 128):
    add(f"dev/main_table_B{B}.csv", f"results_v4/main_table/main_table_B{B}.csv", "committed main table (T1 target)")
    add(f"dev/lodo_choices_B{B}.csv", f"results_v4/main_table/lodo_choices_B{B}.csv", "committed LODO choices")
add("dev/ablation.csv", "results_v4/ablation/ablation.csv", "committed ablation (T1 target)")

# --- cross-layer pool (C4) per-layer curves and pool runs on dev -----------------------------------------------------
for m in ("dev", "8b"):
    add(f"pool/c4_{m}_rows.csv.gz", f"results_v3/c4/{m}/rows.csv.gz",
        "per-(doc, layer, budget) curves of LRU / Belady / EMA and whole-document pool runs (golden reference)")
    for f in ("summary.csv", "shares.csv"):   # summary.txt (console log with local paths) is not frozen
        add(f"pool/c4_{m}_{f}", f"results_v3/c4/{m}/{f}", "C4 dev summary")

# --- systems measurements (frozen CSVs; GPU runs are not re-run by reproduce.py) -------------------------------------
add("systems/throughput_ratio_curve.csv","results_v4/speedup_curve/speedup_curve.csv", "PCIe + simulated slow link, C3")
for f in ("b1_correctness", "b2_compute", "b3_memory", "b4_tails", "c1_bandwidth"):
    add(f"systems/b_systems/{f}.csv", f"results_v4/b_systems/{f}.csv", "B1-B4 / C1, C2.1-C2.4 / C3.5")
for f in ("conditions", "memory_by_phase", "netgain", "phases_per_round", "policy_phase", "throughput", "v2_vs_v1"):
    add(f"systems/b5/{f}.csv", f"results_v4/b5/{f}.csv", "B5 kernel v2 end to end, C3.6 / C4.5")
for f in ("budget", "checks", "cond", "configs", "curve", "effective", "equal_miss", "pred", "split"):
    add(f"systems/d2/{f}.csv", f"results_v4/d2_memory_batch/results/{f}.csv", "D2 batch under a KV-slot budget, C2.9")
for f in ("slots.json", "slots.csv", "slots_B128.json", "slots_B128.csv"):
    add(f"systems/d2_slots/{f}", f"results_v4/d2_memory_batch/slots/{f}", "8B equal-miss KV slots, C2.7")
for f in ("d4_checks", "d4_conditions", "d4_interferer", "d4_summary"):
    add(f"systems/d4/{f}.csv", f"results_v4/d4_contention/summary/{f}.csv", "D4 real PCIe contention, C3.7")
for f in ("c1b_conditions", "c1b_summary"):
    add(f"systems/c1b/{f}.csv", f"results_v4/c1b_pcie/summary/{f}.csv", "C1b PCIe peak, C3.9")
for f in ("c2_conditions", "c2_summary"):
    add(f"systems/c2/{f}.csv", f"results_v4/c2_full_gpu/summary/{f}.csv", "C2 full-GPU reference, C3.8")
for f in ("c3_conditions", "c3_summary"):
    add(f"systems/c3/{f}.csv", f"results_v4/c3_long_context/summary/{f}.csv", "C3 24K / 32K context, C3.10")
for run, files, use in (
        ("batch_06b", ("d2_model", "speedup_curve", "tails", "throughput"), "0.6B PCIe throughput, C3.1-C3.4"),
        ("batch_8b_rerun", ("d2_model", "speedup_curve", "tails", "throughput"), "8B PCIe throughput, C3.1-C3.4"),
        ("rest", ("d2_model", "speedup_curve", "tails", "throughput"), "other PCIe configs, C3.1-C3.5"),
        ("slow_06b", ("d2_model", "speedup_curve", "tails", "throughput"), "simulated slow link, C3.3"),
        ("netgain", ("memory", "netgain", "phases"), "kernel phase timing, C2.6")):
    for f in files:
        stored = "throughput_ratio_curve" if f == "speedup_curve" else f
        add(f"systems/e_{run}/{stored}.csv", f"results_v3/e/{run}/summary/{f}.csv", use)

# --- preregistration (contents unchanged) -------------------------------------------------------------------------------
for f in ("preregistration.md", "preregistration_8b.md", "preregistration_v3.md", "heldout_results.md"):
    add(f"prereg/{f}", f"docs/{f}", "preregistration / held-out report (verbatim)")
for f in ("heldout_frozen_v1.json", "heldout_frozen_8b.json", "heldout_frozen_v3.json", "preregistration.json",
          "longctx_v1.json", "longctx_8b_v1.json", "longctx_v3.json", "longctx_v3_8b.json"):
    add(f"prereg/splits/{f}", f"splits/{f}", "frozen configs and split metadata (no traces)")


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def git_show(src, path):
    return subprocess.run(["git", "-C", str(src), "show", f"{COMMIT}:{path}"], check=True,
                          capture_output=True).stdout


def gz_bytes(raw):
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, compresslevel=9, filename="") as f:
        f.write(raw)
    return buf.getvalue()


REDACTIONS_FILE = ROOT / "tools" / "redactions.local.json"
GPU_UUID = re.compile(rb"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
PATH_RESIDUE = re.compile(rb"/(?:data|home|Users)/[A-Za-z][\w.-]*")


def load_redactions(required):
    """Literal values to redact live in a gitignored local file so that this script never republishes them:
    {"tokens": {literal: placeholder}, "gpu_uuids": {uuid: placeholder}}. Any other GPU UUID is replaced by
    [gpu-uuid-redacted]; any remaining /data|/home|/Users path is an error."""
    if not REDACTIONS_FILE.exists():
        if required:
            raise SystemExit(f"{REDACTIONS_FILE} is missing: it holds the literal values to redact (not in git)")
        return None
    r = json.loads(REDACTIONS_FILE.read_text())
    return {k.encode(): v.encode() for k, v in r["tokens"].items()}, \
           {k.encode(): v.encode() for k, v in r["gpu_uuids"].items()}


def redact(raw, rules):
    """Byte-level replacement; returns (bytes, {placeholder: count}). Tokens are applied longest first, then GPU UUIDs."""
    tokens, uuids = rules
    counts = {}
    for tok in sorted(tokens, key=len, reverse=True):
        n = raw.count(tok)
        if n:
            raw = raw.replace(tok, tokens[tok])
            counts[tokens[tok].decode()] = counts.get(tokens[tok].decode(), 0) + n

    def sub(m):
        ph = uuids.get(m.group(0), b"[gpu-uuid-redacted]")
        counts[ph.decode()] = counts.get(ph.decode(), 0) + 1
        return ph
    raw = GPU_UUID.sub(sub, raw)
    if PATH_RESIDUE.search(raw):
        raise SystemExit(f"unredacted personal path left: {PATH_RESIDUE.search(raw).group(0)!r}")
    return raw, counts


def freeze(src):
    full = subprocess.run(["git", "-C", str(src), "rev-parse", COMMIT], check=True,
                          capture_output=True, text=True).stdout.strip()
    rules = load_redactions(required=True)
    entries = []
    for dest, origin, use in FILES:
        raw = git_show(src, origin)
        content, counts = redact(raw, rules)
        out = EVIDENCE / dest
        out.parent.mkdir(parents=True, exist_ok=True)
        recompress = dest.endswith(".gz") and not origin.endswith(".gz")
        if counts and origin.endswith(".gz"):
            raise SystemExit(f"{origin}: redaction inside an original .gz is not supported")
        stored = gz_bytes(content) if recompress else content
        out.write_bytes(stored)
        kind = ("redacted" if counts else "verbatim")
        e = dict(path=dest, origin_path=origin, origin_commit=full,
                 stored_as=("gzip(redacted)" if counts else "gzip(original)") if recompress else kind,
                 origin_sha256=sha256(raw), origin_bytes=len(raw),
                 sha256=sha256(content), bytes=len(content),
                 stored_sha256=sha256(stored), stored_bytes=len(stored), used_for=use)
        if counts:
            e["redactions"] = counts
        entries.append(e)
    manifest = dict(
        schema="steer-evidence-manifest/2",
        origin_commit=full, origin_commit_short=COMMIT, origin_note=COMMIT_FULL_HINT,
        frozen_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        sha256_semantics="origin_sha256 = sha256 of the original committed bytes (git show <commit>:<origin_path>); "
                         "sha256 = sha256 of the content in this repository (decompressed for gzip(...) files; equal "
                         "to origin_sha256 unless the file was redacted); stored_sha256 = sha256 of the stored file",
        redaction_note="Files with a 'redactions' entry had lab host names, GPU UUIDs, other users' account names "
                       "and personal paths replaced by the placeholders listed (placeholder: occurrences); nothing "
                       "else changed. See PROVENANCE.md.",
        files=entries)
    (EVIDENCE / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    n_red = sum("redactions" in e for e in entries)
    print(f"froze {len(entries)} files from {full} ({n_red} redacted)")


def verify(src):
    """Check origin_sha256 against the original history; with the local redaction file, also re-apply the
    redaction to the original bytes and check sha256 of the published content."""
    man = json.loads((EVIDENCE / "MANIFEST.json").read_text())
    rules = load_redactions(required=False)
    bad = 0
    for e in man["files"]:
        raw = subprocess.run(["git", "-C", str(src), "show", f"{e['origin_commit']}:{e['origin_path']}"],
                             check=True, capture_output=True).stdout
        ok = sha256(raw) == e["origin_sha256"]
        note = ""
        if "redactions" in e:
            if rules is None:
                note = "  (redacted: original hash checked; redaction not re-derived without the local rules file)"
            else:
                content, counts = redact(raw, rules)
                ok &= sha256(content) == e["sha256"] and counts == e["redactions"]
                note = "  (redaction re-derived)"
        else:
            ok &= e["sha256"] == e["origin_sha256"]
        bad += not ok
        print(("OK  " if ok else "BAD ") + e["path"] + note)
    print(f"{len(man['files']) - bad}/{len(man['files'])} files match {man['origin_commit']}")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["freeze", "verify"])
    ap.add_argument("--source", type=Path, required=True, help="a clone of the original repository")
    a = ap.parse_args()
    if a.cmd == "freeze":
        freeze(a.source)
        return 0
    return verify(a.source)


if __name__ == "__main__":
    sys.exit(main())

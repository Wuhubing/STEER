"""`python reproduce.py --quick --json ...` (and --tables) exits 0 with every check PASS, keeps the mandatory scope
labels, and never uses forbidden wording."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN = ("faster", "speedup", "zero-cost", "first to quantify")
LABELS = ("live pool-z (dev z-signal; frozen preregistered P4 uses allrank)",
          "128-step window, cold cache; single-doc dev slice — headline numbers below",
          "slot-equivalent conversion in replay — not device memory")


def run(tmp_path, *args):
    out = tmp_path / "rep.json"
    p = subprocess.run([sys.executable, str(ROOT / "reproduce.py"), *args, "--json", str(out)], cwd=ROOT,
                       capture_output=True, text=True, timeout=600)
    return p, json.loads(out.read_text())


def test_quick(tmp_path):
    p, rec = run(tmp_path, "--quick")
    assert p.returncode == 0, p.stdout + p.stderr
    assert rec["mode"] == "quick" and rec["all_pass"] and rec["verdict"] == "ALL PASS"
    assert rec["passed"] == rec["total"] and rec["total"] >= 100
    assert all(c["status"] == "PASS" for c in rec["checks"])
    assert {c["section"] for c in rec["checks"]} == {"evidence", "replay", "tables", "systems"}
    ev = rec["sections"]["evidence"]
    assert ev["files"] == ev["files_ok"] == 102 and ev["example_slices_ok"] == 4
    assert rec["sections"]["systems"]["gpu_token_identical"] == [607, 607]
    assert rec["sections"]["systems"]["gpu_equals_simulator"] == [64, 64]
    text = p.stdout
    for lab in LABELS:
        assert lab in text
    assert "ALL PASS" in text.splitlines()[-1]
    low = (text + json.dumps(rec)).lower()
    for w in FORBIDDEN:
        assert w not in low
    # the live pool row is the z-signal variant, never presented as the frozen P4
    pool_rows = [r for r in rec["sections"]["replay"]["window"] if r["kind"] == "pool" and "ema" in r["config"]]
    assert pool_rows and all(":z:" in r["config"] and r["label"].startswith("live pool-z") for r in pool_rows)
    assert all(r["golden"] is None for r in rec["sections"]["replay"]["window"] if "allrank" in r["config"])


def test_tables(tmp_path):
    p, rec = run(tmp_path, "--tables")
    assert p.returncode == 0, p.stdout + p.stderr
    assert rec["all_pass"] and {c["section"] for c in rec["checks"]} == {"evidence", "tables", "systems"}


@pytest.mark.parametrize("mode", ["--full"])
def test_full_without_release_is_not_a_pass(tmp_path, mode):
    p, rec = run(tmp_path, mode, "--release-dir", str(tmp_path / "missing"))
    assert p.returncode == 2 and not rec["all_pass"]
    assert rec["sections"]["full"]["status"] == "not_run"

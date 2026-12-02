"""G1 / G1b claims gate (tools/build_claims.py, tools/check_claims.py)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import build_claims  # noqa: E402
import check_claims  # noqa: E402


@pytest.fixture(scope="module")
def built():
    return build_claims.build()


def test_claims_json_is_current(built):
    """site/claims.json equals a fresh rebuild from evidence/ (tolerance 0)."""
    assert (ROOT / "site/claims.json").read_text() == build_claims.dumps(built)


def test_g1_passes():
    errors, _ = check_claims.check_g1(ROOT / "site/claims.json", rebuild=False)
    assert errors == []


def test_every_record_has_provenance(built):
    recs = [r for _, r in check_claims.iter_records(built) if "value" in r]
    assert len(recs) > 500
    for r in recs:
        for k in check_claims.REQUIRED:
            assert r.get(k) not in (None, ""), (r.get("id"), k)


def test_heterogeneity_is_flagged_descriptive(built):
    het = built["layer_heterogeneity"]
    assert het["status"] == "dev_descriptive_not_in_paper_claims"
    for _, r in check_claims.iter_records(het):
        assert r["status"] == "dev_descriptive_not_in_paper_claims"


def test_kv_slot_label(built):
    assert built["kv_slot_bytes_8b"]["label"] == "slot-equivalent conversion in replay — not device memory"


@pytest.mark.parametrize("text,rule", [
    ("STEER is faster than LRU.", "faster"),
    ("A 7% speedup on PCIe.", "speedup"),
    ("The method is zero-cost.", "zero-cost"),
    ("We are the first to quantify it.", "first to quantify"),
    ("Release coming soon.", "coming soon"),
    ("Status: in progress.", "in progress"),
    ("Numbers TBD.", "TBD"),
    ("Ran on " + "wu" + "lab7.", "lab host name"),            # fragments: no sensitive literal in this file
    ("Login as " + "wei" + "bing@host first.", "lab account name"),
    ("Run with sudo -u " + "wei" + "bing now.", "lab account name"),
    ("Card GPU-1a2b3c4d.", "GPU UUID prefix 'GPU-'"),
    ("On a slow link STEER gains more.", "'slow link' not labelled simulated"),
    ("STEER saves 4–12 % of memory.", "4–12 % not labelled KV-slot bytes"),
    ("A memory saving of 9 MiB.", "'memory saving' without slot-equivalent / KV-slot"),
    ("The demo replays a held-out trace.", "'held-out' + 'trace' + 'demo' in one sentence"),
])
def test_lint_flags(text, rule):
    hits = [h for h in check_claims.lint_text(text, "X.md") if h[0] == "FAIL"]
    assert [h[1] for h in hits] == [rule]


@pytest.mark.parametrize("text", [
    "We do not claim a speedup.",
    "STEER is not faster on a real PCIe link.",
    "On a simulated slow link the ratio is 1.072.",
    "It needs 4–12 % fewer KV-slot bytes.",
    "The demo replays a dev trace, not a held-out trace.",
    "Authors: Jiayu Li, Mingxi Wang, " + "Wei" + "bing Wang, Xiaoyang Wu, Xihang Yu.",
])
def test_lint_exempts(text):
    assert [h for h in check_claims.lint_text(text, "X.md") if h[0] == "FAIL"] == []


def test_docs_pass_lint():
    res, _ = check_claims.lint_paths(check_claims.default_targets())
    assert {p: [h for h in hits if h[0] == "FAIL"] for p, hits in res.items()} == {p: [] for p in res}

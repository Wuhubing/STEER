"""Table statistics (migrated from tests/test_analysis_v4.py at evidence-v4@e70636c) and the T1 check: every committed
table recomputed from the frozen miss tables in evidence/ is byte-identical (tolerance 0)."""
import csv
import gzip

import numpy as np
import pytest

from steer import stats as common
from steer import tables


def _table(path, rows):
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc", "layer", "config", "B", "accesses", "misses", "compulsory"])
        w.writerows(rows)


def test_misses_pools_layers_and_checks_lru(tmp_path):
    p = tmp_path / "a.csv.gz"
    _table(p, [("d1", 0, "lru", 96, 100, 10, 2), ("d1", 1, "lru", 96, 100, 12, 3), ("d1", 0, "x:1", 96, 100, 8, 2),
               ("d1", 1, "x:1", 96, 100, 9, 3), ("d1", 0, "lru_fine", 104, 100, 7, 2)])
    m = common.Misses().add_table(p)
    assert list(m.M["lru", 96]["d1"]) == [200, 22, 5]
    assert m.has("lru", 104)              # lru_fine is read as lru
    q = tmp_path / "b.csv.gz"
    _table(q, [("d1", 0, "lru", 96, 100, 11, 2), ("d1", 1, "lru", 96, 100, 12, 3)])
    with pytest.raises(ValueError):
        common.Misses().add_table(p).add_table(q)   # conflicting LRU totals
    r = tmp_path / "c.csv.gz"
    _table(r, [("d1", 0, "x:1", 96, 100, 1, 2)])
    m2 = common.Misses().add_table(p).add_table(r)
    assert m2.M["x:1", 96]["d1"][1] == 17      # the first table listed stays the source


def test_lodo_picks_on_the_other_documents_with_name_ties():
    m = common.Misses()
    docs = ["a", "b", "c"]
    vals = {"f:1": [10, 10, 1], "f:2": [5, 5, 50], "f:0": [10, 10, 1]}
    for c, v in vals.items():
        for d, x in zip(docs, v):
            m.M[c, 96][d] = np.array([100, x, 0])
    out, ch = common.lodo(m, ["f:0", "f:1", "f:2"], 96, docs)
    assert ch == ["f:0", "f:0", "f:2"]
    assert list(out) == [10, 10, 50]


def test_metrics_definitions():
    lru, opt, comp, acc = np.array([100.0]), np.array([40.0]), np.array([20.0]), np.array([1000.0])
    r = common.metrics(np.array([70.0]), lru, opt, comp, acc)
    assert r["G"] == pytest.approx(0.5)
    assert r["repeat_drop"] == pytest.approx((80 - 50) / 80)
    assert r["miss_rate"] == pytest.approx(0.07)
    assert common.metrics(opt, lru, opt, comp, acc)["G"] == 1
    assert common.pct(-0.413) == "−41.3 %"


def test_vec_raises_on_missing_document():
    m = common.Misses()
    m.M["x:1", 96]["a"] = np.array([10, 1, 0])
    assert list(m.vec("x:1", 96, ["a"])) == [1.0]
    with pytest.raises(KeyError):
        m.vec("x:1", 96, ["a", "b"])
    with pytest.raises(KeyError):
        m.vec("y", 96, ["a"])


def test_write_csv_keeps_keys_missing_from_the_first_row(tmp_path):
    common.write_csv(tmp_path / "x.csv", [dict(a=1, v1=2.0), dict(a=2, v2=3.0)])
    rows = list(csv.DictReader(open(tmp_path / "x.csv")))
    assert list(rows[0]) == ["a", "v1", "v2"] and rows[1]["v2"] == "3"


@pytest.fixture(scope="module")
def recomputed():
    return dict((rel, (ok, n)) for rel, ok, n in tables.check_all())


@pytest.mark.parametrize("rel", ["heldout/final_tests.csv", "dev/main_table_B96.csv", "dev/main_table_B128.csv",
                                 "dev/lodo_choices_B96.csv", "dev/lodo_choices_B128.csv", "dev/ablation.csv"])
def test_committed_table_is_recomputed_byte_for_byte(recomputed, rel):
    ok, n = recomputed[rel]
    assert ok, f"{rel} differs from the recomputation"
    assert n > 10


def test_headline_numbers_from_the_frozen_heldout_table():
    """Spot-check of PAPER_CLAIMS C1.0 / C4.2 values read from the committed CSV (B96, score EMA)."""
    rows = list(csv.DictReader(open(tables.EVIDENCE / "heldout/final_tests.csv", newline="")))
    by = {(r["set"], r["B"], r["config"]): r for r in rows}
    g = {s: float(by[(s, "96", "ema")]["G"]) for s, *_ in tables.HELDOUT_SETS}
    assert round(g["Held-out v1 (0.6B, 21 docs; L4, 2026-11-23)"], 3) == 0.281
    assert round(g["Held-out 8B (21 docs)"], 3) == 0.272
    assert round(g["Held-out v3, 0.6B (21 docs, 2026-11-26)"], 3) == 0.281
    assert round(g["Held-out v3, 8B (21 docs, 2026-11-26)"], 3) == 0.277
    for s, *_ in tables.HELDOUT_SETS:
        assert by[(s, "96", "ema")]["docs_better"] == "21"

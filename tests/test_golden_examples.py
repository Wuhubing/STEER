"""The example slices in examples/ replay to examples/golden.json, and the hero layers match the committed kind=curve
rows in evidence/pool/ exactly (tolerance 0).

* every examples/*.npz has the sha256 recorded in examples/MANIFEST.json and examples/golden.json;
* hero3 (full length, 3 layers per model): every golden policy x budget replays to the same accesses, misses,
  compulsory misses, eviction-sequence sha256 and per-step miss sha256;
* hero3 vs evidence: every committed curve row of the hero layers (LRU, Belady, score EMA 0.3 / 0.5 / 0.7 x 11 budgets)
  equals the live replay;
* win128 (all layers, 128-step window, cold cache): uniform per-layer policies and the pool (LRU, Belady, z signal) at
  the frozen budgets equal golden; the frozen P4 (allrank) is golden-only and is checked against the committed rows of
  the whole document instead.
"""
import gzip
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
GOLD = json.loads((EXAMPLES / "golden.json").read_text())
MAN = json.loads((EXAMPLES / "MANIFEST.json").read_text())
MODELS = {"qwen3_06b": "pool/c4_dev_rows.csv.gz", "qwen3_8b": "pool/c4_8b_rows.csv.gz"}
CURVE = ("lru", "belady", "ema:0.3", "ema:0.5", "ema:0.7")


def _repro():
    spec = importlib.util.spec_from_file_location("reproduce", ROOT / "reproduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.GOLD = GOLD
    return mod


R = _repro()
_SLICES = {}


def slice_(model, kind):
    if (model, kind) not in _SLICES:
        _SLICES[model, kind] = R.load_slice(EXAMPLES / f"{model}_{kind}.npz")
    return _SLICES[model, kind]


def committed(model):
    rid = GOLD["models"][model]["rid"]
    out = {}
    with gzip.open(ROOT / "evidence" / MODELS[model], "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["doc"] == rid:
                out[r["kind"], r["config"], int(r["layer"]), int(r["B"])] = (
                    int(r["accesses"]), int(r["misses"]), int(r["compulsory"]))
    return out


def test_golden_is_git_sized_and_complete():
    assert (EXAMPLES / "golden.json").stat().st_size < 300_000
    assert GOLD["schema"] == "steer-examples-golden/1"
    assert GOLD["environment"]["numpy"] == "2.4.6"
    assert set(GOLD["source"]["sha256"]) >= {"kvpolicy.py", "kvpolicy_v2.py", "analysis_v3/c4_alloc.py"}
    for m, g in GOLD["models"].items():
        assert {"hero3", "win128_uniform", "win128_pool", "full_curves", "full_pool"} <= set(g)
        for L, pols in g["hero3"].items():
            for p, bs in pols.items():
                for B, r in bs.items():
                    assert {"misses", "repeat_misses", "evict_sha256", "step_miss_sha256"} <= set(r)
        for blk in ("win128_pool", "full_pool"):
            for p, bs in g[blk].items():
                for B, r in bs.items():
                    assert {"misses", "repeat_misses", "evict_sha256", "step_miss_sha256"} <= set(r)


@pytest.mark.parametrize("path", sorted(p for p in MAN["files"] if p.startswith("examples/")))
def test_example_sha256(path):
    data = (ROOT / path).read_bytes()
    h = hashlib.sha256(data).hexdigest()
    assert len(data) == MAN["files"][path]["bytes"]
    assert h == MAN["files"][path]["sha256"] == GOLD["files"][path]["sha256"]


@pytest.mark.parametrize("name", ["golden.json", "MANIFEST.json"])
def test_no_personal_path_or_host(name):
    import re
    raw = (EXAMPLES / name).read_bytes()
    assert not re.search(rb"/(?:data|home|Users)/[A-Za-z][\w.-]*", raw)
    assert b"wulab" not in raw and b"weibing" not in raw


def test_release_traces_not_in_examples():
    assert not list(EXAMPLES.glob("*_full_compact.npz"))
    assert sorted(p.name for p in EXAMPLES.glob("*.npz")) == [
        "qwen3_06b_hero3.npz", "qwen3_06b_win128.npz", "qwen3_8b_hero3.npz", "qwen3_8b_win128.npz"]


def _hero_cases():
    for m, g in GOLD["models"].items():
        for L in g["hero3"]:
            yield m, L


@pytest.mark.parametrize("model,L", list(_hero_cases()))
def test_hero3_replay_equals_golden_and_committed(model, L):
    ct, Rr, S = slice_(model, "hero3")
    layers = [int(x) for x in ct.layers]
    lid = int(L[1:])
    j = layers.index(lid)
    com = committed(model)
    n_committed = 0
    for pname, bs in GOLD["models"][model]["hero3"][L].items():
        for B, want in bs.items():
            got = R.replay_sim(Rr, S, j, ct.orig_ids(j), pname, int(B))
            for k in R.SIM_KEYS:
                assert got[k] == want[k], (model, L, pname, B, k)
            if pname in CURVE:
                assert com["curve", pname, lid, int(B)] == (got["accesses"], got["misses"], got["compulsory"])
                assert want["committed_curve_misses"] == got["misses"]
                n_committed += 1
    assert n_committed == len(CURVE) * 11      # every GRID budget of the committed curve set


@pytest.mark.parametrize("model", list(MODELS))
def test_win128_uniform_equals_golden(model):
    ct, Rr, S = slice_(model, "win128")
    g = GOLD["models"][model]
    L = Rr.shape[1]
    fz = GOLD["frozen"][model]
    for B in (96, 128):
        for pname in ("lru", "belady", f"ema:{fz[str(B)]['ema_alpha']}"):
            want = g["win128_uniform"][pname][str(B)]
            per = [R.replay_sim(Rr, S, j, ct.orig_ids(j), pname, B) for j in range(L)]
            assert [r["misses"] for r in per] == want["per_layer_misses"]
            assert [r["compulsory"] for r in per] == g["win128_uniform_layer_compulsory"]
            assert R.sha_str("\n".join(r["evict_sha256"] for r in per)) == want["evict_sha256_layers"]
            assert R.sha_str("\n".join(r["step_miss_sha256"] for r in per)) == want["step_miss_sha256_layers"]


@pytest.mark.parametrize("model", list(MODELS))
def test_win128_pool_equals_golden(model):
    ct, Rr, S = slice_(model, "win128")
    g = GOLD["models"][model]
    for B in (96, 128):
        beta = GOLD["frozen"][model][str(B)]["p4"]["beta"]
        for cfg, kind, kw in (("pool_lru", "lru", {}), ("pool_belady", "belady", {}),
                              (f"pool_ema:z:{beta}", "ema", dict(alpha=0.5, signal="z", beta=beta))):
            want = g["win128_pool"][cfg][str(B)]
            got = R.replay_pool(Rr, S, ct, B, kind, **kw)
            for k in R.POOL_KEYS:
                assert got[k] == want[k], (model, cfg, B, k)


@pytest.mark.parametrize("model", list(MODELS))
def test_whole_doc_golden_equals_committed_pool_rows(model):
    """golden full_pool (incl. the golden-only frozen P4 allrank rows) == committed kind=pool rows."""
    com = committed(model)
    n = 0
    for cfg, bs in GOLD["models"][model]["full_pool"].items():
        for B, r in bs.items():
            assert com["pool", cfg, -1, int(B)][1] == r["misses"] == r["committed_rows_misses"]
            n += 1
    assert n == 22

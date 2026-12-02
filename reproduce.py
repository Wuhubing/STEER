#!/usr/bin/env python3
"""One-command reproduction of the STEER evidence (CPU only, offline; stdlib + NumPy + steer).

    python reproduce.py                 # --quick (default): evidence hashes, live dev-slice replays, tables, KV-slot bytes
    python reproduce.py --tables        # evidence hashes + tables recomputed from the frozen miss logs + KV-slot bytes
    python reproduce.py --full          # --quick + whole-document replays of the two released compact dev traces
    python reproduce.py --json out.json # also write a structured record of the run (any mode)

Sections
  [0/3] Evidence integrity: every file in evidence/ against evidence/MANIFEST.json (sha256 of the stored file and of
        its content), plus the example slices in examples/ against examples/MANIFEST.json and examples/golden.json.
  [1/3] Live replay on real dev traces (examples/; two dev documents, never a held-out one). Hero layers: LRU,
        selected-only EMA, STEER score EMA (frozen alpha) and Belady at B=96 (and B=128), checked against
        examples/golden.json (misses, eviction-sequence sha256, per-step miss sha256) and against the committed
        kind=curve rows in evidence/pool/. 128-step window, all layers: uniform STEER vs live pool-z vs global Belady.
  [2/3] Tables recomputed from the frozen per-document x per-layer miss logs (no replay) and compared byte for byte
        with the committed CSVs: held-out tests, dev main table, ablation.
  [3/3] 8B KV-slot bytes (slot-equivalent conversion in replay, not device memory) and the frozen GPU verification
        records.

Exit code 0 only if every check passes; 1 if any check fails; 2 if --full was asked for but the release traces are
missing (nothing is downloaded).
"""
import argparse
import csv
import gzip
import hashlib
import heapq as _heapq
import io
import json
import platform
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import steer  # noqa: E402
import steer.pool as _pool_mod  # noqa: E402
from steer import load_compact, pool_run, simulate  # noqa: E402
from steer import tables as T  # noqa: E402

EVIDENCE = ROOT / "evidence"
EXAMPLES = ROOT / "examples"
GOLDEN = EXAMPLES / "golden.json"
RELEASE_URL = "https://github.com/Wuhubing/STEER/releases"

MODELS = {
    "qwen3_06b": dict(name="Qwen3-0.6B", rows="pool/c4_dev_rows.csv.gz"),
    "qwen3_8b": dict(name="Qwen3-8B", rows="pool/c4_8b_rows.csv.gz"),
}
CURVE_CONFIGS = ("lru", "belady", "ema:0.3", "ema:0.5", "ema:0.7")   # configs that have committed kind=curve rows

# Mandatory wording (scope labels); the website embeds these strings from the --json record.
LABEL_POOL_Z = "live pool-z (dev z-signal; frozen preregistered P4 uses allrank)"
LABEL_WINDOW = "128-step window, cold cache; single-doc dev slice — headline numbers below"
LABEL_BYTES = "slot-equivalent conversion in replay — not device memory"
LABEL_DEV = "dev documents only — not held-out"
FORBIDDEN_WORDS = ("faster", "speedup", "zero-cost", "first to quantify")


# ----------------------------------------------------------------------------------------------------- reporting

class Report:
    def __init__(self, quiet=False):
        self.checks, self.sections, self.quiet = [], {}, quiet
        self.lines = []

    def out(self, s=""):
        self.lines.append(s)
        if not self.quiet:
            print(s, flush=True)

    def check(self, section, cid, ok, label, expected=None, observed=None):
        self.checks.append(dict(section=section, id=cid, status="PASS" if ok else "FAIL", label=label,
                                expected=expected, observed=observed))
        return ok

    def n(self, section=None):
        cs = [c for c in self.checks if section is None or c["section"] == section]
        return sum(c["status"] == "PASS" for c in cs), len(cs)


def mark(ok):
    return "✓" if ok else "✗ FAIL"


def pct(x, nd=1, sign=True):
    return f"{x * 100:+.{nd}f}%" if sign else f"{x * 100:.{nd}f}%"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_str(s):
    return hashlib.sha256(s.encode()).hexdigest()


def sha_i32(xs):
    return hashlib.sha256(np.asarray(xs, dtype="<i4").tobytes()).hexdigest()


# ----------------------------------------------------------------------------------------------------- replays

def policy_spec(name):
    """golden.json policy name -> (steer policy, params). ema:a = STEER score EMA (z, every resident, every step)."""
    if name in ("lru", "belady"):
        return name, {}
    if name.startswith("ema_sel:"):
        return "ema", dict(alpha=float(name.split(":")[1]), signal="z", mode="selected")
    if name.startswith("ema:"):
        return "ema", dict(alpha=float(name.split(":")[1]), signal="z", mode="all")
    raise ValueError(name)


def replay_sim(R, S, j, to_orig, name, B):
    """Replay layer j of a compact slice with one per-layer policy; returns counts + eviction / per-step hashes
    (conventions in examples/golden.json)."""
    pol, kw = policy_spec(name)
    Rl = R[:, j]
    vic = {}

    def on_evict(t, victims, _p):
        vic[t] = list(victims)

    c = simulate(Rl, None if pol in ("lru", "belady") else S[:, j], B, pol, on_evict=on_evict, **kw)
    log = "\n".join(f"{t}:" + ",".join(str(x) for x in sorted(int(to_orig[v]) for v in vic[t])) for t in sorted(vic))
    rows = [{int(p) for p in r if p >= 0} for r in Rl]
    res, per = set(), []
    for t, sel in enumerate(rows):
        per.append(len(sel - res))
        res -= set(vic.get(t, ()))
        res |= sel
    assert sum(per) == c["misses"]
    return dict(accesses=c["accesses"], misses=c["misses"], compulsory=c["compulsory"],
                repeat_misses=c["misses"] - c["compulsory"], evict_sha256=sha_str(log), step_miss_sha256=sha_i32(per))


class _VictimLog:
    """Stand-in for the ``heapq`` module inside steer.pool: identical nsmallest, records each victim list."""

    def __init__(self):
        self.log = []

    def nsmallest(self, n, it, key=None):
        v = _heapq.nsmallest(n, it, key=key)
        self.log.append(v)
        return v


@contextmanager
def _record_pool_victims():
    shim = _VictimLog()
    _pool_mod.heapq = shim
    try:
        yield shim
    finally:
        _pool_mod.heapq = _heapq


def replay_pool(R, S, ct, B, kind, **kw):
    """steer.pool_run on all layers of a compact slice with L*B slots; returns counts, per-layer misses and the
    eviction / per-step hashes (victims reconstructed in pool_run's own (step, layer) order)."""
    Tn, L, _ = R.shape
    with _record_pool_victims() as shim:
        miss, acc = pool_run(R, S, B * L, kind, **kw)
    layers = [int(x) for x in ct.layers]
    orig = [ct.orig_ids(l) for l in range(L)]
    rows = [[tuple(int(p) for p in R[t, l] if p >= 0) for l in range(L)] for t in range(Tn)]
    res, it, per_step, per_layer, lines, seen = set(), iter(shim.log), [0] * Tn, [0] * L, [], set()
    for t in range(Tn):
        for l in range(L):
            sel = {(l, p) for p in rows[t][l]}
            ms = sel - res
            n = len(res) + len(ms) - B * L
            if n > 0:
                v = next(it)
                assert len(v) == n
                res -= set(v)
                lines.append(f"{t}.{l}:" + ";".join(f"{layers[a]}/{b}" for a, b in
                                                     sorted((q[0], int(orig[q[0]][q[1]])) for q in v)))
            res |= sel
            seen |= sel
            per_step[t] += len(ms)
            per_layer[l] += len(ms)
    assert next(it, None) is None and sum(per_step) == miss
    return dict(accesses=acc, misses=miss, compulsory=len(seen), repeat_misses=miss - len(seen),
                evict_sha256=sha_str("\n".join(lines)), step_miss_sha256=sha_i32(per_step), per_layer_misses=per_layer)


def same(got, want, keys):
    return all(got.get(k) == want.get(k) for k in keys if k in want)


SIM_KEYS = ("accesses", "misses", "compulsory", "repeat_misses", "evict_sha256", "step_miss_sha256")
POOL_KEYS = SIM_KEYS + ("per_layer_misses",)


def committed_rows(model):
    """{(kind, config, layer, B): (accesses, misses, compulsory)} for this model's dev document from evidence/pool."""
    rid = GOLD["models"][model]["rid"]
    out = {}
    with gzip.open(EVIDENCE / MODELS[model]["rows"], "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["doc"] == rid and r["kind"] in ("curve", "pool"):
                out[r["kind"], r["config"], int(r["layer"]), int(r["B"])] = (int(r["accesses"]), int(r["misses"]),
                                                                            int(r["compulsory"]))
    return out


def load_slice(path):
    ct = load_compact(path)
    R, S, _ = ct.dense(np.float32)
    return ct, R, S


# ----------------------------------------------------------------------------------------------------- [0/3]

def section_evidence(rep):
    sec = "evidence"
    t0 = time.time()
    man = json.loads((EVIDENCE / "MANIFEST.json").read_text())
    entries = man["files"]
    bad = []
    for e in entries:
        stored = (EVIDENCE / e["path"]).read_bytes()
        raw = gzip.decompress(stored) if e["stored_as"].startswith("gzip(") else stored
        ok = (hashlib.sha256(stored).hexdigest() == e["stored_sha256"] and len(stored) == e["stored_bytes"]
              and hashlib.sha256(raw).hexdigest() == e["sha256"] and len(raw) == e["bytes"])
        if not ok:
            bad.append(e["path"])
    on_disk = {p.relative_to(EVIDENCE).as_posix() for p in EVIDENCE.rglob("*") if p.is_file()}
    unlisted = sorted(on_disk - {"MANIFEST.json", "PROVENANCE.md"} - {e["path"] for e in entries})
    n_ok = len(entries) - len(bad)
    rep.check(sec, "evidence_sha256", not bad, "evidence/ files match evidence/MANIFEST.json (stored + content sha256)",
              expected=len(entries), observed=n_ok)
    rep.check(sec, "evidence_no_unlisted", not unlisted, "no unlisted file in evidence/", expected=[], observed=unlisted)

    exman = json.loads((EXAMPLES / "MANIFEST.json").read_text())
    ex_bad, ex_n = [], 0
    for p, f in exman["files"].items():
        if not p.startswith("examples/"):
            continue
        ex_n += 1
        fp = ROOT / p
        ok = fp.is_file() and fp.stat().st_size == f["bytes"] and sha256_file(fp) == f["sha256"] \
            and GOLD["files"][p]["sha256"] == f["sha256"]
        if not ok:
            ex_bad.append(p)
    rep.check(sec, "examples_sha256", not ex_bad, "examples/*.npz match examples/MANIFEST.json and golden.json",
              expected=ex_n, observed=ex_n - len(ex_bad))
    dt = time.time() - t0
    ok_all = not bad and not unlisted and not ex_bad
    rep.out(f"[0/3] Evidence integrity ........ {n_ok}/{len(entries)} evidence files sha256 OK · "
            f"{ex_n - len(ex_bad)}/{ex_n} example slices OK   {'PASS' if ok_all else 'FAIL'}  ({dt:.1f} s)")
    if bad or unlisted or ex_bad:
        rep.out(f"      mismatched: {bad + ex_bad}  unlisted: {unlisted}")
    rep.sections["evidence"] = dict(files=len(entries), files_ok=n_ok, unlisted=unlisted, example_slices=ex_n,
                                    example_slices_ok=ex_n - len(ex_bad), seconds=round(dt, 3),
                                    origin_commit=man.get("origin_commit"))


# ----------------------------------------------------------------------------------------------------- [1/3]

def hero_block(rep, model, budgets=(96, 128)):
    sec = "replay"
    g = GOLD["models"][model]
    fz = GOLD["frozen"][model]
    name = MODELS[model]["name"]
    ct, R, S = load_slice(EXAMPLES / f"{model}_hero3.npz")
    layers = [int(x) for x in ct.layers]
    committed = committed_rows(model)
    sel_name = next(p for p in g["hero3"][f"L{layers[0]}"] if p.startswith("ema_sel:"))
    rows_out = []
    rep.out(f"      {name} dev doc {g['rid'].split('/')[-1][:8]} · hero layers {{{', '.join(map(str, layers))}}} · "
            f"full {R.shape[0]} steps · B={budgets[0]}" + (f" (+ B={', '.join(map(str, budgets[1:]))} checked)"
                                                          if len(budgets) > 1 else ""))
    rep.out(f"        {'layer':<5} {'policy':<30} {'misses':>7} {'repeat':>7}  {'repeat-miss vs LRU':>18}  "
            f"{'golden':<7} committed-curve")
    n_ok = n_all = 0
    for B in budgets:
        a = fz[str(B)]["ema_alpha"]
        pols = [("LRU", "lru"), (f"Selected-only EMA (α {sel_name.split(':')[1]})", sel_name),
                (f"STEER score EMA (frozen α {a})", f"ema:{a}"), ("Bélády (offline optimum)", "belady")]
        for j, lid in enumerate(layers):
            lru_rep = None
            for label, pname in pols:
                want = g["hero3"][f"L{lid}"][pname][str(B)]
                got = replay_sim(R, S, j, ct.orig_ids(j), pname, B)
                gok = same(got, want, SIM_KEYS)
                key = ("curve", pname, lid, B)
                if pname in CURVE_CONFIGS and key in committed:
                    cacc, cmiss, ccomp = committed[key]
                    cok = (cacc, cmiss, ccomp) == (got["accesses"], got["misses"], got["compulsory"])
                    cstr = f"{mark(cok)} (evidence/{MODELS[model]['rows']})"
                    rep.check(sec, f"{model}_hero_L{lid}_{pname}_B{B}_committed", cok,
                              f"{name} L{lid} {pname} B{B} == committed curve row", expected=cmiss,
                              observed=got["misses"])
                else:
                    cok, cstr = None, "n/a (not in the committed curve grid)"
                rep.check(sec, f"{model}_hero_L{lid}_{pname}_B{B}_golden", gok,
                          f"{name} L{lid} {pname} B{B} == golden (misses + eviction / per-step sha256)",
                          expected=want["misses"], observed=got["misses"])
                n_all += 1
                n_ok += gok and cok is not False
                if pname == "lru":
                    lru_rep = got["repeat_misses"]
                red = None if pname == "lru" else (lru_rep - got["repeat_misses"]) / lru_rep
                rows_out.append(dict(model=name, layer=lid, B=B, policy=label, config=pname, misses=got["misses"],
                                     repeat_misses=got["repeat_misses"], compulsory=got["compulsory"],
                                     repeat_miss_reduction_vs_lru=red, golden=gok, committed_curve=cok))
                if B == budgets[0]:
                    rep.out(f"        L{lid:<4} {label:<30} {got['misses']:>7} {got['repeat_misses']:>7}  "
                            f"{'—' if red is None else pct(red):>18}  {mark(gok):<7} {cstr}")
    if len(budgets) > 1:
        rep.out(f"        B={', '.join(map(str, budgets[1:]))}: same 4 policies × {len(layers)} layers "
                f"replayed and checked")
    rep.out(f"        → {n_ok}/{n_all} replays == golden (and committed curve rows where they exist)")
    return rows_out


def window_block(rep, model, B=96):
    sec = "replay"
    g = GOLD["models"][model]
    fz = GOLD["frozen"][model][str(B)]
    name = MODELS[model]["name"]
    ct, R, S = load_slice(EXAMPLES / f"{model}_win128.npz")
    L = R.shape[1]
    a, beta = fz["ema_alpha"], fz["p4"]["beta"]
    w = g["window"]
    rep.out(f"      {name} all {L} layers × 128-step window (decode steps {w['t0']}–{w['t1']}) · equal total slots "
            f"{L}×{B} = {L * B}")
    rep.out(f"      {LABEL_WINDOW}")
    rep.out(f"        {'config':<70} {'misses':>7} {'repeat':>7}  {'repeat-miss vs uniform LRU':>26}  golden")
    out = []

    def uniform(pname):
        per = [replay_sim(R, S, j, ct.orig_ids(j), pname, B) for j in range(L)]
        return dict(misses=sum(r["misses"] for r in per), compulsory=sum(r["compulsory"] for r in per),
                    repeat_misses=sum(r["repeat_misses"] for r in per),
                    per_layer_misses=[r["misses"] for r in per],
                    evict_sha256_layers=sha_str("\n".join(r["evict_sha256"] for r in per)),
                    step_miss_sha256_layers=sha_str("\n".join(r["step_miss_sha256"] for r in per)))

    items = [
        ("Uniform LRU (reference)", "uniform", "lru", lambda: uniform("lru")),
        (f"Uniform STEER (score EMA, frozen α {a})", "uniform", f"ema:{a}", lambda: uniform(f"ema:{a}")),
        (f"{LABEL_POOL_Z}, β {beta}", "pool", f"pool_ema:z:{beta}",
         lambda: replay_pool(R, S, ct, B, "ema", alpha=0.5, signal="z", beta=beta)),
        ("Global Bélády (pool, offline optimum)", "pool", "pool_belady", lambda: replay_pool(R, S, ct, B, "belady")),
    ]
    lru_rep = None
    for label, kind, cfg, fn in items:
        got = fn()
        if kind == "uniform":
            want = g["win128_uniform"][cfg][str(B)]
            ok = same(got, want, ("misses", "compulsory", "repeat_misses", "per_layer_misses", "evict_sha256_layers",
                                  "step_miss_sha256_layers"))
        else:
            want = g["win128_pool"][cfg][str(B)]
            ok = same(got, want, POOL_KEYS)
        rep.check(sec, f"{model}_win128_{cfg}_B{B}_golden", ok, f"{name} win128 {cfg} B{B} == golden",
                  expected=want["misses"], observed=got["misses"])
        if cfg == "lru":
            lru_rep = got["repeat_misses"]
        red = None if cfg == "lru" else (lru_rep - got["repeat_misses"]) / lru_rep
        out.append(dict(model=name, B=B, config=cfg, label=label, kind=kind, misses=got["misses"],
                        repeat_misses=got["repeat_misses"], repeat_miss_reduction_vs_uniform_lru=red, golden=ok))
        rep.out(f"        {label:<70} {got['misses']:>7} {got['repeat_misses']:>7}  "
                f"{'—' if red is None else pct(red):>26}  {mark(ok)}")
    p4 = fz["p4"]["config"]
    gp4 = g["win128_pool"].get(p4, {}).get(str(B))
    if gp4:
        red = (lru_rep - gp4["repeat_misses"]) / lru_rep
        rep.out(f"        {'frozen P4 ' + p4 + ' (golden only: original trace, not replayed)':<70} "
                f"{gp4['misses']:>7} {gp4['repeat_misses']:>7}  {pct(red):>26}  (golden only)")
        out.append(dict(model=name, B=B, config=p4, label="frozen P4 (allrank), golden only, not replayed",
                        kind="golden_only", misses=gp4["misses"], repeat_misses=gp4["repeat_misses"],
                        repeat_miss_reduction_vs_uniform_lru=red, golden=None))
    return out


def section_replay(rep):
    t0 = time.time()
    rep.out(f"[1/3] Live replay on real dev traces (examples/, {LABEL_DEV})")
    hero, win = [], []
    for model in MODELS:
        hero += hero_block(rep, model)
        win += window_block(rep, model)
    rep.out("      Note: single-document dev slices for a live sanity check; headline numbers below.")
    dt = time.time() - t0
    p, n = rep.n("replay")
    rep.out(f"      → {p}/{n} replay checks pass   {'PASS' if p == n else 'FAIL'}  ({dt:.1f} s)")
    rep.sections["replay"] = dict(hero=hero, window=win, labels=dict(pool_z=LABEL_POOL_Z, window=LABEL_WINDOW,
                                                                     scope=LABEL_DEV), seconds=round(dt, 3))


# ----------------------------------------------------------------------------------------------------- [2/3]

def section_tables(rep):
    sec = "tables"
    t0 = time.time()
    rep.out("[2/3] Tables recomputed from frozen per-doc × layer miss logs (no replay)")
    held = T.heldout_rows(EVIDENCE)
    models = T.load_models(EVIDENCE)
    recomputed = {"heldout/final_tests.csv": T._csv_bytes(held, T.HELDOUT_HEADER)}
    main = {}
    for B in (96, 128):
        rows, choices = T.main_rows(models, B)
        main[B] = rows
        recomputed[f"dev/main_table_B{B}.csv"] = T._csv_bytes(rows, T.MAIN_HEADER)
        recomputed[f"dev/lodo_choices_B{B}.csv"] = T._csv_bytes(choices)
    abl = T.ablation_rows(models)
    recomputed["dev/ablation.csv"] = T._csv_bytes(abl)
    files = []
    for rel, got in recomputed.items():
        want = (EVIDENCE / rel).read_bytes()
        ok = got == want
        rep.check(sec, f"table_{rel}", ok, f"recomputed {rel} == committed (byte for byte)",
                  expected=hashlib.sha256(want).hexdigest(), observed=hashlib.sha256(got).hexdigest())
        files.append(dict(path=f"evidence/{rel}", identical=ok, lines=got.count(b"\n")))

    # headline values, read from the recomputed rows (identical to the committed CSVs when the checks pass)
    sets = [s[0] for s in T.HELDOUT_SETS if "re-collected" not in s[0]]
    hb = [r for r in held if r["B"] == 96 and r["set"] in sets]

    def vals(cfg):
        return [r for r in hb if r["config"] == cfg]

    def rng(cfg, key="repeat_drop"):
        v = [r[key] for r in vals(cfg)]
        return min(v), max(v)

    ema_lo, ema_hi = rng("ema")
    al_lo, al_hi = rng("alloc_ema")
    be_lo, be_hi = rng("belady")
    g_lo, g_hi = rng("ema", "G")
    all_better = all(r["docs_better"] == r["docs"] for r in vals("ema"))
    docs = sorted({(r["docs"]) for r in vals("ema")})
    p4 = {r["set"]: r for r in vals("p4")}
    ema_by_set = {r["set"]: r for r in vals("ema")}
    p4_rd = [p4[s]["repeat_drop"] for s in sets if s in p4]
    p4_dg = [p4[s]["G"] - ema_by_set[s]["G"] for s in sets if s in p4]
    rep.out("      Held-out: 3 preregistered tests, 63 unseen documents (B96, 2000-resample document bootstrap 95% CI):")
    rep.out(f"        STEER score EMA repeat-miss reduction {pct(ema_lo, sign=False)}–{pct(ema_hi, sign=False)} "
            f"({'every document better than LRU' if all_better else 'NOT every document better'}; "
            f"{'/'.join(map(str, docs))} docs per set) · closes {pct(g_lo, sign=False)}–{pct(g_hi, sign=False)} "
            f"of the LRU→Bélády gap")
    rep.out(f"        Alloc+STEER {pct(al_lo, sign=False)}–{pct(al_hi, sign=False)} · STEER-Pool (frozen P4, v3) "
            f"{' / '.join(pct(x, sign=False) for x in p4_rd)} · ΔG vs uniform EMA "
            f"{' / '.join(f'{x:+.3f}' for x in p4_dg)} · Bélády {pct(be_lo, sign=False)}–{pct(be_hi, sign=False)}")

    def main_val(model, method, B=96):
        return next(r for r in main[B] if r["model"] == model and r["method"] == method)

    def abl_val(model, method, B=96):
        return next(r for r in abl if r["model"] == model and r["B"] == B and r["method"] == method)

    mnames = list(models)
    ndocs = [len(models[m].docs(96)) for m in mnames]
    steer_dev = [main_val(m, "Score EMA (ours)")["repeat_drop"] for m in mnames]
    sel_dev = [abl_val(m, "EMA updated on selected pages only (z)")["repeat_drop"] for m in mnames]
    rep.out(f"      Dev main table / ablation ({'/'.join(map(str, ndocs))} docs, tuning stage, B96, "
            f"{' / '.join(mnames)}): STEER score EMA {' / '.join(pct(x) for x in steer_dev)} · "
            f"selected-only EMA {' / '.join(pct(x) for x in sel_dev)}")
    n_ok = sum(f["identical"] for f in files)
    for f in files:
        rep.out(f"        {mark(f['identical'])} {f['path']} ({f['lines']} lines)")
    dt = time.time() - t0
    rep.out(f"      → {n_ok}/{len(files)} tables: every value == evidence/*.csv (tolerance 0; recomputed vs committed)"
            f"   {'PASS' if n_ok == len(files) else 'FAIL'}  ({dt:.1f} s)")
    rep.sections["tables"] = dict(
        files=files, seconds=round(dt, 3),
        heldout_B96=dict(sets=sets, steer_repeat_drop=[ema_lo, ema_hi], steer_G=[g_lo, g_hi],
                         steer_every_doc_better=all_better, alloc_steer_repeat_drop=[al_lo, al_hi],
                         pool_p4_v3_repeat_drop=p4_rd, pool_p4_v3_delta_G_vs_ema=p4_dg,
                         belady_repeat_drop=[be_lo, be_hi]),
        dev_B96=dict(models=mnames, docs=ndocs, steer_repeat_drop=steer_dev, selected_only_repeat_drop=sel_dev))


# ----------------------------------------------------------------------------------------------------- [3/3]

def section_systems(rep):
    sec = "systems"
    t0 = time.time()
    rep.out(f"[3/3] KV-slot bytes (8B, {LABEL_BYTES})")
    budget = list(csv.DictReader(open(EVIDENCE / "systems/d2/budget.csv", newline="")))
    out = {}
    for B, fn in ((96, "slots.json"), (128, "slots_B128.json")):
        d = json.loads((EVIDENCE / "systems/d2_slots" / fn).read_text())
        lru_slots = d["lru_slots_per_seq"]
        assert d["target_lru_B"] == B and lru_slots == d["layers"] * B
        brow = {r["policy"]: int(r["kv_slot_bytes_per_seq"]) for r in budget if r["B"] == f"b{B}"}
        bps = brow["lru"] // lru_slots
        consistent = brow["lru"] == bps * lru_slots
        pols = []
        for key, label, bkey in (("ema", "STEER", "ema"), ("alloc+ema", "Alloc+STEER", "alloc_ema")):
            e = d["B_pi"][key]
            meets = e["misses"] <= d["lru_misses"]
            consistent &= brow.get(bkey) == e["slots_per_seq"] * bps
            dslots = e["slots_per_seq"] - lru_slots
            pols.append(dict(policy=label, slots_per_seq=e["slots_per_seq"], misses=e["misses"], meets=meets,
                             delta_mib=dslots * bps / 2 ** 20, delta_frac=dslots / lru_slots))
        ok = consistent and all(p["meets"] for p in pols)
        rep.check(sec, f"kv_slot_bytes_B{B}", ok,
                  f"8B B{B} slot counts: misses <= LRU and bytes/seq consistent with evidence/systems/d2/budget.csv",
                  expected=True, observed=ok)
        lru_mib = lru_slots * bps / 2 ** 20
        rep.out(f"      B{B}: LRU {lru_slots} slots × {bps // 1024} KiB = {lru_mib:g} MiB/seq → " +
                ", ".join(f"{p['policy']} {p['delta_mib']:+.2f} MiB ({pct(p['delta_frac'], 2)})" for p in pols) +
                f"   {mark(ok)}")
        out[f"B{B}"] = dict(lru_slots_per_seq=lru_slots, bytes_per_slot=bps, lru_mib_per_seq=lru_mib, policies=pols,
                            ok=ok)

    b1 = list(csv.DictReader(open(EVIDENCE / "systems/b_systems/b1_correctness.csv", newline="")))
    runs = sum(int(r["runs"]) for r in b1)
    tok_eq = sum(int(r["tokens_equal"]) for r in b1)
    rank_eq = sum(int(r["ranks_equal"]) for r in b1)
    uneq = sum(int(r["tokens_unequal"]) + int(r["ranks_unequal"]) + int(r["tokens_unchecked"]) +
               int(r["ranks_unchecked"]) for r in b1)
    ok1 = runs == tok_eq == rank_eq and uneq == 0
    rep.check(sec, "gpu_token_identity", ok1, "GPU runs token- and selection-identical to the LRU reference",
              expected=runs, observed=tok_eq)
    d2 = list(csv.DictReader(open(EVIDENCE / "systems/d2/checks.csv", newline="")))
    eq = sum(r["gpu_equals_simulator"] == "True" for r in d2)
    ok2 = eq == len(d2) and len(d2) > 0
    rep.check(sec, "gpu_equals_simulator", ok2, "GPU miss counts == CPU simulator (fixed KV-slot budget runs)",
              expected=len(d2), observed=eq)
    rep.out(f"      GPU verification (frozen records): {tok_eq}/{runs} token-identical {mark(ok1)} · "
            f"{eq}/{len(d2)} GPU = simulator {mark(ok2)}")
    dt = time.time() - t0
    p, n = rep.n(sec)
    rep.out(f"      → {p}/{n} checks   {'PASS' if p == n else 'FAIL'}  ({dt:.1f} s)")
    rep.sections["systems"] = dict(kv_slot_bytes=out, label=LABEL_BYTES, gpu_token_identical=[tok_eq, runs],
                                   gpu_equals_simulator=[eq, len(d2)], seconds=round(dt, 3))


# ----------------------------------------------------------------------------------------------------- --full

def section_full(rep, release_dir, budgets=(96, 128)):
    sec = "full"
    t0 = time.time()
    rep.out(f"[full] Whole-document replay of the released compact dev traces ({LABEL_DEV})")
    files = {m: Path(release_dir) / f"{m}_full_compact.npz" for m in MODELS}
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        rep.out(f"      NOT RUN: missing {', '.join(missing)}")
        rep.out(f"      Download qwen3_06b_full_compact.npz and qwen3_8b_full_compact.npz (sha256 in examples/golden.json"
                f" → files) from {RELEASE_URL} into {release_dir}, or pass --release-dir DIR.")
        rep.out("      reproduce.py never downloads anything itself.")
        rep.sections["full"] = dict(status="not_run", missing=missing, release_url=RELEASE_URL)
        return False
    summary = []
    for model, fp in files.items():
        g = GOLD["models"][model]
        name = MODELS[model]["name"]
        want_sha = GOLD["files"][f"release/{fp.name}"]["sha256"]
        ok = sha256_file(fp) == want_sha
        rep.check(sec, f"{model}_release_sha256", ok, f"{fp.name} sha256 == golden.json files", expected=want_sha)
        if not ok:
            rep.out(f"      {name}: {fp.name} sha256 mismatch ✗ FAIL")
            continue
        ct, R, S = load_slice(fp)
        L = R.shape[1]
        layers = [int(x) for x in ct.layers]
        committed = committed_rows(model)
        rep.out(f"      {name} dev doc {g['rid'].split('/')[-1][:8]} · all {L} layers · {R.shape[0]} steps")
        for B in budgets:
            for pname, want in sorted((p, bs[str(B)]) for p, bs in g["full_curves"].items() if str(B) in bs):
                per = [replay_sim(R, S, j, ct.orig_ids(j), pname, B) for j in range(L)]
                got = dict(misses=sum(r["misses"] for r in per), compulsory=sum(r["compulsory"] for r in per),
                           per_layer_misses=[r["misses"] for r in per],
                           evict_sha256_layers=sha_str("\n".join(r["evict_sha256"] for r in per)))
                gok = same(got, want, ("misses", "compulsory", "per_layer_misses", "evict_sha256_layers"))
                if pname in CURVE_CONFIGS:
                    cok = all(committed.get(("curve", pname, lid, B)) == (r["accesses"], r["misses"], r["compulsory"])
                              for lid, r in zip(layers, per))
                    rep.check(sec, f"{model}_full_{pname}_B{B}_committed", cok,
                              f"{name} {pname} B{B}: all {L} layers == committed curve rows")
                else:
                    cok = None
                rep.check(sec, f"{model}_full_{pname}_B{B}_golden", gok, f"{name} {pname} B{B} == golden",
                          expected=want["misses"], observed=got["misses"])
                summary.append(dict(model=name, B=B, config=pname, misses=got["misses"], golden=gok, committed=cok))
                rep.out(f"        B{B} {pname:<22} {got['misses']:>8} misses (sum of {L} layers)  golden {mark(gok)}"
                        + ("" if cok is None else f"  committed {mark(cok)}"))
            beta = GOLD["frozen"][model][str(B)]["p4"]["beta"]
            for cfg, kind, kw, label in (
                    ("pool_lru", "lru", {}, "global LRU pool"),
                    (f"pool_ema:z:{beta}", "ema", dict(alpha=0.5, signal="z", beta=beta), LABEL_POOL_Z),
                    ("pool_belady", "belady", {}, "global Bélády pool")):
                want = g["full_pool"][cfg][str(B)]
                got = replay_pool(R, S, ct, B, kind, **kw)
                gok = same(got, want, POOL_KEYS)
                c = committed.get(("pool", cfg, -1, B))
                cok = c is not None and c[:2] == (got["accesses"], got["misses"])
                rep.check(sec, f"{model}_full_{cfg}_B{B}_golden", gok, f"{name} {cfg} B{B} == golden",
                          expected=want["misses"], observed=got["misses"])
                rep.check(sec, f"{model}_full_{cfg}_B{B}_committed", cok,
                          f"{name} {cfg} B{B} == committed kind=pool row", expected=None if c is None else c[1],
                          observed=got["misses"])
                summary.append(dict(model=name, B=B, config=cfg, label=label, misses=got["misses"], golden=gok,
                                    committed=cok))
                rep.out(f"        B{B} {cfg:<22} {got['misses']:>8} misses  ({label})  golden {mark(gok)}  "
                        f"committed {mark(cok)}")
            p4 = GOLD["frozen"][model][str(B)]["p4"]["config"]
            gp4 = g["full_pool"].get(p4, {}).get(str(B))
            c = committed.get(("pool", p4, -1, B))
            if gp4:
                okp4 = c is not None and c[1] == gp4["misses"]
                rep.check(sec, f"{model}_full_{p4}_B{B}_golden_vs_committed", okp4,
                          f"{name} frozen P4 {p4} B{B}: golden == committed (golden only, not replayed)",
                          expected=None if c is None else c[1], observed=gp4["misses"])
                rep.out(f"        B{B} {p4:<22} {gp4['misses']:>8} misses  (frozen P4, golden only — allrank needs "
                        f"every page's score; not replayable from the compact trace)  committed {mark(okp4)}")
    dt = time.time() - t0
    p, n = rep.n(sec)
    rep.out(f"      → {p}/{n} whole-document checks   {'PASS' if p == n else 'FAIL'}  ({dt:.1f} s)")
    rep.sections["full"] = dict(status="run", rows=summary, seconds=round(dt, 3))
    return True


# ----------------------------------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_const", dest="mode", const="quick", help="default")
    mode.add_argument("--tables", action="store_const", dest="mode", const="tables")
    mode.add_argument("--full", action="store_const", dest="mode", const="full")
    ap.add_argument("--release-dir", type=Path, default=ROOT / "release",
                    help="directory holding the two *_full_compact.npz release traces (--full; default ./release)")
    ap.add_argument("--json", type=Path, default=None, help="write a structured record of this run")
    ap.add_argument("--quiet", action="store_true", help="print only the final verdict")
    a = ap.parse_args(argv)
    a.mode = a.mode or "quick"

    global GOLD
    GOLD = json.loads(GOLDEN.read_text())
    rep = Report(quiet=a.quiet)
    t0 = time.time()
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    n_sec = 3
    rep.out(f"STEER reproduce · evidence {steer.EVIDENCE_COMMIT[:7]} · numpy {np.__version__} · "
            f"python {platform.python_version()} · mode {a.mode} (CPU, offline)")
    section_evidence(rep)
    if a.mode in ("quick", "full"):
        section_replay(rep)
    else:
        rep.out("[1/3] Live replay ........ skipped (--tables)")
    section_tables(rep)
    section_systems(rep)
    full_ran = True
    if a.mode == "full":
        full_ran = section_full(rep, a.release_dir)
    secs = time.time() - t0
    p, n = rep.n()
    all_pass = p == n and full_ran
    verdict = "ALL PASS" if all_pass else ("NOT COMPLETE (release traces missing)" if p == n else "FAIL")
    rep.out(f"{verdict} ({p}/{n} checks) in {secs:.1f} s")
    text = "\n".join(rep.lines).lower()
    assert not any(w in text for w in FORBIDDEN_WORDS), "forbidden wording in output"
    if a.quiet:
        print(f"{verdict} ({p}/{n} checks) in {secs:.1f} s")
    if a.json:
        rec = dict(schema="steer-reproduce/1", mode=a.mode, started_utc=started, seconds=round(secs, 3),
                   all_pass=all_pass, verdict=verdict, passed=p, total=n,
                   environment=dict(python=platform.python_version(), numpy=np.__version__,
                                    platform=platform.platform(terse=True), machine=platform.machine(),
                                    steer=steer.__version__),
                   evidence_commit=steer.EVIDENCE_COMMIT, golden_sha256=sha256_file(GOLDEN),
                   labels=dict(pool_z=LABEL_POOL_Z, window=LABEL_WINDOW, bytes=LABEL_BYTES, scope=LABEL_DEV),
                   sections=rep.sections, checks=rep.checks, transcript=rep.lines)
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=float) + "\n")
    if not all_pass and p == n:
        return 2
    return 0 if all_pass else 1


GOLD = None

if __name__ == "__main__":
    sys.exit(main())

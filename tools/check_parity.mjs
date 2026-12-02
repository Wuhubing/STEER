#!/usr/bin/env node
// Zero-diff parity check of the browser simulator (site/sim.mjs) against the Python reference.
//
//   node tools/check_parity.mjs [--golden-dir DIR] [--full] [--fuzz N] [--no-fuzz] [--python PATH] [--quiet]
//
// 1. Golden: replays every slice in DIR/examples (and DIR/release with --full) and compares with DIR/golden.json:
//    accesses, misses, compulsory, repeat misses, the eviction log sha256 (victims mapped back to original ids),
//    the per-step miss sha256, cumulative misses every 64 steps and per-layer pool misses.
//    allrank pool rows (frozen P4) need every page's score; they are golden-only and reported as skipped.
// 2. Fuzz: random traces with exact score ties and -0.0 (float16), replayed by the Python package steer
//    (simulate + pool_run) and by sim.mjs, both from dense arrays and from a compact .npz written by
//    steer.trace.save_compact. Victims are compared step by step.
// 3. Timing: single layer full length (950 / 1023 steps) and 128-step pool replays in Node.
// Exit code 0 iff every comparison has 0 diffs.
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as sim from "../site/sim.mjs";

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const flag = (k) => args.includes(k);
const QUIET = flag("--quiet");

function pickGoldenDir() {
  const cands = [opt("--golden-dir"), process.env.STEER_GOLDEN_DIR,
    path.resolve(REPO, "../STEER_staging/w1_export"), path.join(REPO, "examples")].filter(Boolean);
  for (const d of cands) {
    if (fs.existsSync(path.join(d, "golden.json"))) return d;
  }
  throw new Error("golden.json not found; pass --golden-dir");
}
const GDIR = pickGoldenDir();
const npzPath = (rel) => {
  for (const base of [GDIR, path.dirname(GDIR) === GDIR ? GDIR : null, REPO].filter(Boolean)) {
    for (const p of [path.join(base, rel), path.join(base, path.basename(rel))]) if (fs.existsSync(p)) return p;
  }
  return null;
};

const sha = (s) => createHash("sha256").update(s).digest("hex");
const shaI32 = (a) => createHash("sha256").update(Buffer.from(Int32Array.from(a).buffer)).digest("hex");
function checkpoints(per) {
  const out = [];
  let c = 0;
  for (let i = 0; i < per.length; i++) {
    c += per[i];
    if ((i + 1) % 64 === 0 || i === per.length - 1) out.push([i + 1, c]);
  }
  return out;
}

let nCompared = 0, nDiff = 0, nFields = 0, nSkipped = 0;
const diffs = [];
function cmp(label, got, want) {
  nCompared++;
  for (const k of Object.keys(want)) {
    if (["orig_equals_compact", "committed_curve", "committed", "committed_value", "seconds"].includes(k)) continue;
    if (!(k in got)) continue;
    nFields++;
    if (JSON.stringify(got[k]) !== JSON.stringify(want[k])) {
      nDiff++;
      if (diffs.length < 40) diffs.push(`${label} ${k}: js=${JSON.stringify(got[k]).slice(0, 80)} py=${JSON.stringify(want[k]).slice(0, 80)}`);
    }
  }
}

function simRecord(tr, j, policy, B) {
  const r = sim.simulateLayer(tr, j, B, policy);
  const lines = [];
  for (let t = 0; t < r.T; t++) {
    const v = r.victims[t];
    if (!v.length) continue;
    lines.push(`${t}:` + Array.from(v, (c) => sim.origId(tr, j, c)).sort((a, b) => a - b).join(","));
  }
  return {
    accesses: r.accesses, misses: r.misses, compulsory: r.compulsory, repeat_misses: r.repeatMisses,
    evict_sha256: sha(lines.join("\n")), step_miss_sha256: shaI32(r.stepMisses),
    cum_misses_every64: checkpoints(r.stepMisses),
  };
}

function poolRecord(tr, B, config) {
  const parts = config.split(":");
  const kind = parts[0].replace("pool_", "");
  const o = kind === "ema" ? { signal: parts[1], beta: Number(parts[2]), alpha: 0.5 } : {};
  const r = sim.simulatePool(tr, B, kind, o);
  const lines = r.victims.map(({ t, l, pages }) => {
    const items = [];
    for (let i = 0; i < pages.length; i += 2) items.push([pages[i], sim.origId(tr, pages[i], pages[i + 1])]);
    items.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    return `${t}.${l}:` + items.map(([a, b]) => `${tr.layers[a]}/${b}`).join(";");
  });
  return {
    accesses: r.accesses, misses: r.misses, compulsory: r.compulsory, repeat_misses: r.repeatMisses,
    evict_sha256: sha(lines.join("\n")), step_miss_sha256: shaI32(r.stepMisses),
    cum_misses_every64: checkpoints(r.stepMisses), per_layer_misses: Array.from(r.perLayerMisses),
  };
}

const golden = JSON.parse(fs.readFileSync(path.join(GDIR, "golden.json"), "utf8"));
const log = (...a) => { if (!QUIET) console.log(...a); };
log(`golden: ${path.join(GDIR, "golden.json")} (schema ${golden.schema}, numpy ${golden.environment?.numpy})`);

const counts = {};
const bump = (k) => { counts[k] = (counts[k] || 0) + 1; };
const traces = {};
async function loadSlice(m, slice, rel) {
  const p = npzPath(rel);
  if (!p) return null;
  const tr = await sim.loadCompact(fs.readFileSync(p));
  traces[`${m}/${slice}`] = tr;
  return tr;
}
const layerIndex = (tr) => Object.fromEntries(Array.from(tr.layers, (L, j) => [`L${L}`, j]));

for (const [m, G] of Object.entries(golden.models)) {
  // ---- hero3: {L: {policy: {B: rec}}}
  const hero = await loadSlice(m, "hero3", `examples/${m}_hero3.npz`);
  if (hero && G.hero3) {
    const li = layerIndex(hero);
    for (const [L, pols] of Object.entries(G.hero3)) for (const [pol, bs] of Object.entries(pols))
      for (const [B, want] of Object.entries(bs)) { cmp(`${m}/hero3/${L}/${pol}/B${B}`, simRecord(hero, li[L], pol, +B), want); bump("hero3 single-layer"); }
  }
  // ---- win128 uniform: {policy: {B: {L: rec}}} ; pool: {config: {B: rec}}
  const win = await loadSlice(m, "win128", `examples/${m}_win128.npz`);
  if (win && G.win128_uniform) {
    const li = layerIndex(win);
    for (const [pol, bs] of Object.entries(G.win128_uniform)) for (const [B, ls] of Object.entries(bs)) {
      let tm = 0, tc = 0;
      for (const [L, want] of Object.entries(ls)) {
        const rec = simRecord(win, li[L], pol, +B);
        tm += rec.misses; tc += rec.compulsory;
        cmp(`${m}/win128/${L}/${pol}/B${B}`, rec, want); bump("win128 single-layer (per layer)");
      }
      const tot = G.win128_uniform_totals?.[pol]?.[B];
      if (tot && Object.keys(ls).length === win.L) { cmp(`${m}/win128/total/${pol}/B${B}`, { misses: tm, compulsory: tc, repeat_misses: tm - tc }, tot); bump("win128 uniform totals"); }
    }
  }
  if (win && G.win128_pool) {
    for (const [cfg, bs] of Object.entries(G.win128_pool)) for (const [B, want] of Object.entries(bs)) {
      if (cfg.includes(":allrank:")) { nSkipped++; continue; }
      cmp(`${m}/win128/${cfg}/B${B}`, poolRecord(win, +B, cfg), want); bump("win128 pool");
    }
  }
  // ---- whole-document release traces (--full)
  if (flag("--full")) {
    const full = await loadSlice(m, "full", `release/${m}_full_compact.npz`);
    if (!full) { log(`  (no release trace for ${m}; --full skipped)`); continue; }
    const li = layerIndex(full);
    for (const [pol, bs] of Object.entries(G.full_curves || {})) for (const [B, ls] of Object.entries(bs))
      for (const [L, want] of Object.entries(ls)) { cmp(`${m}/full/${L}/${pol}/B${B}`, simRecord(full, li[L], pol, +B), want); bump("full-doc single-layer"); }
    for (const [cfg, bs] of Object.entries(G.full_pool || {})) for (const [B, want] of Object.entries(bs)) {
      if (cfg.includes(":allrank:")) { nSkipped++; continue; }
      cmp(`${m}/full/${cfg}/B${B}`, poolRecord(full, +B, cfg), want); bump("full-doc pool");
    }
  }
}
const goldenCompared = nCompared, goldenDiff = nDiff, goldenFields = nFields;
log(`\n[golden] ${goldenCompared} configurations, ${goldenFields} fields compared, ${goldenDiff} diffs; ${nSkipped} allrank (frozen P4) rows skipped (golden-only)`);
for (const [k, v] of Object.entries(counts)) log(`  ${k}: ${v}`);

// ============================================================================================ fuzz vs Python steer
const FUZZ_PY = String.raw`
import json, sys, heapq as _heapq, os
import numpy as np
from steer.simulate import simulate
from steer import pool as P
from steer.trace import to_compact, save_compact

n, seed, outdir = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
rng = np.random.default_rng(seed)

class Shim:
    def __init__(self): self.log = []
    def nsmallest(self, n, it, key=None):
        v = _heapq.nsmallest(n, it, key=key); self.log.append(v); return v

cases = []
for ci in range(n):
    T = int(rng.integers(8, 70)); L = int(rng.integers(1, 5)); K = int(rng.integers(2, 8)); P_ = int(rng.integers(K + 2, 4 * K + 20))
    grid = int(rng.choice([2, 4, 8, 64]))                       # coarse grids => many exact ties
    S = (rng.integers(-3 * grid, 3 * grid, size=(T, L, P_)) / grid).astype(np.float16)
    S[rng.random(S.shape) < 0.15] = np.float16(0.0)
    neg0 = rng.random(S.shape) < 0.15
    S[neg0] = np.float16(-0.0)
    R = np.full((T, L, K), -1, dtype=np.int16)
    for t in range(T):
        for l in range(L):
            k = K if rng.random() < 0.8 else int(rng.integers(1, K + 1))
            hot = max(K + 1, int(P_ * rng.uniform(0.3, 1.0)))
            pages = rng.choice(hot, size=k, replace=False)
            if rng.random() < 0.85:                              # best first, ties in random order
                pages = sorted(pages, key=lambda p: (-float(S[t, l, p]), rng.random()))
            R[t, l, :k] = pages
    # NaN before first selection for some pages (not eligible yet)
    for l in range(L):
        for p in range(P_):
            ts = np.nonzero((R[:, l] == p).any(axis=1))[0]
            f = int(ts[0]) if len(ts) else T
            if rng.random() < 0.5:
                S[:f, l, p] = np.nan
    S32 = S.astype(np.float32)
    path = os.path.join(outdir, f"case{ci}.npz")
    save_compact(path, to_compact(R, S, f"fuzz{ci}"))
    case = dict(id=ci, T=T, L=L, K=K, P=P_, npz=path, ranked=R.astype(int).tolist(),
                scores_f16=S.view(np.uint16).astype(int).tolist(), sim=[], pool=[])
    Kmax = max(int((R[:, l] >= 0).sum(axis=1).max()) for l in range(L))
    budgets = sorted({Kmax, Kmax + 1, Kmax + int(rng.integers(2, 3 * K + 2)), Kmax + int(rng.integers(0, 2 * K + 1))})
    pols = [("lru", {}), ("belady", {}), ("ema", dict(alpha=0.5)), ("ema", dict(alpha=float(rng.choice([0.0, 0.3, 0.6, 0.9])))),
            ("ema", dict(alpha=0.7, mode="selected")), ("ema", dict(alpha=float(rng.choice([0.25, 0.9])), mode="selected"))]
    for l in range(L):
        Kl = int((R[:, l] >= 0).sum(axis=1).max())
        for B in budgets:
            if B < Kl: continue
            for name, kw in pols:
                vic = {}
                def on_evict(t, v, _p, vic=vic): vic[t] = sorted(int(x) for x in v)
                c = simulate(R[:, l], S32[:, l], B, name, on_evict=on_evict, **kw)
                case["sim"].append(dict(l=l, B=B, name=name, kw=kw, misses=c["misses"], compulsory=c["compulsory"],
                                        accesses=c["accesses"], victims=[[t, v] for t, v in sorted(vic.items())]))
    for B in sorted({Kmax, Kmax + int(rng.integers(1, 2 * K + 2)), Kmax + int(rng.integers(0, 4 * K))}):
        for kind, kw in [("lru", {}), ("belady", {}), ("ema", dict(beta=0.0)), ("ema", dict(beta=0.5)), ("ema", dict(beta=2.0)),
                         ("ema", dict(beta=float(rng.choice([0.1, 1.0, 7.0])), alpha=float(rng.choice([0.3, 0.5, 0.8]))))]:
            shim = Shim(); P.heapq = shim
            try:
                miss, acc = P.pool_run(R, S32, B * L, kind, signal="z", **kw)
            finally:
                P.heapq = _heapq
            case["pool"].append(dict(B=B, kind=kind, kw=kw, misses=int(miss), accesses=int(acc),
                                     victims=[sorted([int(a), int(b)] for a, b in v) for v in shim.log]))
    cases.append(case)
json.dump(cases, sys.stdout)
`;

async function runFuzz(nCases, seed) {
  const py = opt("--python") || process.env.STEER_PYTHON
    || [path.join(REPO, ".venv/bin/python"), "python3"].find((p) => p === "python3" || fs.existsSync(p));
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "steer-parity-"));
  try {
    const pr = spawnSync(py, ["-c", FUZZ_PY, String(nCases), String(seed), tmp],
      { cwd: REPO, env: { ...process.env, PYTHONPATH: REPO, PYTHONDONTWRITEBYTECODE: "1" }, maxBuffer: 1 << 30, encoding: "utf8" });
    if (pr.status !== 0) throw new Error(`python fuzz generator failed:\n${pr.stderr}`);
    const cases = JSON.parse(pr.stdout);
    let nc = 0, nd = 0, nsim = 0, npool = 0, nties = 0, nneg0 = 0;
    const dd = [];
    for (const c of cases) {
      const scores = c.scores_f16.map((a) => a.map((b) => Array.from(sim.f16ToF64(Uint16Array.from(b)))));
      for (const step of c.scores_f16) for (const lay of step) for (const h of lay) if (h === 0x8000) nneg0++;
      const trDense = sim.fromDense(c.ranked, scores, `fuzz${c.id}`);
      const trNpz = await sim.loadCompact(fs.readFileSync(c.npz));
      for (const [fmtName, tr] of [["dense", trDense], ["npz", trNpz]]) {
        for (const s of c.sim) {
          const r = sim.simulateLayer(tr, s.l, s.B, { name: s.name, alpha: s.kw.alpha ?? 0.5, mode: s.kw.mode ?? "all" });
          const vic = [];
          for (let t = 0; t < r.T; t++) if (r.victims[t].length)
            vic.push([t, Array.from(r.victims[t], (x) => sim.origId(tr, s.l, x)).sort((a, b) => a - b)]);
          const got = JSON.stringify([r.misses, r.compulsory, r.accesses, vic]);
          const want = JSON.stringify([s.misses, s.compulsory, s.accesses, s.victims]);
          nc++; nsim++;
          if (got !== want) { nd++; if (dd.length < 10) dd.push(`fuzz${c.id}/${fmtName}/L${s.l}/${s.name}${JSON.stringify(s.kw)}/B${s.B}`); }
        }
        for (const s of c.pool) {
          const r = sim.simulatePool(tr, s.B, s.kind, { beta: s.kw.beta ?? 0, alpha: s.kw.alpha ?? 0.5 });
          const vic = r.victims.map(({ pages }) => {
            const it = [];
            for (let i = 0; i < pages.length; i += 2) it.push([pages[i], sim.origId(tr, pages[i], pages[i + 1])]);
            return it.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
          });
          nc++; npool++;
          if (JSON.stringify([r.misses, r.accesses, vic]) !== JSON.stringify([s.misses, s.accesses, s.victims])) {
            nd++; if (dd.length < 10) dd.push(`fuzz${c.id}/${fmtName}/pool_${s.kind}${JSON.stringify(s.kw)}/B${s.B}: js ${r.misses} py ${s.misses}`);
          }
        }
      }
      // count exact ties among selected scores (sanity: the fuzz does exercise tie-breaking)
      for (let t = 0; t < c.T; t++) for (let l = 0; l < c.L; l++) {
        const sel = c.ranked[t][l].filter((p) => p >= 0);
        const vals = sel.map((p) => sim.f16ToF64(Uint16Array.of(c.scores_f16[t][l][p]))[0]);
        if (new Set(vals).size < vals.length) nties++;
      }
    }
    return { cases: cases.length, compared: nc, diffs: nd, nsim, npool, nties, nneg0, details: dd };
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}

let fuzz = null;
if (!flag("--no-fuzz")) {
  const n = Number(opt("--fuzz", 60)), seed = Number(opt("--seed", 20261202));
  fuzz = await runFuzz(n, seed);
  log(`\n[fuzz] ${fuzz.cases} random traces (seed ${seed}): ${fuzz.compared} replays compared (dense + npz paths; ` +
      `${fuzz.nsim} single-layer, ${fuzz.npool} pool), ${fuzz.diffs} diffs; ${fuzz.nties} steps with exact selected-score ties, ${fuzz.nneg0} -0.0 scores`);
  for (const d of fuzz.details) log("  DIFF " + d);
}

// ============================================================================================ timing
function timeit(fn, reps = 7) {
  fn();                                             // warm-up (JIT)
  const ts = [];
  for (let i = 0; i < reps; i++) { const t0 = performance.now(); fn(); ts.push(performance.now() - t0); }
  ts.sort((a, b) => a - b);
  return ts[ts.length >> 1];
}
const timing = [];
log("\n[timing] Node " + process.version + " (median of 7 after warm-up)");
for (const m of Object.keys(golden.models)) {
  const hero = traces[`${m}/hero3`], win = traces[`${m}/win128`];
  if (hero) {
    for (let j = 0; j < hero.L; j++) {
      const all4 = timeit(() => { for (const p of ["lru", "ema:0.5", "ema_sel:0.7", "belady"]) sim.simulateLayer(hero, j, 96, p); });
      const ev4 = timeit(() => { for (const p of ["lru", "ema:0.5", "ema_sel:0.7", "belady"]) sim.simulateLayer(hero, j, 96, p, { events: true }); });
      timing.push(`${m} hero3 L${hero.layers[j]} (${hero.T} steps, ${sim.nPages(hero, j)} pages) 4 policies B96: ${all4.toFixed(1)} ms; with events: ${ev4.toFixed(1)} ms`);
    }
  }
  if (win) {
    for (const [k, o] of [["lru", {}], ["ema", { beta: 0.5 }], ["ema", { beta: 2.0 }], ["belady", {}]]) {
      const ms = timeit(() => sim.simulatePool(win, 96, k, o), 5);
      const ms128 = timeit(() => sim.simulatePool(win, 128, k, o), 5);
      timing.push(`${m} win128 pool_${k}${o.beta !== undefined ? ":z:" + o.beta : ""} (${win.T} steps x ${win.L} layers): B96 ${ms.toFixed(1)} ms, B128 ${ms128.toFixed(1)} ms`);
    }
    const u = timeit(() => sim.uniformTotals(win, 96, "ema:0.5"), 5);
    timing.push(`${m} win128 uniform STEER, all ${win.L} layers B96: ${u.toFixed(1)} ms`);
  }
}
for (const t of timing) log("  " + t);
const dec = [];
for (const rel of ["qwen3_06b_hero3", "qwen3_8b_win128"]) {
  const p = npzPath(`examples/${rel}.npz`);
  if (!p) continue;
  const bytes = fs.readFileSync(p);
  const t0 = performance.now();
  await sim.loadCompact(bytes);
  dec.push(`${rel}.npz decode (inflate + validate): ${(performance.now() - t0).toFixed(1)} ms`);
}
for (const t of dec) log("  " + t);

// ============================================================================================ summary
for (const d of diffs) console.log("DIFF " + d);
const totalDiff = goldenDiff + (fuzz ? fuzz.diffs : 0);
console.log(`\nSUMMARY golden: ${goldenCompared} configs / ${goldenFields} fields / ${goldenDiff} diffs` +
  (fuzz ? `; fuzz: ${fuzz.compared} replays / ${fuzz.diffs} diffs` : "; fuzz: skipped") +
  `; allrank skipped: ${nSkipped} -> ${totalDiff === 0 ? "PASS (0 diff)" : "FAIL"}`);
process.exit(totalDiff === 0 ? 0 : 1);

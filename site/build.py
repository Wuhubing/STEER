"""Build the STEER project site: one self-contained offline page plus a lazily loaded 8B data file.

    python site/build.py                  # re-run `reproduce.py --quick --json` (if NumPy is available), then build
    python site/build.py --no-reproduce   # (alias --skip-reproduce) reuse the committed record site/src/reproduce_quick.json

Outputs (standard library only, no network, no CDN):
    site/dist/index.html           page + CSS + JS + site/sim.mjs (as a classic script) + site/claims.json
                                   + the Qwen3-0.6B dev slices (hero3, win128) as base64 npz
    site/dist/data/8b.js           window.__STEER_8B__ = {hero3, win128} (Qwen3-8B dev slices, base64 npz),
                                   injected with <script src> on demand, so it works from file:// and GitHub Pages
    site/dist/assets/steer_poster.pdf   copy of docs/poster.pdf (when present)

Numbers in the static HTML come from site/claims.json through template tags, so every one carries data-claim:
    {{c:ID}}      <span data-claim="ID">display</span>
    {{ci:ID}}     display plus its 95% interval
    {{of:ID}}     the "x/y" form (display_of), e.g. 607/607
"""
import argparse
import base64
import datetime as dt
import gzip
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parent
ROOT = SITE.parent
SRC = SITE / "src"
DIST = SITE / "dist"
EXAMPLES = ROOT / "examples"
POSTER_SRCS = (ROOT / "docs" / "poster.pdf",                                         # committed copy (CI / Pages)
               Path.home() / "work" / "rkv-aris" / "poster_demo" / "poster_demo.pdf")   # maintainer's source
REPRO_RECORD = SRC / "reproduce_quick.json"
FIRST_SCREEN_LIMIT = 4.5e6       # G6
LAZY_LIMIT = 4.5e6


# ============================================================================================ claims

def iter_records(obj):
    if isinstance(obj, dict):
        if "claim_id" in obj and "value" in obj:
            yield obj
            return
        for v in obj.values():
            yield from iter_records(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from iter_records(v)


CLAIMS = json.loads((SITE / "claims.json").read_text())
BY_ID = {r["id"]: r for r in iter_records(CLAIMS)}


def rec(rid):
    if rid not in BY_ID:
        raise KeyError(f"claims.json has no record {rid!r}")
    return BY_ID[rid]


def esc(s):
    return html.escape(str(s), quote=True)


def claim_span(rid, form="c", cls="cl"):
    r = rec(rid)
    if form == "of":
        text = r.get("display_of") or r["display"]
    elif form == "ci":
        ci = r.get("display_ci")
        text = r["display"] + (f' <small class="ci">{esc(ci)}</small>' if ci else "")
        return f'<span class="{cls}" data-claim="{esc(rid)}">{text}</span>'
    else:
        text = r["display"]
    return f'<span class="{cls}" data-claim="{esc(rid)}">{esc(text)}</span>'


def expand_claims(src):
    def sub(m):
        return claim_span(m.group(2), m.group(1))
    return re.sub(r"\{\{(c|ci|of):([^}\s]+)\}\}", sub, src)


def svg_claim(rid, x, y, cls="", anchor="start", text=None):
    r = rec(rid)
    t = esc(text if text is not None else r["display"])
    return (f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}" '
            f'data-claim="{esc(rid)}">{t}</text>')


# ============================================================================================ static SVG figures

FOREST_SETS = [
    ("v1", "Held-out v1 · Qwen3-0.6B · 21 docs", ["current_score", "steer", "alloc_steer"]),
    ("8b", "Held-out 8B · Qwen3-8B · 21 docs", ["current_score", "steer", "alloc_steer"]),
    ("v3_06b", "Held-out v3 · Qwen3-0.6B · 21 docs", ["steer", "p2", "alloc_steer", "steer_pool"]),
    ("v3_8b", "Held-out v3 · Qwen3-8B · same 21 docs", ["steer", "p2", "alloc_steer", "steer_pool"]),
]
METHOD_LABEL = {
    "current_score": "Current score only", "steer": "STEER", "p2": "STEER + P2 kernel",
    "alloc_steer": "Static alloc + STEER", "steer_pool": "STEER-Pool (online)", "decayed_sum": "Decayed sum",
}
METHOD_CLASS = {"current_score": "m-cur", "steer": "m-steer", "p2": "m-p2", "alloc_steer": "m-alloc",
                "steer_pool": "m-pool"}


def forest_svg():
    W, left, right = 780, 250, 150
    row_h, head_h = 22, 22
    n_rows = sum(len(m) for _, _, m in FOREST_SETS)
    H = 34 + n_rows * row_h + len(FOREST_SETS) * head_h + 30
    x0, x1 = 0.0, 0.6
    sx = lambda g: left + (g - x0) / (x1 - x0) * (W - left - right)
    out = [f'<svg viewBox="0 0 {W} {H}" class="fig forest" role="img" '
           f'aria-label="Forest plot: share G of the LRU-to-Bélády miss gap closed, 95% intervals, B = 96, '
           f'three preregistered held-out sets, four set-model evaluations">']
    for g in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        x = sx(g)
        out.append(f'<line x1="{x:.1f}" y1="24" x2="{x:.1f}" y2="{H - 26}" class="grid{" zero" if g == 0 else ""}"/>')
        out.append(f'<text x="{x:.1f}" y="{H - 10}" class="tick" text-anchor="middle">{g:.1f}</text>')
    out.append(f'<text x="{sx(0.6):.1f}" y="16" class="axis-t" text-anchor="end">G → (Bélády = 1.0, off scale)</text>')
    out.append(f'<text x="{left - 8}" y="16" class="axis-t" text-anchor="end">LRU = 0</text>')
    y = 34
    for key, label, methods in FOREST_SETS:
        out.append(f'<text x="8" y="{y + 14}" class="grp">{esc(label)}</text>')
        y += head_h
        for m in methods:
            base = f"heldout.{key}.B96.{m}"
            g = rec(base + ".G")
            lo, hi = g["ci95"]
            cy = y + row_h / 2
            out.append(f'<text x="20" y="{cy + 4:.1f}" class="lab">{esc(METHOD_LABEL[m])}</text>')
            out.append(f'<line x1="{sx(lo):.1f}" y1="{cy:.1f}" x2="{sx(hi):.1f}" y2="{cy:.1f}" class="ciw {METHOD_CLASS[m]}"/>')
            out.append(f'<circle cx="{sx(g["value"]):.1f}" cy="{cy:.1f}" r="5" class="pt {METHOD_CLASS[m]}"/>')
            out.append(svg_claim(base + ".G", W - right + 12, cy + 4, "val"))
            out.append(svg_claim(base + ".repeat_miss_reduction", W - 8, cy + 4, "val2", "end"))
            y += row_h
    out.append(f'<text x="{W - right + 12}" y="{H - 10}" class="tick">G</text>')
    out.append(f'<text x="{W - 8}" y="{H - 10}" class="tick" text-anchor="end">repeat-miss ↓</text>')
    out.append("</svg>")
    return "\n".join(out)


LADDER = [  # (dev_ladder step key, label, record id pattern)
    ("selected_only", "Selected-only EMA", "dev.ladder.{m}.B96.selected_only.repeat_miss_reduction"),
    ("random", "Random", "dev.main.{m}.B96.random.repeat_miss_reduction"),
    ("lru", "LRU", "dev.main.{m}.B96.lru.repeat_miss_reduction"),
    ("current_score", "Current score", "dev.main.{m}.B96.current_score.repeat_miss_reduction"),
    ("steer", "STEER", "dev.main.{m}.B96.steer.repeat_miss_reduction"),
    ("p2", "P2 kernel", "dev.main.{m}.B96.p2.repeat_miss_reduction"),
    ("alloc_steer", "Static alloc + STEER", "dev.ladder.{m}.B96.alloc_steer.repeat_miss_reduction"),
    ("belady", "Bélády (offline)", "dev.main.{m}.B96.belady.repeat_miss_reduction"),
]


def ladder_svg():
    W, left, right = 760, 170, 20
    row_h = 30
    H = 40 + len(LADDER) * row_h + 34
    v0, v1 = -0.9, 0.45
    sx = lambda v: left + (v - v0) / (v1 - v0) * (W - left - right)
    out = [f'<svg viewBox="0 0 {W} {H}" class="fig ladder" role="img" aria-label="Information ablation ladder: '
           f'repeat-miss reduction versus LRU on the 14 dev documents per model, B = 96">']
    for v in (-0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4):
        x = sx(v)
        out.append(f'<line x1="{x:.1f}" y1="30" x2="{x:.1f}" y2="{H - 28}" class="grid{" zero" if v == 0 else ""}"/>')
        out.append(f'<text x="{x:.1f}" y="{H - 12}" class="tick" text-anchor="middle">{v * 100:+.0f}%</text>'
                   .replace("+0%", "0%"))
    out.append(f'<text x="{sx(0) + 6:.1f}" y="20" class="axis-t">fewer repeat misses than LRU →</text>')
    out.append(f'<text x="{sx(0) - 6:.1f}" y="20" class="axis-t" text-anchor="end">← more</text>')
    y = 36
    for key, label, pat in LADDER:
        out.append(f'<text x="8" y="{y + 15}" class="lab{" hl" if key == "steer" else ""}">{esc(label)}</text>')
        for j, (m, cls) in enumerate((("0.6b", "b06"), ("8b", "b8"))):
            r = rec(pat.format(m=m))
            v = r["value"]
            by = y + 3 + j * 11
            xa, xb = sorted((sx(0), sx(v)))
            out.append(f'<rect x="{xa:.1f}" y="{by:.1f}" width="{max(xb - xa, 1.5):.1f}" height="9" class="bar {cls}"/>')
            tx = (xb + 4) if v >= 0 else (xa - 4)
            out.append(svg_claim(pat.format(m=m), tx, by + 8, f"val small {cls}", "start" if v >= 0 else "end"))
        y += row_h
    out.append("</svg>")
    return "\n".join(out)


def heterogeneity_svg():
    W, H, left, right = 760, 128, 120, 30
    lo, hi = 0.002, 0.25           # log scale of per-layer LRU miss rate
    import math
    sx = lambda v: left + (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (W - left - right)
    out = [f'<svg viewBox="0 0 {W} {H}" class="fig het" role="img" aria-label="Range of per-layer LRU miss rate on '
           f'dev documents (dev-set descriptive statistic)">']
    for v, t in ((0.003, "0.3%"), (0.01, "1%"), (0.03, "3%"), (0.1, "10%"), (0.2, "20%")):
        x = sx(v)
        out.append(f'<line x1="{x:.1f}" y1="14" x2="{x:.1f}" y2="{H - 26}" class="grid"/>')
        out.append(f'<text x="{x:.1f}" y="{H - 10}" class="tick" text-anchor="middle">{t}</text>')
    y = 26
    for m, label, cls in (("0.6b", "Qwen3-0.6B", "b06"), ("8b", "Qwen3-8B", "b8")):
        a = rec(f"dev.layer_heterogeneity.{m}.miss_rate_min")
        b = rec(f"dev.layer_heterogeneity.{m}.miss_rate_max")
        xa, xb = sx(a["value"]), sx(b["value"])
        out.append(f'<text x="8" y="{y + 12}" class="lab">{label}</text>')
        out.append(f'<line x1="{xa:.1f}" y1="{y + 8}" x2="{xb:.1f}" y2="{y + 8}" class="range {cls}"/>')
        out.append(f'<circle cx="{xa:.1f}" cy="{y + 8}" r="4" class="pt {cls}"/><circle cx="{xb:.1f}" cy="{y + 8}" r="4" class="pt {cls}"/>')
        out.append(svg_claim(f"dev.layer_heterogeneity.{m}.miss_rate_min", xa - 8, y + 12, "val small", "end"))
        out.append(svg_claim(f"dev.layer_heterogeneity.{m}.miss_rate_max", xb + 8, y + 12, "val small"))
        y += 36
    out.append("</svg>")
    return "\n".join(out)


# ============================================================================================ calculator data

def calculator_data():
    """Measured points for the 'When does it pay?' panel (all fields keep their claim ids)."""
    def pt(p, link):
        tr, s, pr = p["throughput_ratio"], p["transfer_share_lru"], p["predicted_ratio"]
        return {"link": link, "config": p["config"], "batch": p["batch"], "policy": p["policy"],
                "delay": p.get("delay_ns_per_byte"),
                "s": s["value"], "s_disp": s["display"], "s_id": s["id"],
                "r": tr["value"], "r_disp": tr["display"], "ci": tr.get("ci95"), "ci_disp": tr.get("display_ci"),
                "r_id": tr["id"], "pred": pr["value"], "pred_disp": pr["display"]}
    pcie = [pt(p, "pcie") for p in CLAIMS["systems"]["pcie4"]["points"]
            if p["policy"] in ("ema", "alloc_ema", "belady")]
    slow = [pt(p, "slow") for p in CLAIMS["systems"]["simulated_slow_link"]["points"]]
    # r (share of LRU transfer removed) implied by the committed predicted_ratio = 1 / (1 - s r) on the slow-link runs
    r_impl = {}
    for pol in ("ema", "alloc_ema", "belady"):
        rs = [(1 - 1 / p["pred"]) / p["s"] for p in slow if p["policy"] == pol]
        r_impl[pol] = sum(rs) / len(rs)
    return {"pcie": pcie, "slow": slow, "r_implied": r_impl,
            "measured_lo": 0.05, "measured_hi": CLAIMS["systems"]["simulated_slow_link"]["range"]
            ["transfer_share_max"]["value"]}


# ============================================================================================ reproduce record

def run_reproduce(record_path):
    cands = [sys.executable, str(ROOT / ".venv" / "bin" / "python")]
    for py in cands:
        if not Path(py).exists():
            continue
        ok = subprocess.run([py, "-c", "import numpy"], capture_output=True).returncode == 0
        if not ok:
            continue
        print(f"[build] running reproduce.py --quick --json with {py} ...", flush=True)
        tmp = record_path.with_suffix(".tmp.json")
        p = subprocess.run([py, str(ROOT / "reproduce.py"), "--quick", "--quiet", "--json", str(tmp)],
                           cwd=ROOT, capture_output=True, text=True)
        if p.returncode == 0 and tmp.exists():
            tmp.replace(record_path)
            return True
        print(f"[build] reproduce.py failed (rc {p.returncode}); keeping the previous record\n{p.stdout[-800:]}"
              f"{p.stderr[-800:]}")
        tmp.unlink(missing_ok=True)
        return False
    print("[build] NumPy not available; reusing the committed reproduce record")
    return False


def repro_html(rec_):
    env = rec_.get("environment", {})
    secs = rec_.get("sections", {})
    rows = []
    replay = secs.get("replay", {})
    for h in replay.get("hero", [])[:12]:
        red = h.get("repeat_miss_reduction_vs_lru")
        rows.append(f'<tr><td>{esc(h["model"])}</td><td>L{h["layer"]}</td><td>B{h["B"]}</td>'
                    f'<td>{esc(h["policy"])}</td><td class="num">{h["misses"]}</td>'
                    f'<td class="num">{h["repeat_misses"]}</td>'
                    f'<td class="num">{"—" if red is None else f"{red * 100:+.1f}%".replace("-", "−")}</td>'
                    f'<td>{"✓" if h.get("golden") else "✗"}</td></tr>')
    transcript = rec_.get("transcript")
    if isinstance(transcript, list):
        transcript = "\n".join(transcript)
    commit = str(rec_.get("evidence_commit", ""))[:7]
    head = (f'<div class="repro-head"><span class="verdict {"ok" if rec_.get("all_pass") else "bad"}">'
            f'{esc(rec_.get("verdict", ""))}</span> <b>{rec_.get("passed")}/{rec_.get("total")}</b> checks in '
            f'<b>{rec_.get("seconds")} s</b> · mode <code>{esc(rec_.get("mode"))}</code> · '
            f'{esc(rec_.get("started_utc"))} · Python {esc(env.get("python"))}, NumPy {esc(env.get("numpy"))}, '
            f'{esc(env.get("platform"))} {esc(env.get("machine"))} · evidence <code>{esc(commit)}</code></div>')
    table = ('<div class="tbl-wrap"><table class="repro-tab"><thead><tr><th>model</th><th>layer</th><th>budget</th><th>policy</th>'
             '<th>misses</th><th>repeat</th><th>vs LRU</th><th>golden</th></tr></thead><tbody>'
             + "".join(rows) + "</tbody></table></div>") if rows else ""
    tx = (f'<details class="transcript"><summary>Full transcript of this run</summary><pre>{esc(transcript)}</pre>'
          f'</details>') if transcript else ""
    return head + table + tx


# ============================================================================================ JS bundling

def sim_as_classic_script(src):
    names = re.findall(r"^export\s+(?:async\s+)?(?:function|const|let|class)\s+([A-Za-z_$][\w$]*)", src, re.M)
    body = re.sub(r"^export\s+", "", src, flags=re.M)
    return ("(function () {\n\"use strict\";\n" + body + "\nwindow.STEER_SIM = {" + ", ".join(names) + "};\n})();\n")


def b64_npz(path):
    raw = path.read_bytes()
    gz = gzip.compress(raw, 9, mtime=0)
    data = gz if len(gz) < len(raw) * 0.97 else raw
    return base64.b64encode(data).decode("ascii"), hashlib.sha256(raw).hexdigest(), len(raw)


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def golden_subset():
    g = json.loads((EXAMPLES / "golden.json").read_text())
    out = {}
    for key, m in g["models"].items():
        fp = m["full_pool"]
        fc = m["full_curves"]
        sub = {"rid": m["rid"], "hero_layers": m["hero_layers"], "window": m["window"],
               "full_pool": {k: {b: {"misses": v["misses"], "repeat_misses": v["repeat_misses"],
                                     "compulsory": v["compulsory"]} for b, v in d.items()} for k, d in fp.items()},
               "full_curves": {k: {b: {"misses": v["misses"], "repeat_misses": v["repeat_misses"]}
                                   for b, v in d.items()} for k, d in fc.items()},
               "win128_pool": {k: {b: {"misses": v["misses"], "repeat_misses": v["repeat_misses"]}
                                   for b, v in d.items()} for k, d in m["win128_pool"].items()},
               "win128_uniform": {k: {b: {"misses": v["misses"], "repeat_misses": v["repeat_misses"]}
                                      for b, v in d.items()} for k, d in m["win128_uniform"].items()},
               "hero3": {L: {k: {b: {"misses": v["misses"], "repeat_misses": v["repeat_misses"]}
                                 for b, v in d.items()} for k, d in hv.items()} for L, hv in m["hero3"].items()}}
        out[key] = sub
    out["frozen"] = g["frozen"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-reproduce", "--skip-reproduce", dest="no_reproduce", action="store_true",
                    help="reuse site/src/reproduce_quick.json")
    a = ap.parse_args(argv)

    if not a.no_reproduce:
        run_reproduce(REPRO_RECORD)
    if not REPRO_RECORD.exists():
        sys.exit("site/src/reproduce_quick.json is missing and reproduce.py could not run (install NumPy)")
    repro = json.loads(REPRO_RECORD.read_text())

    DIST.mkdir(parents=True, exist_ok=True)
    (DIST / "data").mkdir(exist_ok=True)
    (DIST / "assets").mkdir(exist_ok=True)

    # data
    h06, h06_sha, _ = b64_npz(EXAMPLES / "qwen3_06b_hero3.npz")
    w06, w06_sha, _ = b64_npz(EXAMPLES / "qwen3_06b_win128.npz")
    h8, h8_sha, _ = b64_npz(EXAMPLES / "qwen3_8b_hero3.npz")
    w8, w8_sha, _ = b64_npz(EXAMPLES / "qwen3_8b_win128.npz")
    data_sha = hashlib.sha256((h06_sha + w06_sha + h8_sha + w8_sha).encode()).hexdigest()[:16]
    js8 = ("/* STEER site data: Qwen3-8B dev slices (examples/qwen3_8b_{hero3,win128}.npz, base64). "
           "Generated by site/build.py. */\nwindow.__STEER_8B__ = " +
           json.dumps({"hero3": h8, "win128": w8, "sha256": {"hero3": h8_sha, "win128": w8_sha}}) + ";\n")
    (DIST / "data" / "8b.js").write_text(js8)

    # poster
    poster_ok = False
    poster_src = next((p for p in POSTER_SRCS if p.exists()), None)
    if poster_src is not None:
        shutil.copyfile(poster_src, DIST / "assets" / "steer_poster.pdf")
        poster_ok = True
    elif (DIST / "assets" / "steer_poster.pdf").exists():
        poster_ok = True

    # page
    tpl = (SRC / "index.html").read_text()
    css = (SRC / "style.css").read_text()
    app = (SRC / "app.js").read_text()
    sim = sim_as_classic_script((SITE / "sim.mjs").read_text())
    claims_min = json.dumps(CLAIMS, separators=(",", ":"), ensure_ascii=False)
    claims_b64 = base64.b64encode(gzip.compress(claims_min.encode(), 9, mtime=0)).decode()
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    commit = git_commit()
    ev = CLAIMS["evidence"]
    build_meta = {"commit": commit, "evidence_commit": ev["origin_commit_short"],
                  "evidence_manifest_sha256": ev["manifest_sha256"][:16], "data_sha": data_sha, "built_utc": now,
                  "claims_records": len(BY_ID)}
    side = {"calc": calculator_data(), "golden": golden_subset(),
            "repro": {k: repro.get(k) for k in ("verdict", "passed", "total", "seconds", "started_utc", "labels")},
            "build": build_meta}

    page = tpl
    page = page.replace("{{FOREST}}", forest_svg())
    page = page.replace("{{LADDER}}", ladder_svg())
    page = page.replace("{{HETERO}}", heterogeneity_svg())
    page = page.replace("{{REPRO}}", repro_html(repro))
    page = page.replace("{{POSTER_HREF}}", "assets/steer_poster.pdf" if poster_ok else "#")
    page = page.replace("{{BUILD_META}}", esc(", ".join(f"{k}={v}" for k, v in build_meta.items())))
    page = page.replace("{{BUILD_FOOT}}", esc(f"build {commit} · evidence {ev['origin_commit_short']} · "
                                              f"manifest {ev['manifest_sha256'][:12]} · data {data_sha} · {now}"))
    page = expand_claims(page)
    left = [x for x in re.findall(r"\{\{[^}]*\}\}", page) if x not in ("{{CSS}}", "{{SCRIPTS}}")]
    if left:
        sys.exit(f"unexpanded template tags: {left[:5]}")
    page = page.replace("/*{{CSS}}*/", css)
    blobs = (f'<script type="application/octet-stream" id="d-06b-hero3">{h06}</script>\n'
             f'<script type="application/octet-stream" id="d-06b-win128">{w06}</script>\n'
             f'<script type="application/octet-stream" id="d-claims">{claims_b64}</script>\n'
             f'<script type="application/json" id="d-side">{json.dumps(side, separators=(",", ":"))}</script>\n'
             f"<script>\n{sim}</script>\n<script>\n{app}</script>")
    page = page.replace("<!--{{SCRIPTS}}-->", blobs)
    out = DIST / "index.html"
    out.write_text(page)

    n1, n2 = out.stat().st_size, (DIST / "data" / "8b.js").stat().st_size
    print(f"[build] {out.relative_to(ROOT)}  {n1:,} bytes ({n1 / 1e6:.2f} MB)")
    print(f"[build] {(DIST / 'data' / '8b.js').relative_to(ROOT)}  {n2:,} bytes ({n2 / 1e6:.2f} MB)")
    if poster_ok:
        print(f"[build] dist/assets/steer_poster.pdf  {(DIST / 'assets' / 'steer_poster.pdf').stat().st_size:,} bytes")
    print(f"[build] data-claim spans: {page.count('data-claim=')}; records available: {len(BY_ID)}")
    if n1 > FIRST_SCREEN_LIMIT or n2 > LAZY_LIMIT:
        sys.exit("G6 size budget exceeded")
    # lab-sensitive residue anywhere in the shipped files (including scripts and data)
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import check_claims as cc
        rules = cc.NEVER_EXEMPT[3:] + cc._local_tokens()
        for f in (out, DIST / "data" / "8b.js"):
            txt = f.read_text()
            for name, rx in rules:
                m = rx.search(txt)
                if m:
                    sys.exit(f"[build] {f.name}: {name} at offset {m.start()}")
        print("[build] no lab-sensitive residue in shipped files")
    except ImportError:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())

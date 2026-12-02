/* STEER project site: page logic. Plain JS, no dependencies; uses window.STEER_SIM (site/sim.mjs). */
(function () {
"use strict";
const SIM = window.STEER_SIM;
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const SIDE = JSON.parse($("#d-side").textContent);
const G = SIDE.golden;
const REDUCED = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
const NS = "http://www.w3.org/2000/svg";
const BUDGETS_TV = [72, 80, 96, 128, 192, 256];
const BUDGETS_SWEEP = [64, 72, 80, 88, 96, 104, 112, 128, 160, 192, 256];

const MODELS = {
  "06b": { key: "qwen3_06b", name: "Qwen3-0.6B", L: 28, hero: G.qwen3_06b.hero_layers, alphaSel: 0.7,
           doc: G.qwen3_06b.rid.split("/")[1].slice(0, 8) },
  "8b":  { key: "qwen3_8b", name: "Qwen3-8B", L: 36, hero: G.qwen3_8b.hero_layers, alphaSel: 0.9,
           doc: G.qwen3_8b.rid.split("/")[1].slice(0, 8) },
};
const HERO_ROLE = ["layer 0", "median", "highest miss"];
function frozen(m, B) { return G.frozen[MODELS[m].key][String(B)] || G.frozen[MODELS[m].key]["96"]; }
function alphaFor(m, B) { return (G.frozen[MODELS[m].key][String(B)] || G.frozen[MODELS[m].key]["96"]).ema_alpha; }

// ------------------------------------------------------------------ utilities
function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function hex(c) {
  c = c.replace("#", "");
  if (c.length === 3) c = c.split("").map((x) => x + x).join("");
  return [parseInt(c.slice(0, 2), 16), parseInt(c.slice(2, 4), 16), parseInt(c.slice(4, 6), 16)];
}
let HEAT = null;
function heatStops() { HEAT = ["--heat-cold", "--heat-cool", "--heat-warm", "--gold"].map((n) => hex(css(n) || "#888888")); }
function heat(u) {                             // u in [0, 1]
  if (!HEAT) heatStops();
  if (!(u >= 0)) u = 0; if (u > 1) u = 1;
  const x = u * (HEAT.length - 1), i = Math.min(HEAT.length - 2, Math.floor(x)), f = x - i;
  const a = HEAT[i], b = HEAT[i + 1];
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * f)},${Math.round(a[1] + (b[1] - a[1]) * f)},${Math.round(a[2] + (b[2] - a[2]) * f)})`;
}
// EMA -> colour position: -0.2 and below cold grey (eviction candidates), 0 = cool, >= 0.8 STEER orange-red
function emaU(v) { return v < 0 ? 0.33 * Math.max(0, 1 + v / 0.2) : 0.33 + 0.67 * Math.min(1, Math.sqrt(v / 0.8)); }
function pct(x, d = 1, sign = true) {
  if (!isFinite(x)) return "—";
  const s = (x * 100).toFixed(d);
  return ((sign && x > 0) ? "+" : "") + s.replace("-", "−") + "%";
}
function el(tag, attrs = {}, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  return e;
}
function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
function fmt(n) { return Number(n).toLocaleString("en-US"); }
function setStatus(msg) { $("#model-status").textContent = msg || ""; }
const nextFrame = () => new Promise((r) => setTimeout(r, 0));

function segment(container, values, current, onPick, label = (v) => String(v), extraClass = () => "") {
  clear(container);
  for (const v of values) {
    const b = document.createElement("button");
    b.type = "button"; b.setAttribute("role", "radio"); b.dataset.v = v;
    b.setAttribute("aria-checked", String(v === current));
    b.textContent = label(v);
    const ec = extraClass(v); if (ec) b.classList.add(ec);
    b.addEventListener("click", () => {
      $$("button", container).forEach((x) => x.setAttribute("aria-checked", String(x === b)));
      onPick(v);
    });
    container.appendChild(b);
  }
}
function fitCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth || 300, h = cv.clientHeight || 150;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

// ------------------------------------------------------------------ data
const DATA = { "06b": null, "8b": null };
function load8bScript() {
  return new Promise((res, rej) => {
    if (window.__STEER_8B__) return res(window.__STEER_8B__);
    const s = document.createElement("script");
    s.src = "data/8b.js";
    s.onload = () => (window.__STEER_8B__ ? res(window.__STEER_8B__) : rej(new Error("data/8b.js is empty")));
    s.onerror = () => rej(new Error("data/8b.js not found next to index.html"));
    document.head.appendChild(s);
  });
}
async function loadModel(m) {
  if (DATA[m]) return DATA[m];
  let src;
  if (m === "06b") src = { hero3: $("#d-06b-hero3").textContent, win128: $("#d-06b-win128").textContent };
  else src = await load8bScript();
  const hero = await SIM.loadCompact(src.hero3);
  const win = await SIM.loadCompact(src.win128);
  DATA[m] = { hero, win };
  return DATA[m];
}
function layerIdx(tr, orig) { return Array.from(tr.layers).indexOf(orig); }

let BYID = {};
async function loadClaims() {
  try {
    const bytes = await SIM.gunzip(SIM.base64ToBytes($("#d-claims").textContent));
    const claims = JSON.parse(new TextDecoder().decode(bytes));
    const walk = (o) => {
      if (o && typeof o === "object") {
        if (Array.isArray(o)) { o.forEach(walk); return; }
        if ("claim_id" in o && "value" in o) { BYID[o.id] = o; return; }
        Object.values(o).forEach(walk);
      }
    };
    walk(claims);
    window.STEER_CLAIMS = claims;
  } catch (e) { console.warn("claims decode failed", e); }
}

// ------------------------------------------------------------------ provenance tooltips
function initTips() {
  const tip = $("#tip");
  const show = (ev) => {
    const t = ev.target.closest("[data-claim]");
    if (!t) return;
    const r = BYID[t.getAttribute("data-claim")];
    if (!r) return;
    const files = Array.isArray(r.evidence_file) ? r.evidence_file.join(", ") : r.evidence_file;
    tip.innerHTML = "";
    const add = (k, v) => { const d = document.createElement("div"); const b = document.createElement("b"); b.textContent = k + " "; d.appendChild(b); d.appendChild(document.createTextNode(v)); tip.appendChild(d); };
    add("claim", `${r.claim_id} · ${r.id}`);
    add("value", r.display + (r.display_ci ? " " + r.display_ci : ""));
    add("evidence", "evidence/" + files);
    add("columns", r.evidence_columns);
    add("strength", r.evidence_strength.replace(/_/g, " ") + " · " + r.status.replace(/_/g, " "));
    tip.hidden = false;
    move(ev);
  };
  const move = (ev) => {
    if (tip.hidden) return;
    const x = Math.min(window.innerWidth - tip.offsetWidth - 8, ev.clientX + 12);
    const y = ev.clientY + 16 + tip.offsetHeight > window.innerHeight ? ev.clientY - tip.offsetHeight - 10 : ev.clientY + 16;
    tip.style.left = Math.max(8, x) + "px"; tip.style.top = Math.max(8, y) + "px";
  };
  document.addEventListener("mouseover", show);
  document.addEventListener("mousemove", move);
  document.addEventListener("mouseout", (ev) => { if (ev.target.closest && ev.target.closest("[data-claim]")) tip.hidden = true; });
}

// ------------------------------------------------------------------ helpers on runs
function residentSlot(run, t, c) {
  const B = run.B, sp = run.events.slotPage;
  for (let s = 0; s < B; s++) if (sp[t * B + s] === c) return s;
  return -1;
}
function pageTimeline(tr, li, c, runs) {          // per-step series for one page
  const T = tr.T, rows = SIM.layerRows(tr, li);
  const sel = new Uint8Array(T), z = new Float64Array(T).fill(NaN);
  const out = { sel, z };
  for (let t = 0; t < T; t++) {
    const r = rows[t];
    for (let i = 0; i < r.length; i++) if (r[i] === c) { sel[t] = 1; break; }
    z[t] = SIM.zAt(tr, li, t, c);
  }
  for (const name in runs) {
    const run = runs[name];
    if (!run || !run.events) continue;
    const res = new Uint8Array(T), val = new Float64Array(T).fill(NaN), ev = new Int32Array(T).fill(0);
    for (let t = 0; t < T; t++) {
      const s = residentSlot(run, t, c);
      if (s >= 0) { res[t] = 1; val[t] = run.events.slotValue[t * run.B + s]; }
      const v = run.victims[t];
      for (let i = 0; i < v.length; i++) if (v[i] === c) ev[t] = 1;
    }
    out[name] = { res, val, ev };
  }
  return out;
}
// first step where LRU evicts a page that is re-picked soon while STEER keeps it resident (the "story" event)
function findStory(tr, li, lru, st) {
  for (let t = 60; t < tr.T; t++) {
    const v = lru.victims[t], nx = lru.events.victimNext[t];
    for (let i = 0; i < v.length; i++) {
      const c = v[i], tn = nx[i];
      if (tn < 0 || tn - t > 16 || tn - t < 4) continue;
      let kept = true;
      for (let u = t; u <= tn; u++) if (residentSlot(st, u, c) < 0) { kept = false; break; }
      if (kept) return { t, c, tn };
    }
  }
  return null;
}

// ================================================================== HERO animation
const hero = { playing: !REDUCED, t: 0, ready: false, raf: 0, last: 0 };
async function initHero() {
  const d = await loadModel("06b");
  const tr = d.hero, li = layerIdx(tr, 0), B = 96, c = SIM.compactId(tr, li, 1071);
  const a = alphaFor("06b", 96);
  const lru = SIM.simulateLayer(tr, li, B, "lru", { events: true });
  const st = SIM.simulateLayer(tr, li, B, "ema", { alpha: a, events: true });
  let tEv = -1, tMiss = -1;
  for (let t = 0; t < tr.T && tEv < 0; t++) if (Array.from(lru.victims[t]).includes(c)) tEv = t;
  const rows = SIM.layerRows(tr, li);
  for (let t = tEv + 1; t < tr.T; t++) if (Array.from(rows[t]).includes(c)) { tMiss = t; break; }
  let lastUse = -1;
  for (let t = tEv; t >= 0; t--) if (Array.from(rows[t]).includes(c)) { lastUse = t; break; }
  const t0 = Math.max(0, Math.min(lastUse - 4, tEv - 18)), t1 = Math.min(tr.T - 1, tMiss + 10);
  const tl = pageTimeline(tr, li, c, { lru, st });
  // what STEER evicted at the same step
  const stV = Array.from(st.victims[tEv]).map((v) => SIM.origId(tr, li, v));
  const stVslots = st.events.victimSlots[tEv];
  const steerEma = st.events.slotValue; // values after step
  hero.d = { tr, li, c, lru, st, tEv, tMiss, lastUse, t0, t1, tl, stV, a, B, stVslots, steerEma };
  hero.t = REDUCED ? t1 : t0;
  drawHeroStatic();
  hero.ready = true;
  updateHero();
  const btn = $("#hero-play");
  const setBtn = () => { btn.textContent = hero.playing ? "⏸" : "▶"; btn.setAttribute("aria-label", hero.playing ? "Pause animation" : "Play animation"); };
  setBtn();
  btn.addEventListener("click", () => { hero.playing = !hero.playing; if (hero.playing && hero.t >= hero.d.t1) hero.t = hero.d.t0; setBtn(); if (hero.playing) loopHero(); });
  if (hero.playing) loopHero();
}
const HX = (t) => 70 + (t - hero.d.t0) / (hero.d.t1 - hero.d.t0) * 470;
function drawHeroStatic() {
  const svg = $("#hero-svg"); clear(svg);
  const { t0, t1, tl, tEv, tMiss, lastUse } = hero.d;
  const defs = el("defs"); const cp = el("clipPath", { id: "hero-clip" });
  cp.appendChild(el("rect", { id: "hero-cliprect", x: 0, y: 0, width: 70, height: 300 })); defs.appendChild(cp); svg.appendChild(defs);
  const lab = (y, t) => svg.appendChild(el("text", { x: 4, y, class: "hlab", "font-size": 11, fill: css("--text-secondary") }, t));
  lab(36, "picked"); lab(88, "LRU"); lab(140, "STEER"); lab(196, "z / EMA");
  for (let t = Math.ceil(t0 / 5) * 5; t <= t1; t += 5) {
    svg.appendChild(el("line", { x1: HX(t), y1: 18, x2: HX(t), y2: 270, stroke: css("--grid") }));
    svg.appendChild(el("text", { x: HX(t), y: 288, "text-anchor": "middle", "font-size": 10, fill: css("--text-muted") }, String(t)));
  }
  svg.appendChild(el("text", { x: 540, y: 296, "text-anchor": "end", "font-size": 10, fill: css("--text-muted") }, "decode step"));
  const g = el("g", { "clip-path": "url(#hero-clip)" }); svg.appendChild(g);
  const w = HX(t0 + 1) - HX(t0);
  for (let t = t0; t <= t1; t++) {
    if (tl.sel[t]) g.appendChild(el("rect", { x: HX(t) - 1.5, y: 24, width: 3, height: 18, fill: css("--accent-deep") }));
    if (tl.lru.res[t]) g.appendChild(el("rect", { x: HX(t) - w / 2, y: 76, width: w + 0.5, height: 18, fill: css("--accent") }));
    if (tl.st.res[t]) g.appendChild(el("rect", { x: HX(t) - w / 2, y: 128, width: w + 0.5, height: 18, fill: css("--gold") }));
  }
  // eviction cross and miss burst on LRU row
  const xe = HX(tEv), xm = HX(tMiss);
  const cross = el("g", { id: "h-cross" });
  cross.appendChild(el("path", { d: `M${xe - 7},${78} L${xe + 7},${92} M${xe + 7},${78} L${xe - 7},${92}`, stroke: css("--gold"), "stroke-width": 3 }));
  g.appendChild(cross);
  g.appendChild(el("path", { d: `M${xe},${100} C${xe + 20},${116} ${xm - 20},${116} ${xm},${100}`, fill: "none", stroke: css("--gold"), "stroke-dasharray": "4 3", "stroke-width": 1.5 }));
  g.appendChild(el("circle", { cx: xm, cy: 85, r: 11, fill: "none", stroke: css("--gold"), "stroke-width": 2.5 }));
  g.appendChild(el("text", { x: xm + 14, y: 72, "font-size": 11, "font-weight": 700, fill: css("--gold") }, "MISS"));
  g.appendChild(el("text", { x: xe, y: 70, "text-anchor": "middle", "font-size": 10.5, fill: css("--text-primary") }, `evict @${tEv}`));
  g.appendChild(el("text", { x: xm, y: 160, "text-anchor": "middle", "font-size": 10.5, fill: css("--text-primary") }, `hit @${tMiss}`));
  // z / EMA mini chart (y 172..262)
  const zy = (v) => 262 - (Math.max(-0.4, Math.min(1.05, v)) + 0.4) / 1.45 * 90;
  g.appendChild(el("line", { x1: 70, x2: 540, y1: zy(0), y2: zy(0), stroke: css("--text-muted"), "stroke-dasharray": "3 3" }));
  g.appendChild(el("text", { x: 540, y: zy(0) - 3, "text-anchor": "end", "font-size": 9.5, fill: css("--text-muted") }, "K-th picked page (z = 0)"));
  const path = (arr, col, wd) => {
    let d = "", pen = false;
    for (let t = t0; t <= t1; t++) {
      const v = arr[t];
      if (isFinite(v)) { d += (pen ? "L" : "M") + HX(t).toFixed(1) + "," + zy(v).toFixed(1); pen = true; } else pen = false;
    }
    g.appendChild(el("path", { d, fill: "none", stroke: col, "stroke-width": wd }));
  };
  path(tl.z, css("--accent"), 1.3);
  path(tl.st.val, css("--gold"), 2.4);
  svg.appendChild(el("line", { id: "hero-cursor", x1: 70, x2: 70, y1: 18, y2: 270, stroke: css("--gold"), "stroke-width": 1.5 }));
  svg.appendChild(el("text", { x: 70, y: 13, "font-size": 10.5, fill: css("--text-secondary") }, `page 1071 · last picked before eviction @${lastUse}`));
}
function updateHero() {
  if (!hero.ready) return;
  const { t0, t1, tEv, tMiss, lastUse, stV, tl } = hero.d;
  const t = Math.round(hero.t);
  const x = HX(Math.min(t1, hero.t));
  $("#hero-cliprect").setAttribute("width", x + 4);
  const cur = $("#hero-cursor"); cur.setAttribute("x1", x); cur.setAttribute("x2", x);
  let cap;
  const ema = tl.st.val[Math.min(t, t1)];
  if (t < tEv) cap = `Step ${t}: page 1071 was last picked at step ${lastUse}. LRU only sees that it is getting old; STEER sees its score staying near the selection line (EMA ${isFinite(ema) ? ema.toFixed(2) : "—"}).`;
  else if (t < tMiss) cap = `Step ${tEv}: the cache is full. LRU evicts page 1071 (oldest last pick). STEER evicts ${stV.length ? "page " + stV.join(", ") : "another page"} instead — a lower EMA.`;
  else cap = `Step ${tMiss}: the selector picks page 1071 again → LRU misses and reloads it; STEER still holds it (hit). Real Qwen3-0.6B dev trace, exact replay.`;
  const capEl = $("#hero-cap");
  if (capEl.textContent !== cap) capEl.textContent = cap;
}
function loopHero() {
  cancelAnimationFrame(hero.raf);
  hero.last = performance.now();
  const span = hero.d.t1 - hero.d.t0;
  const tick = (now) => {
    if (!hero.playing) return;
    const dt = (now - hero.last) / 1000; hero.last = now;
    hero.t += dt * span / 6.5;
    if (hero.t > hero.d.t1 + span * 0.25) hero.t = hero.d.t0;   // hold at the end, then loop (about 8 s)
    updateHero();
    hero.raf = requestAnimationFrame(tick);
  };
  hero.raf = requestAnimationFrame(tick);
}

// ================================================================== TWO VIEWS
const tv = { m: "06b", li: 0, orig: 0, B: 96, t: 0, playing: false, speed: 10, sel: false, follow: null, runs: null,
             acc: 0, raf: 0, last: 0, story: null, tl: null };
function tvCompute() {
  const tr = DATA[tv.m].hero, li = tv.li;
  const a = alphaFor(tv.m, tv.B);
  const t0 = performance.now();
  tv.runs = {
    lru: SIM.simulateLayer(tr, li, tv.B, "lru", { events: true }),
    st: SIM.simulateLayer(tr, li, tv.B, "ema", { alpha: a, events: true }),
    sel: SIM.simulateLayer(tr, li, tv.B, "ema_sel", { alpha: MODELS[tv.m].alphaSel, events: true }),
    bel: SIM.simulateLayer(tr, li, tv.B, "belady", {}),
  };
  tv.ms = performance.now() - t0;
  $("#tv-alpha").textContent = String(a);
  $("#tv-alpha-note").textContent = tv.B === 96 || tv.B === 128
    ? " (frozen for this budget on dev documents)."
    : ` (frozen at B = 96 on dev documents; no frozen value exists for B = ${tv.B}).`;
  tvFollowCompute();
  tvDrawCum();
}
function tvFollowCompute() {
  const tr = DATA[tv.m].hero;
  if (!tv.follow || tv.follow.li !== tv.li) {
    tv.follow = null;
    const story = findStory(tr, tv.li, tv.runs.lru, tv.runs.st);
    if (tv.m === "06b" && tv.orig === 0) tv.follow = { li: tv.li, c: SIM.compactId(tr, tv.li, 1071) };
    else if (story) tv.follow = { li: tv.li, c: story.c };
    else tv.follow = { li: tv.li, c: 0 };
  }
  const c = tv.follow.c;
  // policy timelines must not use the key "sel": that is the per-step selection mask (picked ticks)
  tv.tl = pageTimeline(tr, tv.li, c, { lru: tv.runs.lru, st: tv.runs.st, selectedOnly: tv.sel ? tv.runs.sel : null });
  $("#fp-title").textContent = `layer ${tv.orig} · page ${SIM.origId(tr, tv.li, c)}`;
}
function tvRightRun() { return tv.sel ? tv.runs.sel : tv.runs.st; }
function drawGrid(cv, run, mode) {
  const { ctx, w, h } = fitCanvas(cv);
  const B = run.B, T = run.T, ev = run.events, WIN = 48;
  const t = tv.t, start = Math.max(0, t - WIN + 1);
  const cw = w / WIN, ch = h / B;
  ctx.fillStyle = css("--slot-empty"); ctx.fillRect(0, 0, w, h);
  const resC = css("--slot-res"), dotC = mode === "lru" ? css("--accent-deep") : css("--text-primary"), glow = css("--glow");
  const fc = tv.follow ? tv.follow.c : -1;
  for (let tt = start; tt <= t; tt++) {
    const x = (tt - start) * cw;
    for (let s = 0; s < B; s++) {
      const i = tt * B + s, p = ev.slotPage[i];
      if (p < 0) continue;
      const y = s * ch;
      if (mode === "lru") ctx.fillStyle = resC;
      else ctx.fillStyle = heat(emaU(ev.slotValue[i]));
      ctx.fillRect(x + 0.25, y + 0.15, cw - 0.5, Math.max(0.6, ch - 0.3));
      const st = ev.slotState[i];
      if (st === 1 || st === 2) {
        ctx.fillStyle = dotC;
        const r = Math.max(0.8, Math.min(cw, ch) * 0.32);
        ctx.beginPath(); ctx.arc(x + cw / 2, y + ch / 2, r, 0, 6.2832); ctx.fill();
        if (st === 2) { ctx.strokeStyle = glow; ctx.lineWidth = Math.max(1, Math.min(2, ch * 0.3)); ctx.strokeRect(x + 0.8, y + 0.4, cw - 1.6, Math.max(0.6, ch - 0.8)); }
      }
      if (p === fc) { ctx.strokeStyle = css("--gold"); ctx.lineWidth = 1; ctx.strokeRect(x + 0.5, y + 0.2, cw - 1, Math.max(0.6, ch - 0.4)); }
    }
  }
  // evictions and regret lines
  const gold = css("--gold"), mute = css("--text-muted");
  for (let tt = start; tt <= t; tt++) {
    const vs = ev.victimSlots[tt], rg = ev.regret[tt], nx = ev.victimNext[tt], vic = run.victims[tt];
    for (let i = 0; i < vs.length; i++) {
      const x = (tt - start) * cw + cw / 2, y = vs[i] * ch + ch / 2;
      const sz = Math.max(2.5, Math.min(cw, Math.max(ch, 5)) * 0.42);
      ctx.strokeStyle = rg[i] ? gold : mute; ctx.lineWidth = rg[i] ? 2 : 1.2;
      ctx.beginPath(); ctx.moveTo(x - sz, y - sz); ctx.lineTo(x + sz, y + sz); ctx.moveTo(x + sz, y - sz); ctx.lineTo(x - sz, y + sz); ctx.stroke();
      if (rg[i] && nx[i] >= 0 && nx[i] <= t) {
        const s2 = residentSlot(run, nx[i], vic[i]);
        if (s2 >= 0) {
          const x2 = (nx[i] - start) * cw + cw / 2, y2 = s2 * ch + ch / 2;
          ctx.setLineDash([3, 3]); ctx.lineWidth = 1; ctx.strokeStyle = gold;
          ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x2, y2); ctx.stroke(); ctx.setLineDash([]);
          ctx.beginPath(); ctx.arc(x2, y2, Math.max(3, Math.min(cw, ch * 1.5) * 0.5), 0, 6.2832); ctx.stroke();
        }
      }
    }
  }
  // current column
  ctx.strokeStyle = css("--gold"); ctx.lineWidth = 1.5;
  ctx.strokeRect((t - start) * cw + 0.75, 0.75, cw - 1.5, h - 1.5);
  cv._geom = { start, cw, ch, B };
}
function chartFrame(svg, W, H, pad, xr, yr, xt, yt, xlab, ylab) {
  clear(svg);
  const sx = (x) => pad.l + (x - xr[0]) / (xr[1] - xr[0]) * (W - pad.l - pad.r);
  const sy = (y) => H - pad.b - (y - yr[0]) / (yr[1] - yr[0]) * (H - pad.t - pad.b);
  for (const y of yt) {
    svg.appendChild(el("line", { x1: pad.l, x2: W - pad.r, y1: sy(y.v), y2: sy(y.v), class: "grid" + (y.zero ? " zero" : "") }));
    svg.appendChild(el("text", { x: pad.l - 4, y: sy(y.v) + 3.5, "text-anchor": "end" }, y.t));
  }
  for (const x of xt) {
    svg.appendChild(el("text", { x: sx(x.v), y: H - pad.b + 13, "text-anchor": "middle" }, x.t));
  }
  // axis title on its own line below the tick labels (callers reserve pad.b >= 32), so it never collides with them
  if (xlab) svg.appendChild(el("text", { x: W - pad.r, y: H - pad.b + 28, "text-anchor": "end" }, xlab));
  if (ylab) svg.appendChild(el("text", { x: pad.l, y: pad.t - 6 }, ylab));
  return { sx, sy };
}
function polyline(svg, xs, ys, attrs) {
  let d = "";
  for (let i = 0; i < xs.length; i++) if (isFinite(ys[i])) d += (d ? "L" : "M") + xs[i].toFixed(1) + "," + ys[i].toFixed(1);
  const p = el("path", Object.assign({ d, fill: "none" }, attrs));
  svg.appendChild(p);
  return p;
}
function niceMax(v) { if (v <= 0) return 1; const e = Math.pow(10, Math.floor(Math.log10(v))); for (const m of [1, 2, 2.5, 5, 10]) if (m * e >= v) return m * e; return 10 * e; }
function tvDrawCum() {
  const svg = $("#tv-cum"), W = 520, H = 210, pad = { l: 48, r: 98, t: 20, b: 32 };
  const T = DATA[tv.m].hero.T;
  const R = tv.runs;
  const series = [["LRU", R.lru.events.cumRepeatMisses, css("--accent"), 2, ""],
                  ["STEER", R.st.events.cumRepeatMisses, css("--gold"), 2.4, ""]];
  if (tv.sel) series.push(["Selected-only", R.sel.events.cumRepeatMisses, css("--sel"), 2, "2 2"]);
  const bc = new Int32Array(T); let s = 0; for (let t = 0; t < T; t++) { s += R.bel.stepRepeatMisses[t]; bc[t] = s; }
  series.push(["Bélády", bc, css("--bel"), 1.6, "5 3"]);
  const ymax = Math.max(4, niceMax(Math.max(...series.map((x) => x[1][T - 1]))));   // >= 4: integer ticks never repeat
  const yt = [0, 0.25, 0.5, 0.75, 1].map((f) => ({ v: f * ymax, t: fmt(Math.round(f * ymax)), zero: f === 0 }));
  const xt = [0, 200, 400, 600, 800].filter((x) => x < T).map((x) => ({ v: x, t: String(x) }));
  const { sx, sy } = chartFrame(svg, W, H, pad, [0, T - 1], [0, ymax], xt, yt, "decode step", "repeat misses");
  const stride = Math.max(1, Math.floor(T / 300));
  for (const [nm, arr, col, wd, dash] of series) {
    const xs = [], ys = [];
    for (let t = 0; t < T; t += stride) { xs.push(sx(t)); ys.push(sy(arr[t])); }
    xs.push(sx(T - 1)); ys.push(sy(arr[T - 1]));
    polyline(svg, xs, ys, { stroke: col, "stroke-width": wd, "stroke-dasharray": dash });
  }
  // end labels, pushed apart (>= 13 units) so close totals never overlap
  // (stacked downwards, then shifted up as a block if the stack would run below the x axis)
  const labs = series.slice().sort((p, q) => sy(p[1][T - 1]) - sy(q[1][T - 1])).map((x) => [x, sy(x[1][T - 1])]);
  for (let k = 1; k < labs.length; k++) labs[k][1] = Math.max(labs[k][1], labs[k - 1][1] + 13);
  const over = labs.length ? Math.max(0, labs[labs.length - 1][1] - (H - pad.b)) : 0;
  for (const [[nm, arr, col], y] of labs) {
    const short = nm === "Selected-only" ? "Sel.-only" : nm;
    svg.appendChild(el("text", { x: W - pad.r + 4, y: y - over + 3.5, fill: col }, `${short} ${fmt(arr[T - 1])}`));
  }
  tv.cumCursor = el("line", { class: "cursor", y1: pad.t, y2: H - pad.b, x1: sx(0), x2: sx(0) });
  svg.appendChild(tv.cumCursor);
  tv.cumSx = sx;
  const lg = $("#tv-cum-legend");
  const lr = R.lru.repeatMisses, red = (r) => lr > 0 ? pct((lr - r) / lr) : "—";
  lg.textContent = `whole slice, B = ${tv.B}: STEER ${red(R.st.repeatMisses)} vs LRU · Bélády ${red(R.bel.repeatMisses)}` +
    (tv.sel ? ` · Selected-only ${red(R.sel.repeatMisses)}` : "") + ` · replayed in ${tv.ms.toFixed(0)} ms`;
}
function tvDrawFollow() {
  const svg = $("#tv-follow"), W = 520, H = 210, pad = { l: 46, r: 10, t: 20, b: 54 };
  const T = DATA[tv.m].hero.T, tl = tv.tl;
  const a = Math.max(0, Math.min(T - 161, tv.t - 100)), b = Math.min(T - 1, a + 160);
  const yr = [-0.5, 1.05];
  const xt = []; for (let x = Math.ceil(a / 20) * 20; x <= b; x += 20) xt.push({ v: x, t: String(x) });
  const { sx, sy } = chartFrame(svg, W, H, pad, [a, b], yr, xt, [{ v: -0.5, t: "−0.5" }, { v: 0, t: "0", zero: true }, { v: 0.5, t: "0.5" }, { v: 1, t: "1" }], "", "z / EMA (clipped below −0.5)");
  const clampY = (v) => sy(Math.max(yr[0], Math.min(yr[1], v)));
  const xs = [], zs = [], es = [];
  for (let t = a; t <= b; t++) { xs.push(sx(t)); zs.push(isFinite(tl.z[t]) ? clampY(tl.z[t]) : NaN); es.push(isFinite(tl.st.val[t]) ? clampY(tl.st.val[t]) : NaN); }
  polyline(svg, xs, zs, { stroke: css("--accent"), "stroke-width": 1.2 });
  // break EMA path where not resident
  let seg = [[], []];
  const flush = () => { if (seg[0].length) polyline(svg, seg[0], seg[1], { stroke: css("--gold"), "stroke-width": 2.2 }); seg = [[], []]; };
  for (let i = 0; i < xs.length; i++) { if (isFinite(es[i])) { seg[0].push(xs[i]); seg[1].push(es[i]); } else flush(); }
  flush();
  if (tv.sel && tl.selectedOnly && tl.selectedOnly.val) {
    const ss = []; for (let t = a; t <= b; t++) ss.push(isFinite(tl.selectedOnly.val[t]) ? clampY(tl.selectedOnly.val[t]) : NaN);
    polyline(svg, xs, ss, { stroke: css("--sel"), "stroke-width": 1.6, "stroke-dasharray": "2 2" });
  }
  const yb = H - pad.b;
  const bw = Math.max(1, sx(a + 1) - sx(a));
  const rowsY = { pick: yb + 21, lru: yb + 32, st: yb + 44 };   // 12-unit rows: labels (font 9) do not touch
  svg.appendChild(el("text", { x: pad.l - 4, y: rowsY.pick + 3.5, "text-anchor": "end", "font-size": 9 }, "pick"));
  svg.appendChild(el("text", { x: pad.l - 4, y: rowsY.lru + 4, "text-anchor": "end", "font-size": 9 }, "LRU"));
  svg.appendChild(el("text", { x: pad.l - 4, y: rowsY.st + 4, "text-anchor": "end", "font-size": 9 }, "STEER"));
  for (let t = a; t <= b; t++) {
    const x = sx(t);
    if (tl.sel[t]) svg.appendChild(el("rect", { x: x - 0.75, y: rowsY.pick - 4, width: 1.5, height: 8, fill: css("--accent-deep") }));
    if (tl.lru.res[t]) svg.appendChild(el("rect", { x: x - bw / 2, y: rowsY.lru, width: bw + 0.3, height: 5, fill: css("--accent") }));
    if (tl.st.res[t]) svg.appendChild(el("rect", { x: x - bw / 2, y: rowsY.st, width: bw + 0.3, height: 5, fill: css("--gold") }));
    if (tl.lru.ev[t]) svg.appendChild(el("text", { x, y: rowsY.lru + 5, "text-anchor": "middle", "font-size": 9, fill: css("--gold") }, "✕"));
    if (tl.st.ev[t]) svg.appendChild(el("text", { x, y: rowsY.st + 5, "text-anchor": "middle", "font-size": 9, fill: css("--gold") }, "✕"));
  }
  svg.appendChild(el("line", { class: "cursor", x1: sx(tv.t), x2: sx(tv.t), y1: pad.t, y2: H - 3 }));
}
function tvRender() {
  if (!tv.runs) return;
  const t = tv.t;
  drawGrid($("#cv-lru"), tv.runs.lru, "lru");
  drawGrid($("#cv-steer"), tvRightRun(), "ema");
  const L = tv.runs.lru.events, R = tvRightRun().events;
  $("#c-lru-rm").textContent = fmt(L.cumRepeatMisses[t]); $("#c-lru-rg").textContent = fmt(L.cumRegret[t]);
  $("#c-st-rm").textContent = fmt(R.cumRepeatMisses[t]); $("#c-st-rg").textContent = fmt(R.cumRegret[t]);
  $("#tv-t").value = t; $("#tv-tlabel").textContent = `step ${t} / ${DATA[tv.m].hero.T}`;
  if (tv.cumCursor) { const x = tv.cumSx(t); tv.cumCursor.setAttribute("x1", x); tv.cumCursor.setAttribute("x2", x); }
  tvDrawFollow();
}
function tvSetPlaying(p) {
  tv.playing = p; const b = $("#tv-play"); b.textContent = p ? "⏸" : "▶"; b.setAttribute("aria-label", p ? "Pause" : "Play");
  cancelAnimationFrame(tv.raf);
  if (!p) return;
  tv.last = performance.now(); tv.acc = 0;
  const tick = (now) => {
    if (!tv.playing) return;
    tv.acc += (now - tv.last) / 1000 * tv.speed; tv.last = now;
    if (tv.acc >= 1) {
      const n = Math.floor(tv.acc); tv.acc -= n;
      tv.t = Math.min(DATA[tv.m].hero.T - 1, tv.t + n);
      tvRender();
      if (tv.t >= DATA[tv.m].hero.T - 1) { tvSetPlaying(false); return; }
    }
    tv.raf = requestAnimationFrame(tick);
  };
  tv.raf = requestAnimationFrame(tick);
}
function tvSetLayer(orig) {
  const tr = DATA[tv.m].hero;
  tv.orig = orig; tv.li = layerIdx(tr, orig); tv.follow = null;
  tvCompute();
  const story = findStory(tr, tv.li, tv.runs.lru, tv.runs.st);
  if (tv.m === "06b" && orig === 0) tv.t = Math.max(0, hero.d ? hero.d.t0 : 110);
  else if (story) tv.t = Math.max(0, story.t - 20);
  tvRender();
}
function tvInit() {
  const m = tv.m, hl = MODELS[m].hero;
  segment($("#tv-budget"), BUDGETS_TV, tv.B, (v) => { tv.B = v; tvCompute(); tvRender(); });
  segment($("#tv-layer"), hl, hl[0], (v) => tvSetLayer(v), (v) => `L${v} · ${HERO_ROLE[hl.indexOf(v)]}`);
  $("#tv-t").max = DATA[m].hero.T - 1;
  $("#sel-alpha").textContent = String(MODELS[m].alphaSel);
  tvSetLayer(hl[0]);
}
function tvBind() {
  $("#tv-play").addEventListener("click", () => { if (tv.t >= DATA[tv.m].hero.T - 1) tv.t = 0; tvSetPlaying(!tv.playing); });
  $("#tv-back").addEventListener("click", () => { tvSetPlaying(false); tv.t = Math.max(0, tv.t - 1); tvRender(); });
  $("#tv-fwd").addEventListener("click", () => { tvSetPlaying(false); tv.t = Math.min(DATA[tv.m].hero.T - 1, tv.t + 1); tvRender(); });
  $("#tv-speed").addEventListener("change", (e) => { tv.speed = Number(e.target.value); });
  $("#tv-t").addEventListener("input", (e) => { tv.t = Number(e.target.value); tvRender(); });
  $("#tv-sel").addEventListener("change", (e) => {
    tv.sel = e.target.checked;
    $("#sel-note").hidden = !tv.sel;
    $("#right-title").textContent = tv.sel ? "Selected-only lens" : "STEER lens";
    $("#right-sub").textContent = tv.sel ? "— same EMA, refreshed only on picked pages (stale otherwise)" : "— EMA of the selector score, every resident page";
    $("#sw-right").className = "sw " + (tv.sel ? "sel" : "steer");
    tvFollowCompute(); tvDrawCum(); tvRender();
  });
  for (const id of ["#cv-lru", "#cv-steer"]) {
    $(id).addEventListener("click", (ev) => {
      const cv = ev.currentTarget, g = cv._geom; if (!g) return;
      const r = cv.getBoundingClientRect();
      const col = Math.floor((ev.clientX - r.left) / g.cw), s = Math.floor((ev.clientY - r.top) / g.ch);
      const tt = Math.min(tv.t, g.start + col);
      const run = id === "#cv-lru" ? tv.runs.lru : tvRightRun();
      const p = run.events.slotPage[tt * g.B + s];
      if (p >= 0) { tv.follow = { li: tv.li, c: p }; tvFollowCompute(); tvRender(); }
    });
  }
  $("#panel-views").addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.key === " ") { e.preventDefault(); $("#tv-play").click(); }
    else if (e.key === "ArrowRight") { e.preventDefault(); $("#tv-fwd").click(); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); $("#tv-back").click(); }
  });
}

// ================================================================== SLOT MARKET
const sm = { B: 96, beta: 0.5, t: 0, playing: false, raf: 0, ready: false };
function smCompute() {
  const tr = DATA[tv.m].win, B = sm.B, L = tr.L, T = tr.T;
  const t0 = performance.now();
  const pool = SIM.simulatePool(tr, B, "ema", { alpha: 0.5, beta: sm.beta });
  const bel = SIM.simulatePool(tr, B, "belady", {});
  const aU = alphaFor(tv.m, B);
  const uni = SIM.uniformTotals(tr, B, "ema", { alpha: aU });
  // compulsory misses per step (first pick of each kept page in the window), identical for every policy
  const comp = new Int32Array(T);
  for (let g = 0; g < tr.firstStep.length; g++) comp[tr.firstStep[g]]++;
  const cc = new Int32Array(T); let s = 0; for (let t = 0; t < T; t++) { s += comp[t]; cc[t] = s; }
  const rep = (cum) => { const o = new Int32Array(T); for (let t = 0; t < T; t++) o[t] = cum[t] - cc[t]; return o; };
  let smax = B, mmax = 1e-9;
  for (let i = 0; i < pool.slots.length; i++) { if (pool.slots[i] > smax) smax = pool.slots[i]; if (pool.mLayer[i] > mmax) mmax = pool.mLayer[i]; }
  sm.res = { pool, bel, uni, aU, cum: { uni: rep(uni.cumMisses), pool: rep(pool.cumMisses), bel: rep(bel.cumMisses) }, smax, mmax, L, T, ms: performance.now() - t0 };
  smDrawCum();
  smSettle();
}
function smDrawBars() {
  const cv = $("#cv-market"); const { ctx, w, h } = fitCanvas(cv);
  const { pool, smax, mmax, L, T } = sm.res, B = sm.B, t = sm.t;
  ctx.clearRect(0, 0, w, h);
  const padB = 22, padT = 18, padL = 34;
  const bw = (w - padL - 6) / L, sy = (v) => h - padB - v / smax * (h - padB - padT);
  ctx.font = "10px " + css("--font-sans");
  ctx.fillStyle = css("--text-muted"); ctx.strokeStyle = css("--grid"); ctx.lineWidth = 1;
  const step = smax > 300 ? 100 : 50;
  for (let v = 0; v <= smax; v += step) { ctx.beginPath(); ctx.moveTo(padL, sy(v)); ctx.lineTo(w - 4, sy(v)); ctx.stroke(); ctx.fillText(String(v), 4, sy(v) + 3); }
  for (let l = 0; l < L; l++) {
    const x = padL + l * bw;
    const v = pool.slots[t * L + l], m = pool.mLayer[t * L + l];
    ctx.fillStyle = heat(Math.sqrt(m / mmax));
    ctx.fillRect(x + 1.5, sy(v), bw - 3, h - padB - sy(v));
    if (t >= 8) {
      const d = v - pool.slots[(t - 8) * L + l];
      if (d !== 0) { ctx.fillStyle = d > 0 ? css("--gold") : css("--accent"); ctx.fillText(d > 0 ? "▲" : "▼", x + bw / 2 - 4, sy(v) - 3); }
    }
    ctx.fillStyle = css("--text-muted");
    if (L <= 28 || l % 2 === 0) ctx.fillText(String(DATA[tv.m].win.layers[l]), x + bw / 2 - 5, h - 8);
  }
  ctx.setLineDash([4, 3]); ctx.strokeStyle = css("--text-muted"); ctx.beginPath(); ctx.moveTo(padL, sy(B)); ctx.lineTo(w - 4, sy(B)); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = css("--text-secondary"); ctx.fillText(`uniform B = ${B}`, padL + 2, sy(B) - 4);
  ctx.fillText("slots held per layer (layer id below)", padL + 120, 11);
  let sum = 0; for (let l = 0; l < L; l++) sum += pool.slots[t * L + l];
  const total = L * B;
  $("#sm-fill").style.width = (100 * sum / total).toFixed(1) + "%";
  $("#sm-sum").textContent = `Σ slots = L × B = ${L} × ${B} = ${fmt(total)} · held now ${fmt(sum)}${sum < total ? " (cold cache filling)" : ""}`;
  $("#sm-t").value = t; $("#sm-tlabel").textContent = `step ${t + 1} / ${T}`;
  if (sm.cursor) { const x = sm.sx(t); sm.cursor.setAttribute("x1", x); sm.cursor.setAttribute("x2", x); }
}
function smDrawCum() {
  const svg = $("#sm-cum"), W = 420, H = 230, pad = { l: 44, r: 92, t: 20, b: 32 };
  const { cum, T } = sm.res;
  const ymax = Math.max(2, niceMax(Math.max(cum.uni[T - 1], cum.pool[T - 1], cum.bel[T - 1], 1)));   // ticks 0 / ½ / 1 stay distinct
  const yt = [0, 0.5, 1].map((f) => ({ v: f * ymax, t: fmt(Math.round(f * ymax)), zero: f === 0 }));
  const { sx, sy } = chartFrame(svg, W, H, pad, [0, T - 1], [0, ymax], [0, 32, 64, 96, 127].map((x) => ({ v: x, t: String(x + 1) })), yt, "window step", "repeat misses");
  const lines = [["Uniform STEER", cum.uni, css("--gold"), 2.2, ""], ["Live pool-z", cum.pool, css("--accent-deep"), 2.6, ""], ["Global Bélády", cum.bel, css("--bel"), 1.6, "5 3"]];
  let lastY = -99;
  const ends = lines.map((l) => [l, sy(l[1][T - 1])]).sort((a, b) => a[1] - b[1]);
  for (const [nm, arr, col, wd, dash] of lines) {
    const xs = [], ys = []; for (let t = 0; t < T; t++) { xs.push(sx(t)); ys.push(sy(arr[t])); }
    polyline(svg, xs, ys, { stroke: col, "stroke-width": wd, "stroke-dasharray": dash });
  }
  for (const e of ends) { e[1] = Math.max(e[1], lastY + 14); lastY = e[1]; }
  const over = Math.max(0, lastY - (H - pad.b));   // keep the stack above the x axis
  for (const [[nm, arr, col], y] of ends) {
    svg.appendChild(el("text", { x: W - pad.r + 4, y: y - over + 3.5, fill: col }, `${nm.split(" ").pop()} ${fmt(arr[T - 1])}`));
  }
  sm.cursor = el("line", { class: "cursor", x1: sx(0), x2: sx(0), y1: pad.t, y2: H - pad.b }); svg.appendChild(sm.cursor);
  sm.sx = sx;
}
function smSettle() {
  const { cum, T, aU, ms } = sm.res, m = tv.m, B = sm.B;
  const u = cum.uni[T - 1], p = cum.pool[T - 1], b = cum.bel[T - 1];
  $("#st-window").textContent = `repeat misses: uniform STEER (α ${aU}) ${fmt(u)} → live pool-z (β ${sm.beta}) ${fmt(p)}` +
    (u > 0 ? ` (${pct((p - u) / u)})` : "") + `; global Bélády ${fmt(b)}. Replayed in ${ms.toFixed(0)} ms.`;
  const g = G[MODELS[m].key], fz = frozen(m, B);
  const cfg = fz.p4.config, ua = fz.ema_alpha;
  const fp = g.full_pool[cfg] && g.full_pool[cfg][String(B)];
  const fu = g.full_curves["ema:" + ua] && g.full_curves["ema:" + ua][String(B)];
  const fb = g.full_pool.pool_belady && g.full_pool.pool_belady[String(B)];
  if (fp && fu) {
    $("#st-doc").textContent = `whole document (${DATA[m].hero.T} steps, ${MODELS[m].L} layers, B = ${B}): uniform STEER (α ${ua}) ${fmt(fu.repeat_misses)} → frozen P4 (β ${fz.p4.beta}) ${fmt(fp.repeat_misses)} repeat misses (${pct((fp.repeat_misses - fu.repeat_misses) / fu.repeat_misses)})` +
      (fb ? `; global Bélády ${fmt(fb.repeat_misses)}` : "") + ". Source: examples/golden.json, checked by reproduce.py.";
  } else $("#st-doc").textContent = "no golden whole-document pool run for this budget";
  $("#sm-frozen-beta").textContent = String(fz.p4.beta);
}
function smSetPlaying(p) {
  sm.playing = p; const b = $("#sm-play"); b.textContent = p ? "⏸" : "▶"; b.setAttribute("aria-label", p ? "Pause" : "Play");
  cancelAnimationFrame(sm.raf);
  if (!p) return;
  let last = performance.now(), acc = 0;
  const tick = (now) => {
    if (!sm.playing) return;
    acc += (now - last) / 1000 * 12; last = now;
    if (acc >= 1) { const n = Math.floor(acc); acc -= n; sm.t = Math.min(sm.res.T - 1, sm.t + n); smDrawBars(); if (sm.t >= sm.res.T - 1) { smSetPlaying(false); $("#sm-settle").classList.add("done"); return; } }
    sm.raf = requestAnimationFrame(tick);
  };
  sm.raf = requestAnimationFrame(tick);
}
function smInit() {
  const fzB = () => frozen(tv.m, sm.B).p4.beta;
  const betas = () => segment($("#sm-beta"), [0, 0.5, 2.0], sm.beta, (v) => { sm.beta = v; smCompute(); smDrawBars(); }, (v) => (v === 2 ? "2.0" : String(v)), (v) => (v === fzB() ? "frozen" : ""));
  segment($("#sm-budget"), [96, 128], sm.B, (v) => { sm.B = v; betas(); smCompute(); smDrawBars(); });
  betas();
  $("#sm-t").max = DATA[tv.m].win.T - 1;
  sm.t = DATA[tv.m].win.T - 1;
  smCompute(); smDrawBars();
  sm.ready = true;
}
function smBind() {
  $("#sm-play").addEventListener("click", () => { if (sm.t >= sm.res.T - 1) sm.t = 0; smSetPlaying(!sm.playing); });
  $("#sm-reset").addEventListener("click", () => { smSetPlaying(false); sm.t = 0; smDrawBars(); });
  $("#sm-t").addEventListener("input", (e) => { sm.t = Number(e.target.value); smDrawBars(); });
}

// ================================================================== BUDGET SWEEP
const bs = { orig: 0, bi: 4, cache: {}, token: 0 };
async function bsCompute() {
  const m = tv.m, tr = DATA[m].hero, li = layerIdx(tr, bs.orig), key = m + ":" + bs.orig;
  if (!bs.cache[key]) {
    const tok = ++bs.token, res = [];
    $("#bs-table").textContent = "replaying…";
    for (const B of BUDGETS_SWEEP) {
      res.push({ B, lru: SIM.simulateLayer(tr, li, B, "lru"), st: SIM.simulateLayer(tr, li, B, "ema", { alpha: alphaFor(m, B) }),
                 sel: SIM.simulateLayer(tr, li, B, "ema_sel", { alpha: MODELS[m].alphaSel }), bel: SIM.simulateLayer(tr, li, B, "belady") });
      await nextFrame();
      if (tok !== bs.token) return;
    }
    bs.cache[key] = res;
  }
  bsDraw();
}
function bsDraw() {
  const res = bs.cache[tv.m + ":" + bs.orig]; if (!res) return;
  const xs = BUDGETS_SWEEP, X = [56, 264];
  const ticks = [64, 96, 128, 192, 256].map((v) => ({ v, t: String(v) }));
  const pols = [["lru", "LRU", css("--accent"), ""], ["st", "STEER", css("--gold"), ""], ["sel", "Selected-only", css("--sel"), "2 2"], ["bel", "Bélády", css("--bel"), "5 3"]];
  // reduction
  const red = (r, p) => (r.lru.repeatMisses > 0 ? (r.lru.repeatMisses - r[p].repeatMisses) / r.lru.repeatMisses : NaN);
  {
    const svg = $("#bs-red"), W = 520, H = 230, pad = { l: 46, r: 12, t: 20, b: 32 };
    const yr = [-1, 1];
    const { sx, sy } = chartFrame(svg, W, H, pad, X, yr, ticks, [-1, -0.5, 0, 0.5, 1].map((v) => ({ v, t: pct(v, 0), zero: v === 0 })), "budget B (pages / layer)", "repeat-miss reduction vs LRU");
    for (const [p, nm, col, dash] of pols) {
      const ys = res.map((r) => { const v = red(r, p); return isFinite(v) ? sy(Math.max(yr[0], v)) : NaN; });
      polyline(svg, xs.map(sx), ys, { stroke: col, "stroke-width": p === "st" ? 2.6 : 1.8, "stroke-dasharray": dash });
      res.forEach((r, i) => { const v = red(r, p); if (isFinite(v)) svg.appendChild(el("circle", { cx: sx(xs[i]), cy: sy(Math.max(yr[0], v)), r: 2.6, fill: col })); });
    }
    svg.appendChild(el("text", { x: W - pad.r - 4, y: pad.t + 10, "text-anchor": "end", "font-size": 10 }, "values below −100% are clipped"));
    svg.appendChild(el("line", { class: "cursor", x1: sx(xs[bs.bi]), x2: sx(xs[bs.bi]), y1: pad.t, y2: H - pad.b }));
  }
  {
    const svg = $("#bs-rate"), W = 520, H = 230, pad = { l: 46, r: 12, t: 20, b: 32 };
    const ymax = niceMax(Math.max(...res.map((r) => Math.max(r.lru.misses, r.sel.misses) / r.lru.accesses)));
    const { sx, sy } = chartFrame(svg, W, H, pad, X, [0, ymax], ticks, [0, 0.5, 1].map((f) => ({ v: f * ymax, t: pct(f * ymax, 1, false), zero: f === 0 })), "budget B (pages / layer)", "miss rate");
    for (const [p, nm, col, dash] of pols) {
      polyline(svg, xs.map(sx), res.map((r) => sy(r[p].misses / r[p].accesses)), { stroke: col, "stroke-width": p === "st" ? 2.6 : 1.8, "stroke-dasharray": dash });
    }
    svg.appendChild(el("line", { class: "cursor", x1: sx(xs[bs.bi]), x2: sx(xs[bs.bi]), y1: pad.t, y2: H - pad.b }));
  }
  const r = res[bs.bi];
  $("#bs-blabel").textContent = String(r.B);
  const rows = pols.map(([p, nm]) => `<tr><td>${nm}</td><td>${fmt(r[p].misses)}</td><td>${fmt(r[p].repeatMisses)}</td><td>${pct(r[p].misses / r[p].accesses, 2, false)}</td><td>${p === "lru" ? "—" : pct(red(r, p))}</td></tr>`).join("");
  $("#bs-table").innerHTML = `<table class="bs"><thead><tr><th>B = ${r.B} · layer ${bs.orig} · ${MODELS[tv.m].name} dev doc ${MODELS[tv.m].doc}</th><th>misses</th><th>repeat misses</th><th>miss rate</th><th>repeat-miss reduction vs LRU</th></tr></thead><tbody>${rows}</tbody></table>` +
    `<p class="small muted">STEER α = ${alphaFor(tv.m, r.B)}${r.B === 96 || r.B === 128 ? " (frozen for this budget)" : " (frozen B = 96 value)"}; selected-only α = ${MODELS[tv.m].alphaSel}; compulsory misses ${fmt(r.lru.compulsory)} (identical for every policy).</p>`;
}
function bsInit() {
  const hl = MODELS[tv.m].hero;
  if (!hl.includes(bs.orig)) bs.orig = hl[0];
  segment($("#bs-layer"), hl, bs.orig, (v) => { bs.orig = v; bsCompute(); }, (v) => `L${v} · ${HERO_ROLE[hl.indexOf(v)]}`);
  bsCompute();
}
function bsBind() {
  $("#bs-b").addEventListener("input", (e) => { bs.bi = Number(e.target.value); bsDraw(); });
}

// ================================================================== WHEN DOES IT PAY
const pay = { s: 0.114, link: "pcie" };
function payInit() {
  const C = SIDE.calc;
  const prim = C.pcie.filter((p) => p.config === "batch_06b" && p.batch === 32).concat(C.slow);
  const pick = (s) => { pay.s = s; $("#pay-s").value = Math.round(s * 100); payDraw(); };
  const clearSeg = (id) => $$(id + " button").forEach((x) => x.setAttribute("aria-checked", "false"));
  const sP = prim.find((p) => p.link === "pcie").s;
  segment($("#pay-pcie"), ["pcie"], "pcie", () => { clearSeg("#pay-slow"); pick(sP); }, () => "PCIe 4.0 ×16 (measured)");
  const delays = [...new Set(C.slow.map((p) => p.delay))];
  segment($("#pay-slow"), delays, null, (d) => { clearSeg("#pay-pcie"); pick(C.slow.find((p) => p.delay === d).s); }, (d) => String(d));
  pay.prim = prim;
  pay.other = C.pcie.filter((p) => !(p.config === "batch_06b" && p.batch === 32) && p.s >= C.measured_lo && p.s <= C.measured_hi);
  $("#pay-s").addEventListener("input", (e) => {
    pay.s = Number(e.target.value) / 100;
    $$("#pay-link button").forEach((b) => b.setAttribute("aria-checked", "false"));
    payDraw();
  });
  payDraw();
}
function payDraw() {
  const C = SIDE.calc, svg = $("#pay-svg"), W = 560, H = 300, pad = { l: 50, r: 14, t: 20, b: 32 };
  const yr = [-0.06, 0.4], xr = [0, 0.8];
  const { sx, sy } = chartFrame(svg, W, H, pad, xr, yr,
    [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8].map((v) => ({ v, t: Math.round(v * 100) + "%" })),
    [-0.05, 0, 0.1, 0.2, 0.3, 0.4].map((v) => ({ v, t: v === 0 ? "1.00" : pct(v, 0), zero: v === 0 })),
    "LRU transfer share s", "throughput ÷ LRU");
  const lo = C.measured_lo, hi = C.measured_hi;
  const grey = (a, b, label) => {
    svg.appendChild(el("rect", { x: sx(a), y: pad.t, width: sx(b) - sx(a), height: H - pad.t - pad.b, fill: css("--text-muted"), opacity: 0.13 }));
    svg.appendChild(el("text", { x: (sx(a) + sx(b)) / 2, y: pad.t + 14, "text-anchor": "middle", "font-size": 10.5 }, label));
  };
  grey(0, lo, "not measured"); grey(hi, 0.8, "not measured");
  const cols = { ema: css("--gold"), alloc_ema: css("--glow"), belady: css("--bel") };
  for (const pol of ["ema", "alloc_ema", "belady"]) {
    const r = C.r_implied[pol], xs = [], ys = [];
    for (let s = lo; s <= hi + 1e-9; s += 0.01) { xs.push(sx(s)); ys.push(sy(1 / (1 - s * r) - 1)); }
    polyline(svg, xs, ys, { stroke: cols[pol], "stroke-width": 1.2, "stroke-dasharray": "4 3", opacity: 0.8 });
  }
  for (const p of pay.other) svg.appendChild(el("circle", { cx: sx(p.s), cy: sy(Math.max(yr[0], p.r - 1)), r: 2.2, fill: cols[p.policy], opacity: 0.35 }));
  for (const p of pay.prim) {
    if (p.ci) svg.appendChild(el("line", { x1: sx(p.s), x2: sx(p.s), y1: sy(p.ci[0] - 1), y2: sy(p.ci[1] - 1), stroke: cols[p.policy], "stroke-width": 1.5 }));
    const c = el("circle", { cx: sx(p.s), cy: sy(p.r - 1), r: 4.2, fill: cols[p.policy], stroke: css("--bg-card"), "stroke-width": 1.2 });
    const t = el("title", {}, `${p.link === "pcie" ? "PCIe 4.0 ×16" : "simulated slow link " + p.delay + " ns/B"} · ${p.policy} · s ${p.s_disp} · ${p.r_disp} ${p.ci_disp || ""} (${p.r_id})`);
    c.appendChild(t); svg.appendChild(c);
  }
  const s = pay.s, inside = s >= lo - 1e-9 && s <= hi + 1e-9;
  svg.appendChild(el("line", { class: "cursor", x1: sx(s), x2: sx(s), y1: pad.t, y2: H - pad.b }));
  $("#pay-slabel").textContent = Math.round(s * 100) + "%";
  const rd = $("#pay-read");
  if (!inside) { rd.innerHTML = `<span class="nm">s = ${Math.round(s * 100)}%: not measured</span> — the measured range is ${Math.round(lo * 100)}–${Math.round(hi * 100)}%; nothing is extrapolated.`; return; }
  const near = pay.prim.reduce((a, p) => (Math.abs(p.s - s) < Math.abs(a.s - s) ? p : a), pay.prim[0]);
  const at = pay.prim.filter((p) => p.s === near.s);
  const nm = { ema: "STEER", alloc_ema: "Static alloc + STEER", belady: "Bélády" };
  const meas = at.map((p) => `${nm[p.policy]} <b>${p.r_disp}</b> <span class="nm">${p.ci_disp || ""}</span>`).join(" · ");
  const ideal = ["ema", "alloc_ema", "belady"].map((p) => `${nm[p]} ${pct(1 / (1 - s * C.r_implied[p]) - 1)}`).join(" · ");
  rd.innerHTML = `nearest measured point (${near.link === "pcie" ? "PCIe 4.0 ×16, Qwen3-0.6B batch 32" : "simulated slow link " + near.delay + " ns/B"}, s = ${near.s_disp}): ${meas}<br><span class="nm">idealized reference at s = ${Math.round(s * 100)}% (not a prediction):</span> ${ideal}`;
}
function kvInit() {
  const st = { m: "8b", B: "96", batch: 1 };
  const draw = () => {
    const na = st.m === "06b";
    $("#kv-na").hidden = !na; $("#kv-table").hidden = na;
    $$("#kv-table tbody tr").forEach((tr) => { tr.hidden = tr.dataset.b !== st.B; });
    $$("#kv-table td.xb").forEach((td) => { const v = Number(td.dataset.mib) * st.batch; td.textContent = (v < 0 ? "−" : "") + Math.abs(v).toFixed(2); });
    $("#kv-batchlabel").textContent = String(st.batch);
  };
  for (const [id, k] of [["#kv-model", "m"], ["#kv-b", "B"]]) {
    $$(id + " button").forEach((b) => b.addEventListener("click", () => {
      $$(id + " button").forEach((x) => x.setAttribute("aria-checked", String(x === b))); st[k] = b.dataset.v; draw();
    }));
  }
  $("#kv-batch").addEventListener("input", (e) => { st.batch = Number(e.target.value); draw(); });
  draw();
}

// ================================================================== tabs, model switch, theme
let activeTab = "views";
function showTab(name) {
  activeTab = name;
  for (const n of ["views", "market", "sweep"]) {
    $("#tab-" + n).setAttribute("aria-selected", String(n === name));
    $("#panel-" + n).hidden = n !== name;
  }
  if (name !== "views") tvSetPlaying(false);
  if (name !== "market") smSetPlaying(false);
  if (name === "views") tvRender();
  if (name === "market") { if (!sm.ready || sm.model !== tv.m) { sm.model = tv.m; smInit(); } else smDrawBars(); }
  if (name === "sweep") { if (bs.model !== tv.m) { bs.model = tv.m; bsInit(); } else bsDraw(); }
}
async function switchModel(m) {
  if (m === tv.m && tv.runs) return;
  $$(".model-switch button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.model === m)));
  setStatus(m === "8b" ? "loading Qwen3-8B slices (data/8b.js)…" : "");
  try { await loadModel(m); }
  catch (e) {
    setStatus(`Qwen3-8B data could not be loaded: ${e.message}. Keep index.html and the data/ folder together.`);
    $$(".model-switch button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.model === tv.m)));
    return;
  }
  tvSetPlaying(false); smSetPlaying(false);
  tv.m = m; tv.follow = null; sm.ready = false; bs.model = null;
  setStatus("");
  tvInit();
  showTab(activeTab);
}
function initTheme() {
  const root = document.documentElement;
  try { const t = localStorage.getItem("steer-theme"); if (t) root.dataset.theme = t; } catch (e) { /* storage unavailable */ }
  $("#theme-btn").addEventListener("click", () => {
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("steer-theme", root.dataset.theme); } catch (e) { /* ignore */ }
    redrawAll();
  });
}
function redrawAll() {
  HEAT = null;
  if (hero.ready) { drawHeroStatic(); updateHero(); }
  if (tv.runs) { tvDrawCum(); tvRender(); }
  if (sm.ready && activeTab === "market") { smDrawCum(); smDrawBars(); }
  if (activeTab === "sweep") bsDraw();
  payDraw();
}

async function main() {
  initTheme();
  initTips();
  payInit(); kvInit();
  tvBind(); smBind(); bsBind();
  for (const n of ["views", "market", "sweep"]) $("#tab-" + n).addEventListener("click", () => showTab(n));
  $$(".model-switch button").forEach((b) => b.addEventListener("click", () => switchModel(b.dataset.model)));
  $("#panel-views").tabIndex = -1;
  loadClaims();
  try {
    await initHero();
    tvInit();
    showTab("views");
    document.body.dataset.ready = "1";
  } catch (e) {
    console.error(e);
    setStatus("The demo could not start in this browser: " + e.message + " (needs DecompressionStream: Chrome/Edge 80+, Firefox 113+, Safari 16.4+).");
    $("#hero-cap").textContent = "The animation needs a browser with DecompressionStream.";
    document.body.dataset.ready = "error";
  }
  let rt = 0;
  window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(redrawAll, 120); });
  if (window.matchMedia) matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redrawAll);
}
main();
})();

// STEER zero-error replay simulator (browser + Node.js, zero dependencies, pure ES module).
//
// Exact JavaScript port of the Python reference in steer/ (trace.py, policies.py, simulate.py, pool.py):
//
//   single layer  simulate(ranked, scores, B, name)          -> simulateLayer(trace, l, B, policy, opts)
//                 lru | belady | ema (z, mode "all" = STEER) | ema (z, mode "selected" = selected-only ablation)
//   global pool   pool_run(R, S, L*B, kind, alpha, "z", beta) -> simulatePool(trace, B, kind, opts)
//                 lru | belady | ema (z signal, any beta)
//
// Numerical semantics (why the counts match the Python golden bit for bit):
//   * Scores are stored as float16; Python widens them to float32 and the single-layer replay reads them as
//     Python floats (float64). float16 -> float64 is exact, so JS Numbers hold identical values (-0.0 kept).
//   * Single-layer z / EMA arithmetic is float64 in Python; the same operation order is used here.
//   * pool_run's z path is float32 (NumPy 2 / NEP 50, written out with F32(...) in steer/pool.py). Every float32
//     operation is reproduced with Math.fround at the same place: one IEEE float32 +, -, *, / equals
//     fround(the float64 result), because float64 carries more than 2*24+2 mantissa bits.
//   * Eviction picks the n smallest keys; every key ends in a page id (and layer), so keys are unique and the
//     victim set does not depend on iteration order. Tuple comparison uses < / >, so -0.0 and 0.0 tie and fall
//     through to the next key component, exactly like Python tuple comparison.
//
// Not supported (as in steer.trace COMPACT_EXACT): signals that read never-selected pages (allrank / frozen P4).

export const COMPACT_FORMAT = "steer-eligible-sparse/1";
export const VERSION = "steer-sim/1";

// ============================================================================================ decoding: npz / npy

function concatBytes(chunks) {
  let n = 0;
  for (const c of chunks) n += c.length;
  const out = new Uint8Array(n);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

async function streamBytes(bytes, format) {
  if (typeof DecompressionStream === "undefined") throw new Error("DecompressionStream is not available");
  const ds = new DecompressionStream(format);
  const w = ds.writable.getWriter();
  w.write(bytes);
  w.close();
  const reader = ds.readable.getReader();
  const chunks = [];
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    chunks.push(value);
  }
  return concatBytes(chunks);
}

/** Inflate raw DEFLATE bytes (browser and Node >= 18 both provide DecompressionStream). */
export function inflateRaw(bytes) { return streamBytes(bytes, "deflate-raw"); }
/** Gunzip bytes. */
export function gunzip(bytes) { return streamBytes(bytes, "gzip"); }

function u8(input) {
  if (input instanceof Uint8Array) return input;
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  if (ArrayBuffer.isView(input)) return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  throw new TypeError("expected bytes (Uint8Array / ArrayBuffer)");
}

/** Decode a base64 string (no external helpers; works in browsers and Node). */
export function base64ToBytes(s) {
  s = s.replace(/[^A-Za-z0-9+/=_-]/g, "");
  if (typeof atob === "function") {
    const bin = atob(s.replace(/-/g, "+").replace(/_/g, "/"));
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  return new Uint8Array(Buffer.from(s, "base64"));
}

const F16_TABLE = (() => {
  const t = new Float64Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    let v;
    if (e === 0) v = f * 2 ** -24;
    else if (e === 31) v = f ? NaN : Infinity;
    else v = (1 + f / 1024) * 2 ** (e - 15);
    t[h] = s * v;                                  // s * 0 keeps -0.0 for h = 0x8000
  }
  return t;
})();

/** float16 bit patterns -> exact Float64Array values (-0.0 preserved). */
export function f16ToF64(bits) {
  const out = new Float64Array(bits.length);
  for (let i = 0; i < bits.length; i++) out[i] = F16_TABLE[bits[i]];
  return out;
}

function parseNpy(bytes) {
  if (bytes[0] !== 0x93 || String.fromCharCode(...bytes.subarray(1, 6)) !== "NUMPY") throw new Error("not an .npy");
  const major = bytes[6];
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let hlen, off;
  if (major === 1) { hlen = dv.getUint16(8, true); off = 10; } else { hlen = dv.getUint32(8, true); off = 12; }
  const header = new TextDecoder("latin1").decode(bytes.subarray(off, off + hlen));
  const descr = /'descr':\s*'([^']+)'/.exec(header)[1];
  const fortran = /'fortran_order':\s*True/.test(header);
  const shapeStr = /'shape':\s*\(([^)]*)\)/.exec(header)[1];
  const shape = shapeStr.split(",").map((x) => x.trim()).filter((x) => x).map(Number);
  if (fortran && shape.length > 1) throw new Error("fortran_order arrays are not supported");
  const count = shape.reduce((a, b) => a * b, 1);
  const raw = bytes.slice(off + hlen);              // copy => aligned buffer
  const end = descr[0];
  if (end === ">") throw new Error("big-endian arrays are not supported");
  const kind = descr[1], size = Number(descr.slice(2));
  let data;
  if (kind === "U") {
    const dvr = new DataView(raw.buffer);
    const strs = [];
    for (let i = 0; i < count; i++) {
      let s = "";
      for (let j = 0; j < size; j++) {
        const cp = dvr.getUint32((i * size + j) * 4, true);
        if (cp === 0) break;
        s += String.fromCodePoint(cp);
      }
      strs.push(s);
    }
    data = strs;
  } else if (kind === "S") {
    const strs = [];
    for (let i = 0; i < count; i++) {
      let s = "";
      for (let j = 0; j < size && raw[i * size + j]; j++) s += String.fromCharCode(raw[i * size + j]);
      strs.push(s);
    }
    data = strs;
  } else {
    const buf = raw.buffer;
    const map = {
      i1: Int8Array, u1: Uint8Array, b1: Uint8Array, i2: Int16Array, u2: Uint16Array, i4: Int32Array,
      u4: Uint32Array, f4: Float32Array, f8: Float64Array, f2: Uint16Array,
    };
    const key = kind + size;
    if (key === "i8" || key === "u8") {
      const big = new (key === "i8" ? BigInt64Array : BigUint64Array)(buf, 0, count);
      data = new Float64Array(count);
      for (let i = 0; i < count; i++) {
        const v = Number(big[i]);
        if (!Number.isSafeInteger(v)) throw new Error("int64 value out of safe range");
        data[i] = v;
      }
    } else if (map[key]) {
      data = new map[key](buf, 0, count);
    } else throw new Error(`unsupported dtype ${descr}`);
  }
  return { dtype: descr.slice(1), shape, data };
}

/** Parse an .npz (zip of .npy; stored or deflated) -> {name: {dtype, shape, data}}. float16 data stays as uint16 bits. */
export async function parseNpz(input) {
  const b = u8(input);
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  let eocd = -1;
  for (let i = b.length - 22; i >= Math.max(0, b.length - 65557); i--) {
    if (dv.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
  }
  if (eocd < 0) throw new Error("not a zip / npz file");
  let nEntries = dv.getUint16(eocd + 10, true);
  let cdOff = dv.getUint32(eocd + 16, true);
  if (cdOff === 0xffffffff || nEntries === 0xffff) {          // zip64
    const loc = eocd - 20;
    if (dv.getUint32(loc, true) !== 0x07064b50) throw new Error("bad zip64 locator");
    const z64 = Number(dv.getBigUint64(loc + 8, true));
    nEntries = Number(dv.getBigUint64(z64 + 32, true));
    cdOff = Number(dv.getBigUint64(z64 + 48, true));
  }
  const out = {};
  let p = cdOff;
  const td = new TextDecoder();
  for (let e = 0; e < nEntries; e++) {
    if (dv.getUint32(p, true) !== 0x02014b50) throw new Error("bad zip central directory");
    const method = dv.getUint16(p + 10, true);
    let csize = dv.getUint32(p + 20, true);
    const nlen = dv.getUint16(p + 28, true), xlen = dv.getUint16(p + 30, true), clen = dv.getUint16(p + 32, true);
    let lho = dv.getUint32(p + 42, true);
    const name = td.decode(b.subarray(p + 46, p + 46 + nlen));
    if (csize === 0xffffffff || lho === 0xffffffff) {          // zip64 extra field
      let q = p + 46 + nlen;
      const qe = q + xlen;
      while (q < qe) {
        const id = dv.getUint16(q, true), sz = dv.getUint16(q + 2, true);
        if (id === 1) {
          let r = q + 4;
          if (dv.getUint32(p + 24, true) === 0xffffffff) r += 8;  // uncompressed size
          if (csize === 0xffffffff) { csize = Number(dv.getBigUint64(r, true)); r += 8; }
          if (lho === 0xffffffff) { lho = Number(dv.getBigUint64(r, true)); r += 8; }
        }
        q += 4 + sz;
      }
    }
    p += 46 + nlen + xlen + clen;
    const lnlen = dv.getUint16(lho + 26, true), lxlen = dv.getUint16(lho + 28, true);
    const start = lho + 30 + lnlen + lxlen;
    const comp = b.subarray(start, start + csize);
    let raw;
    if (method === 0) raw = comp;
    else if (method === 8) raw = await inflateRaw(comp);
    else throw new Error(`unsupported zip method ${method}`);
    out[name.replace(/\.npy$/, "")] = parseNpy(raw);
  }
  return out;
}

// ============================================================================================ compact trace

function toInt32(a) { return a instanceof Int32Array ? a : Int32Array.from(a); }

/**
 * Build a trace object from steer-eligible-sparse/1 arrays.
 * `arrays` values may be {dtype, shape, data} (from parseNpz) or plain typed arrays / arrays plus `shape` for ranked.
 *
 * Returned trace (all ids are compact ids; per layer they are monotone in the original ids):
 *   { format, rid, model, T, L, K, ranked: Int32Array(T*L*K), pageOffsets, origPageIds, firstStep, scoreOffsets,
 *     scoreValues: Float64Array (exact float16 values), layers: Int32Array(L) original layer ids, step0 }
 */
export function decodeCompact(arrays) {
  const get = (k) => arrays[k];
  const val = (k) => { const v = get(k); return v && v.data !== undefined ? v.data : v; };
  const fmt = val("format");
  const fmtS = Array.isArray(fmt) ? fmt[0] : fmt;
  if (fmtS !== COMPACT_FORMAT) throw new Error(`not a ${COMPACT_FORMAT} trace (format=${fmtS})`);
  const rk = get("ranked");
  const shape = rk.shape || arrays.shape;
  const [T, L, K] = shape;
  const ranked = toInt32(rk.data !== undefined ? rk.data : rk);
  const sv = get("score_values");
  let scoreValues;
  const svDtype = sv.dtype || (sv instanceof Uint16Array ? "f2" : null);
  const svData = sv.data !== undefined ? sv.data : sv;
  if (svDtype === "f2") scoreValues = f16ToF64(svData);
  else scoreValues = Float64Array.from(svData);
  const str = (k) => { const v = val(k); return v == null ? null : Array.isArray(v) ? v[0] : String(v); };
  const layersV = val("layers");
  const step0V = val("step0");
  const tr = {
    format: COMPACT_FORMAT, rid: str("rid"), model: str("model"), T, L, K, ranked,
    pageOffsets: toInt32(val("page_offsets")), origPageIds: toInt32(val("orig_page_ids")),
    firstStep: toInt32(val("first_step")), scoreOffsets: Float64Array.from(val("score_offsets")),
    scoreValues,
    layers: layersV ? toInt32(layersV) : Int32Array.from({ length: L }, (_, i) => i),
    step0: step0V == null ? 0 : Number(step0V.length !== undefined ? step0V[0] : step0V),
    _rows: new Array(L), _dense: new Array(L),
  };
  checkCompact(tr);
  return tr;
}

/** Validate a decoded compact trace (mirrors steer.trace._check_compact). Throws on error. */
export function checkCompact(tr) {
  const { T, L, K, ranked, pageOffsets: po, firstStep, scoreOffsets } = tr;
  const N = tr.origPageIds.length;
  if (ranked.length !== T * L * K) throw new Error("ranked size mismatch");
  if (po.length !== L + 1 || po[0] !== 0 || po[L] !== N) throw new Error("bad page_offsets");
  if (firstStep.length !== N || scoreOffsets.length !== N + 1) throw new Error("per-page arrays inconsistent");
  for (let g = 0; g < N; g++) {
    if (firstStep[g] < 0 || firstStep[g] >= T) throw new Error("first_step out of range");
    if (scoreOffsets[g + 1] - scoreOffsets[g] !== T - firstStep[g]) throw new Error("score_offsets mismatch");
  }
  if (scoreOffsets[N] !== tr.scoreValues.length) throw new Error("score_values length mismatch");
  for (let l = 0; l < L; l++) {
    if (po[l + 1] < po[l]) throw new Error("bad page_offsets");
    const C = po[l + 1] - po[l];
    for (let g = po[l] + 1; g < po[l + 1]; g++)
      if (tr.origPageIds[g] <= tr.origPageIds[g - 1]) throw new Error(`orig_page_ids of layer ${l} not increasing`);
    const first = new Int32Array(C).fill(T);
    const seen = new Int32Array(C).fill(-1);
    for (let t = 0; t < T; t++) {
      let nv = 0;
      for (let k = 0; k < K; k++) {
        const p = ranked[(t * L + l) * K + k];
        if (p < -1 || p >= C) throw new Error(`layer ${l}: page id ${p} out of range`);
        if (p < 0) continue;
        if (seen[p] === t) throw new Error(`layer ${l}: page selected twice in step ${t}`);
        seen[p] = t;
        nv++;
        if (t < first[p]) first[p] = t;
      }
      if (!nv) throw new Error(`layer ${l}: step ${t} selects no page`);
    }
    for (let c = 0; c < C; c++)
      if (first[c] !== firstStep[po[l] + c]) throw new Error(`first_step of layer ${l} disagrees with ranked`);
  }
  for (let i = 0; i < tr.scoreValues.length; i++)
    if (!Number.isFinite(tr.scoreValues[i])) throw new Error("non-finite stored score");
}

/**
 * Load a compact trace from: npz bytes (Uint8Array / ArrayBuffer), a base64 string of npz bytes or of
 * gzip(npz bytes), gzip bytes, or an already-parsed arrays object (see decodeCompact). Async.
 */
export async function loadCompact(input) {
  if (typeof input === "string") input = base64ToBytes(input);
  if (input instanceof ArrayBuffer || ArrayBuffer.isView(input)) {
    let b = u8(input);
    if (b[0] === 0x1f && b[1] === 0x8b) b = await gunzip(b);
    return decodeCompact(await parseNpz(b));
  }
  return decodeCompact(input);
}

/**
 * Build a trace from dense arrays (ranked [T][L][K] nested arrays with -1 padding, scores [T][L][P] with NaN for
 * not-yet-eligible pages) by the same rules as steer.trace.to_compact. Mostly for tests and synthetic demos.
 */
export function fromDense(ranked, scores, rid = "dense") {
  const T = ranked.length, L = ranked[0].length, K = ranked[0][0].length;
  const R = new Int32Array(T * L * K).fill(-1);
  const po = [0], orig = [], first = [], soff = [0], vals = [];
  for (let l = 0; l < L; l++) {
    const P = scores[0][l].length;
    const fs = new Array(P).fill(T);
    for (let t = 0; t < T; t++) for (const p of ranked[t][l]) if (p >= 0 && t < fs[p]) fs[p] = t;
    const remap = new Int32Array(P).fill(-1);
    let c = 0;
    for (let p = 0; p < P; p++) if (fs[p] < T) {
      remap[p] = c++;
      orig.push(p); first.push(fs[p]);
      for (let t = fs[p]; t < T; t++) vals.push(scores[t][l][p]);
      soff.push(soff[soff.length - 1] + (T - fs[p]));
    }
    po.push(po[po.length - 1] + c);
    for (let t = 0; t < T; t++) for (let k = 0; k < K; k++) {
      const p = ranked[t][l][k];
      if (p >= 0) R[(t * L + l) * K + k] = remap[p];
    }
  }
  const tr = {
    format: COMPACT_FORMAT, rid, model: null, T, L, K, ranked: R, pageOffsets: Int32Array.from(po),
    origPageIds: Int32Array.from(orig), firstStep: Int32Array.from(first), scoreOffsets: Float64Array.from(soff),
    scoreValues: Float64Array.from(vals), layers: Int32Array.from({ length: L }, (_, i) => i), step0: 0,
    _rows: new Array(L), _dense: new Array(L),
  };
  checkCompact(tr);
  return tr;
}

/** Number of kept (ever-selected) pages of layer l. */
export function nPages(tr, l) { return tr.pageOffsets[l + 1] - tr.pageOffsets[l]; }

/** Original page id of compact page c in layer l. */
export function origId(tr, l, c) { return tr.origPageIds[tr.pageOffsets[l] + c]; }

/** Compact id of original page p in layer l, or -1 if the page is never selected in this trace. */
export function compactId(tr, l, p) {
  let lo = tr.pageOffsets[l], hi = tr.pageOffsets[l + 1];
  while (lo < hi) {
    const m = (lo + hi) >> 1;
    if (tr.origPageIds[m] < p) lo = m + 1; else hi = m;
  }
  return lo < tr.pageOffsets[l + 1] && tr.origPageIds[lo] === p ? lo - tr.pageOffsets[l] : -1;
}

/** Per-step selections of layer l: Array(T) of Int32Array (valid compact ids, best first). Cached. */
export function layerRows(tr, l) {
  if (tr._rows && tr._rows[l]) return tr._rows[l];
  const { T, L, K, ranked } = tr;
  const rows = new Array(T);
  for (let t = 0; t < T; t++) {
    const base = (t * L + l) * K;
    let n = 0;
    while (n < K && ranked[base + n] >= 0) n++;
    let row;
    if (n === K || ranked.subarray(base + n, base + K).every((x) => x < 0)) row = ranked.slice(base, base + n);
    else { const a = []; for (let k = 0; k < K; k++) if (ranked[base + k] >= 0) a.push(ranked[base + k]); row = Int32Array.from(a); }
    rows[t] = row;
  }
  if (tr._rows) tr._rows[l] = rows;
  return rows;
}

/** Dense scores of layer l: Float64Array(T * C), row-major by step, NaN before a page's first selection. Cached. */
export function layerScores(tr, l) {
  if (tr._dense && tr._dense[l]) return tr._dense[l];
  const { T } = tr;
  const a = tr.pageOffsets[l], C = tr.pageOffsets[l + 1] - a;
  const S = new Float64Array(T * C).fill(NaN);
  for (let c = 0; c < C; c++) {
    const g = a + c, f = tr.firstStep[g];
    let o = tr.scoreOffsets[g];
    for (let t = f; t < T; t++) S[t * C + c] = tr.scoreValues[o++];
  }
  if (tr._dense) tr._dense[l] = S;
  return S;
}

/** Score of compact page c in layer l at step t (NaN before its first selection). */
export function scoreAt(tr, l, t, c) {
  const g = tr.pageOffsets[l] + c, f = tr.firstStep[g];
  return t < f ? NaN : tr.scoreValues[tr.scoreOffsets[g] + t - f];
}

/** z signal (float64, as steer.policies._z) of compact page c in layer l at step t. */
export function zAt(tr, l, t, c) {
  const row = layerRows(tr, l)[t];
  const kth = scoreAt(tr, l, t, row[row.length - 1]), top = scoreAt(tr, l, t, row[0]);
  return (scoreAt(tr, l, t, c) - kth) / (top - kth + 1e-6);
}

// ============================================================================================ n-smallest selection

// Select the n smallest of m candidates by (k1 primary float, k2 secondary integer), tuple order. Keys are unique.
// Uses a bounded max-heap; returns an Int32Array of candidate indices (unordered).
function nSmallest(m, n, k1, k2) {
  if (n >= m) { const all = new Int32Array(m); for (let i = 0; i < m; i++) all[i] = i; return all; }
  const h = new Int32Array(n);
  let size = 0;
  const gt = (i, j) => (k1[i] > k1[j] ? true : k1[i] < k1[j] ? false : k2[i] > k2[j]);
  const up = (pos) => {
    const x = h[pos];
    while (pos > 0) {
      const par = (pos - 1) >> 1;
      if (gt(x, h[par])) { h[pos] = h[par]; pos = par; } else break;
    }
    h[pos] = x;
  };
  const down = (pos) => {
    const x = h[pos];
    for (;;) {
      let c = 2 * pos + 1;
      if (c >= size) break;
      if (c + 1 < size && gt(h[c + 1], h[c])) c++;
      if (gt(h[c], x)) { h[pos] = h[c]; pos = c; } else break;
    }
    h[pos] = x;
  };
  for (let i = 0; i < m; i++) {
    if (size < n) { h[size++] = i; up(size - 1); }
    else if (gt(h[0], i)) { h[0] = i; down(0); }
  }
  return h;
}

// ============================================================================================ single-layer replay

/**
 * Normalise a policy spec. Accepts "lru", "belady", "steer" (= ema z mode all), "ema", "ema_sel",
 * the golden names "ema:0.5" / "ema_sel:0.7", or {name: "ema", alpha, mode: "all"|"selected"}.
 */
export function policySpec(policy, alpha) {
  if (typeof policy === "object") return { name: policy.name, alpha: policy.alpha ?? alpha ?? 0.5, mode: policy.mode ?? "all" };
  const [nm, a] = policy.split(":");
  const al = a !== undefined ? Number(a) : alpha ?? 0.5;
  if (nm === "lru" || nm === "belady") return { name: nm };
  if (nm === "ema" || nm === "steer") return { name: "ema", alpha: al, mode: "all" };
  if (nm === "ema_sel" || nm === "selected") return { name: "ema", alpha: al, mode: "selected" };
  throw new Error(`unknown policy ${policy}`);
}

/**
 * Replay layer l of a trace with budget B (exact port of steer.simulate.simulate, LRU tie "miss_first").
 *
 * opts.alpha          EMA alpha (if not in the policy name)
 * opts.events         true -> also return a per-step event stream for the Two Views grid (see below)
 * opts.regretWindow   window for "regretted" evictions (default 32 steps)
 *
 * Returns {policy, B, T, accesses, misses, compulsory, repeatMisses, stepMisses: Int32Array(T),
 *          stepRepeatMisses: Int32Array(T), victims: Array(T) of Int32Array (compact ids, ascending; empty if none),
 *          regretted (count of victims re-selected within regretWindow steps), events?}
 *
 * events (only with opts.events; slot layout is stable: a page keeps its slot until evicted, a missed page takes the
 * lowest free slot in ranked order; S = B slots, row-major [t * B + s], values after step t):
 *   slotPage   Int32Array(T*B)    compact page id in the slot, -1 = empty
 *   slotState  Uint8Array(T*B)    0 resident & unselected, 1 hit at t, 2 miss (loaded) at t, 3 empty
 *   slotScore  Float64Array(T*B)  current selector score of the page at t (NaN if empty)
 *   slotZ      Float64Array(T*B)  z signal of the page at t (float64)
 *   slotValue  Float64Array(T*B)  policy state: EMA (ema), last-use step (lru), next-use step (belady; Infinity = none)
 *   victimSlots Array(T) of Int32Array  slot each victim occupied (aligned with victims[t] order)
 *   victimNext  Array(T) of Int32Array  next step the victim is selected again (-1 = never)
 *   regret      Array(T) of Uint8Array  1 if victimNext - t <= regretWindow
 *   cumMisses, cumRepeatMisses, cumRegret  Int32Array(T)
 */
export function simulateLayer(tr, l, B, policy, opts = {}) {
  const spec = policySpec(policy, opts.alpha);
  const rows = layerRows(tr, l);
  const T = rows.length;
  const C = nPages(tr, l);
  let K = 0;
  for (const r of rows) if (r.length > K) K = r.length;
  if (B < K) throw new Error("budget below K");
  const isEma = spec.name === "ema", isBel = spec.name === "belady", isLru = spec.name === "lru";
  if (!isEma && !isBel && !isLru) throw new Error(`unsupported policy ${spec.name}`);
  const S = isEma || opts.events ? layerScores(tr, l) : null;
  const regretWindow = opts.regretWindow ?? 32;

  // next-use bookkeeping (Belady keys, regret flags): uses[c] = steps at which c is selected, ptr[c] = next index
  const nUse = new Int32Array(C);
  for (const r of rows) for (let i = 0; i < r.length; i++) nUse[r[i]]++;
  const useStart = new Int32Array(C + 1);
  for (let c = 0; c < C; c++) useStart[c + 1] = useStart[c] + nUse[c];
  const uses = new Int32Array(useStart[C]);
  const fill = useStart.slice(0, C);
  for (let t = 0; t < T; t++) { const r = rows[t]; for (let i = 0; i < r.length; i++) uses[fill[r[i]]++] = t; }
  const ptr = useStart.slice(0, C);              // Python Belady: future[p] popleft at admit

  const res = new Uint8Array(C);
  const resList = new Int32Array(B + K);         // resident pages (unordered)
  let nRes = 0;
  const resPos = new Int32Array(C).fill(-1);
  const last = new Float64Array(C), hit = new Uint8Array(C), ema = new Float64Array(C);
  const seen = new Uint8Array(C);
  const selMark = new Int32Array(C).fill(-1);
  const alpha = spec.alpha, oneMinusA = 1 - alpha, selOnly = spec.mode === "selected";
  const PM = C + 1;

  const stepMisses = new Int32Array(T), stepRepeat = new Int32Array(T);
  const victims = new Array(T);
  const EMPTY = new Int32Array(0);
  let acc = 0, miss = 0, comp = 0, rep = 0, regretted = 0;

  const ev = opts.events ? {
    slotPage: new Int32Array(T * B).fill(-1), slotState: new Uint8Array(T * B).fill(3),
    slotScore: new Float64Array(T * B).fill(NaN), slotZ: new Float64Array(T * B).fill(NaN),
    slotValue: new Float64Array(T * B).fill(NaN), victimSlots: new Array(T), victimNext: new Array(T),
    regret: new Array(T), cumMisses: new Int32Array(T), cumRepeatMisses: new Int32Array(T), cumRegret: new Int32Array(T),
  } : null;
  const slotOf = ev ? new Int32Array(C).fill(-1) : null;
  const slots = ev ? new Int32Array(B).fill(-1) : null;

  const k1 = new Float64Array(B + K), k2 = new Float64Array(B + K), cand = new Int32Array(B + K);
  const removeRes = (p) => {
    const i = resPos[p], q = resList[--nRes];
    resList[i] = q; resPos[q] = i; resPos[p] = -1; res[p] = 0;
  };

  for (let t = 0; t < T; t++) {
    const row = rows[t];
    const kk = row.length;
    let kth = 0, top = 0, den = 0, base = 0;
    if (isEma || ev) {
      base = t * C;
      kth = S[base + row[kk - 1]]; top = S[base + row[0]];
      den = top - kth + 1e-6;
    }
    // begin(): EMA update of every resident (mode all) or of selected residents (mode selected)
    if (isEma) {
      if (selOnly) {
        for (let i = 0; i < kk; i++) {
          const p = row[i];
          if (res[p]) ema[p] = alpha * ema[p] + oneMinusA * ((S[base + p] - kth) / den);
        }
      } else {
        for (let i = 0; i < nRes; i++) {
          const p = resList[i];
          ema[p] = alpha * ema[p] + oneMinusA * ((S[base + p] - kth) / den);
        }
      }
    }
    let nMiss = 0;
    for (let i = 0; i < kk; i++) { const p = row[i]; selMark[p] = t; if (!res[p]) nMiss++; }
    const n = nRes + nMiss - B;
    let vic = EMPTY;
    if (n > 0) {
      let m = 0;
      for (let i = 0; i < nRes; i++) {
        const p = resList[i];
        if (selMark[p] === t) continue;
        cand[m] = p;
        if (isLru) { k1[m] = last[p]; k2[m] = hit[p] * PM + (C - p); }          // (last, hit, -p)
        else if (isBel) {                                                      // (-(next use or inf), p)
          k1[m] = ptr[p] < useStart[p + 1] ? -uses[ptr[p]] : -Infinity; k2[m] = p;
        } else { k1[m] = ema[p]; k2[m] = last[p] * 2 * PM + hit[p] * PM + (C - p); } // (ema, last, hit, -p)
        m++;
      }
      const idx = nSmallest(m, n, k1, k2);
      vic = new Int32Array(idx.length);
      for (let i = 0; i < idx.length; i++) vic[i] = cand[idx[i]];
      vic.sort();
      for (let i = 0; i < vic.length; i++) removeRes(vic[i]);
    }
    victims[t] = vic;
    if (ev) {
      const vs = new Int32Array(vic.length), vn = new Int32Array(vic.length), rg = new Uint8Array(vic.length);
      for (let i = 0; i < vic.length; i++) {
        const p = vic[i];
        vs[i] = slotOf[p]; slots[slotOf[p]] = -1; slotOf[p] = -1;
        // next selection after t
        let j = ptr[p];
        while (j < useStart[p + 1] && uses[j] <= t) j++;
        vn[i] = j < useStart[p + 1] ? uses[j] : -1;
        rg[i] = vn[i] >= 0 && vn[i] - t <= regretWindow ? 1 : 0;
      }
      ev.victimSlots[t] = vs; ev.victimNext[t] = vn; ev.regret[t] = rg;
    }
    if (ev || vic.length) for (let i = 0; i < vic.length; i++) {
      const p = vic[i];
      const j0 = ptr[p];
      let j = j0;
      while (j < useStart[p + 1] && uses[j] <= t) j++;
      if (j < useStart[p + 1] && uses[j] - t <= regretWindow) regretted++;
    }
    // admit: res |= sel; last / hit for every selected page; new EMA for misses
    let sm = 0, sr = 0;
    for (let i = 0; i < kk; i++) {
      const p = row[i];
      const wasRes = res[p];
      if (!wasRes) {
        sm++;
        if (seen[p]) sr++; else { seen[p] = 1; comp++; }
        res[p] = 1; resPos[p] = nRes; resList[nRes++] = p;
        if (isEma) ema[p] = (S[base + p] - kth) / den;
        if (ev) {
          let s = 0;
          while (slots[s] >= 0) s++;
          slots[s] = p; slotOf[p] = s;
        }
      }
      last[p] = t; hit[p] = wasRes ? 1 : 0;
      ptr[p]++;
    }
    if (nRes > B) throw new Error("resident set exceeds budget");
    acc += kk; miss += sm; rep += sr;
    stepMisses[t] = sm; stepRepeat[t] = sr;
    if (ev) {
      const o = t * B;
      for (let s = 0; s < B; s++) {
        const p = slots[s];
        if (p < 0) continue;
        ev.slotPage[o + s] = p;
        ev.slotState[o + s] = selMark[p] === t ? (hit[p] ? 1 : 2) : 0;
        const sc = S[base + p];
        ev.slotScore[o + s] = sc;
        ev.slotZ[o + s] = (sc - kth) / den;
        ev.slotValue[o + s] = isEma ? ema[p] : isLru ? last[p]
          : (ptr[p] < useStart[p + 1] ? uses[ptr[p]] : Infinity);
      }
      ev.cumMisses[t] = miss; ev.cumRepeatMisses[t] = rep; ev.cumRegret[t] = regretted;
    }
  }
  const out = {
    policy: spec, layer: l, origLayer: tr.layers[l], B, T, accesses: acc, misses: miss, compulsory: comp,
    repeatMisses: miss - comp, stepMisses, stepRepeatMisses: stepRepeat, victims, regretted,
  };
  if (ev) out.events = ev;
  return out;
}

// ============================================================================================ global pool replay

const fr = Math.fround;
const EPS32 = fr(1e-6);

/**
 * Replay all layers of a trace with one global pool of L * B slots (exact port of steer.pool.pool_run, signal "z").
 * kind: "lru" | "belady" | "ema". opts: {alpha = 0.5, beta = 0, total = L * B, fine = false, events = true}.
 *
 * Returns {kind, B, total, T, L, accesses, misses, compulsory, repeatMisses, perLayerMisses: Int32Array(L),
 *          stepMisses: Int32Array(T) (summed over layers), victims: Array of {t, l, pages: Int32Array([layer, page]*)}
 *          (one entry per (t, l) with evictions; pages in compact ids sorted by (layer, page)),
 *          slots: Int32Array(T*L)   resident pages of each layer after step t (all layers served),
 *          mLayer: Float64Array(T*L) running miss rate m_layer after step t,
 *          cumMisses: Int32Array(T),
 *          fineSlots?: Int32Array(T*L*L) slots of every layer after each (t, l) sub-step (opts.fine)}
 */
export function simulatePool(tr, B, kind, opts = {}) {
  if (kind.startsWith("pool_")) kind = kind.slice(5);
  if (!["lru", "belady", "ema"].includes(kind)) throw new Error(`unknown pool kind ${kind}`);
  if ((opts.signal ?? "z") !== "z") throw new Error("only the z signal can be replayed from a compact trace");
  const alpha = opts.alpha ?? 0.5, beta = opts.beta ?? 0.0;
  const { T, L } = tr;
  const total = opts.total ?? B * L;
  const rows = [], Ss = [], Cs = new Int32Array(L), off = new Int32Array(L + 1);
  for (let l = 0; l < L; l++) {
    rows.push(layerRows(tr, l));
    Cs[l] = nPages(tr, l); off[l + 1] = off[l] + Cs[l];
    Ss.push(kind === "ema" ? layerScores(tr, l) : null);
  }
  const NG = off[L];                              // global page index q = off[l] + p
  let PM = 1;
  for (let l = 0; l < L; l++) PM = Math.max(PM, Cs[l] + 1);
  const res = new Uint8Array(NG), last = new Float64Array(NG), val = new Float64Array(NG), seen = new Uint8Array(NG);
  const resList = new Int32Array(NG), resPos = new Int32Array(NG).fill(-1);
  let nRes = 0;
  // per-layer resident lists (for the EMA loop over val[l])
  const layerCount = new Int32Array(L);
  const mr = new Float64Array(L);
  const selMark = new Int32Array(NG).fill(-1);
  const a32 = fr(alpha), b32 = fr(1 - alpha);

  // Belady: global next-use lists in (step, layer) order
  let uses = null, useStart = null, ptr = null;
  if (kind === "belady") {
    const cnt = new Int32Array(NG);
    for (let t = 0; t < T; t++) for (let l = 0; l < L; l++) { const r = rows[l][t]; for (let i = 0; i < r.length; i++) cnt[off[l] + r[i]]++; }
    useStart = new Int32Array(NG + 1);
    for (let q = 0; q < NG; q++) useStart[q + 1] = useStart[q] + cnt[q];
    uses = new Float64Array(useStart[NG]);
    const f = useStart.slice(0, NG);
    for (let t = 0; t < T; t++) for (let l = 0; l < L; l++) { const r = rows[l][t]; for (let i = 0; i < r.length; i++) uses[f[off[l] + r[i]]++] = t * L + l; }
    ptr = useStart.slice(0, NG);
  }

  const cap = total + 4096;
  let k1 = new Float64Array(cap), k2 = new Float64Array(cap), cand = new Int32Array(cap);
  const layerOf = new Int32Array(NG);
  for (let l = 0; l < L; l++) for (let q = off[l]; q < off[l + 1]; q++) layerOf[q] = l;
  // per-layer resident membership list for the EMA loop
  const lres = Array.from({ length: L }, () => []);
  const lpos = new Int32Array(NG).fill(-1);

  const perLayer = new Int32Array(L), stepMisses = new Int32Array(T), cumMisses = new Int32Array(T);
  const slots = new Int32Array(T * L), mLayer = new Float64Array(T * L);
  const fineSlots = opts.fine ? new Int32Array(T * L * L) : null;
  const victims = [];
  let miss = 0, acc = 0, comp = 0;

  const addRes = (q, l) => {
    res[q] = 1; resPos[q] = nRes; resList[nRes++] = q;
    lpos[q] = lres[l].length; lres[l].push(q); layerCount[l]++;
  };
  const removeRes = (q) => {
    const i = resPos[q], r = resList[--nRes];
    resList[i] = r; resPos[r] = i; resPos[q] = -1; res[q] = 0;
    const l = layerOf[q], arr = lres[l], j = lpos[q], z = arr.pop();
    if (z !== q) { arr[j] = z; lpos[z] = j; }
    lpos[q] = -1; layerCount[l]--;
  };

  for (let t = 0; t < T; t++) {
    for (let l = 0; l < L; l++) {
      const row = rows[l][t];
      const kk = row.length, o = off[l];
      let kth = 0, top = 0, den = 0, S = null, base = 0;
      if (kind === "ema") {
        S = Ss[l]; base = t * Cs[l];
        kth = fr(S[base + row[kk - 1]]); top = fr(S[base + row[0]]);
        den = fr(fr(top - kth) + EPS32);
        const arr = lres[l];
        for (let i = 0; i < arr.length; i++) {
          const q = arr[i];
          const x = fr(fr(fr(S[base + q - o]) - kth) / den);
          val[q] = fr(fr(a32 * val[q]) + fr(b32 * x));
        }
      }
      let nMiss = 0;
      const stamp = t * L + l;
      for (let i = 0; i < kk; i++) { const q = o + row[i]; selMark[q] = stamp; if (!res[q]) nMiss++; }
      const n = nRes + nMiss - total;
      if (n > 0) {
        if (nRes > k1.length) { k1 = new Float64Array(nRes * 2); k2 = new Float64Array(nRes * 2); cand = new Int32Array(nRes * 2); }
        let m = 0;
        let offs = null;
        if (kind === "ema") { offs = new Float64Array(L); for (let j = 0; j < L; j++) offs[j] = fr(beta * mr[j]); }
        for (let i = 0; i < nRes; i++) {
          const q = resList[i];
          if (selMark[q] === stamp) continue;
          const lq = layerOf[q], pq = q - off[lq];
          cand[m] = q;
          if (kind === "lru") { k1[m] = last[q]; k2[m] = pq; }                 // (last u, layer, page); last fixes layer
          else if (kind === "belady") {                                      // (-next u, layer, page)
            k1[m] = ptr[q] < useStart[q + 1] ? -uses[ptr[q]] : -Infinity; k2[m] = lq * PM + pq;
          } else { k1[m] = fr(val[q] + offs[lq]); k2[m] = last[q] * PM + pq; } // (v + f32(beta m), last u, layer, page)
          m++;
        }
        const idx = nSmallest(m, n, k1, k2);
        const vq = new Int32Array(idx.length);
        for (let i = 0; i < idx.length; i++) vq[i] = cand[idx[i]];
        vq.sort();                                                           // global index order = (layer, page)
        const pages = new Int32Array(2 * vq.length);
        for (let i = 0; i < vq.length; i++) {
          const q = vq[i], lq = layerOf[q];
          pages[2 * i] = lq; pages[2 * i + 1] = q - off[lq];
          removeRes(q);
        }
        victims.push({ t, l, pages });
      }
      let sm = 0;
      for (let i = 0; i < kk; i++) {
        const q = o + row[i];
        if (!res[q]) {
          sm++;
          addRes(q, l);
          if (!seen[q]) { seen[q] = 1; comp++; }
          if (kind === "ema") val[q] = fr(fr(fr(S[base + row[i]]) - kth) / den);
        }
        last[q] = stamp;
        if (kind === "belady") ptr[q]++;
      }
      mr[l] = 0.99 * mr[l] + 0.01 * (sm / kk);
      miss += sm; acc += kk; perLayer[l] += sm; stepMisses[t] += sm;
      if (fineSlots) fineSlots.set(layerCount, (t * L + l) * L);
    }
    slots.set(layerCount, t * L);
    mLayer.set(mr, t * L);
    cumMisses[t] = miss;
  }
  return {
    kind, alpha, beta, B, total, T, L, accesses: acc, misses: miss, compulsory: comp, repeatMisses: miss - comp,
    perLayerMisses: perLayer, stepMisses, victims, slots, mLayer, cumMisses, fineSlots,
  };
}

// ============================================================================================ convenience

/** Run several single-layer policies on one layer (e.g. the Two Views panel). Returns {name: result}. */
export function compareLayer(tr, l, B, policies = ["lru", "steer", "ema_sel", "belady"], opts = {}) {
  const out = {};
  for (const p of policies) out[typeof p === "string" ? p : p.name] = simulateLayer(tr, l, B, p, opts);
  return out;
}

/** Uniform per-layer budget over all layers: total misses of one single-layer policy (for Slot Market comparisons). */
export function uniformTotals(tr, B, policy, opts = {}) {
  const { T, L } = tr;
  const cum = new Int32Array(T);
  let misses = 0, comp = 0;
  const perLayer = new Int32Array(L);
  for (let l = 0; l < L; l++) {
    const r = simulateLayer(tr, l, B, policy, opts);
    misses += r.misses; comp += r.compulsory; perLayer[l] = r.misses;
    let c = 0;
    for (let t = 0; t < T; t++) { c += r.stepMisses[t]; cum[t] += c; }
  }
  return { policy, B, misses, compulsory: comp, repeatMisses: misses - comp, perLayerMisses: perLayer, cumMisses: cum };
}

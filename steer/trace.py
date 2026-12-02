"""Trace I/O: the original dense ``.npz`` format and the lossless ``eligible-sparse`` compact format.

Dense trace (one document, as written by the trace collector)::

    ranked  int  [T, L, K]  top-K page ids per decode step and layer, best first, -1 = padding
    scores  f16  [T, L, P]  selector score of every completed page, NaN for pages not yet completed
    rid     str             document id

Compact trace (``format = "steer-eligible-sparse/1"``, see docs/DATA.md). Per layer only the pages that are selected
at least once in the slice are kept, renumbered *monotonically* (compact id c < c' iff original id p < p'), and each
kept page stores its score only from the step it is first selected onwards. Pages that are never selected can never
be resident, and the z signal (score relative to the top-1 and K-th selected scores) only reads selected or resident
pages, so replays of LRU, Belady, the score EMA with the z / raw / rank signal and the pool with the z signal are
identical on the compact form. The monotone renumbering keeps every ``-page`` / ``page`` tie-break in the same order.
Not supported on the compact form: anything that reads the scores of never-selected pages -- the all-page percentile
signal (``signal="allrank"``, and therefore the frozen P4 pool), the ArkVale port (it counts completed pages) and
PowerLawDecay with ``zero="median"/"min"``. See ``COMPACT_EXACT`` in steer.simulate for the tested list.
"""
from dataclasses import dataclass

import numpy as np

COMPACT_FORMAT = "steer-eligible-sparse/1"


def check_ranked(ranked):
    """Validate one layer's selections ([T, K] page ids, -1 = padding) and return them as int64.
    Raises ValueError for non-2-D input, fractional or non-finite ids, ids below -1, empty rows
    and duplicate pages within a step (simulate() would otherwise collapse them silently)."""
    R = np.asarray(ranked)
    if R.ndim != 2 or R.shape[0] == 0 or R.shape[1] == 0:
        raise ValueError(f"ranked must be a non-empty [T, K] array, got shape {R.shape}")
    if R.dtype.kind == "f":
        if not np.isfinite(R).all() or (R != np.round(R)).any():
            raise ValueError("ranked contains non-integer page ids")
    elif R.dtype.kind not in "iu":
        raise ValueError(f"ranked must hold integer page ids, got dtype {R.dtype}")
    R = R.astype(np.int64)
    if (R < -1).any():
        raise ValueError("ranked contains page ids below -1 (only -1 is padding)")
    valid = R >= 0
    if not valid.any(axis=1).all():
        raise ValueError("ranked has a step with no selected pages")
    srt = np.sort(np.where(valid, R, -1), axis=1)
    if ((srt[:, 1:] == srt[:, :-1]) & (srt[:, 1:] >= 0)).any():
        raise ValueError("ranked selects the same page twice in one step")
    return R


def first_selected(R, P):
    """[P] step at which each page is first selected in validated selections R [T, K] (T if never)."""
    first = np.full(P, R.shape[0], dtype=np.int64)
    t, k = np.nonzero(R >= 0)
    np.minimum.at(first, R[t, k], t)
    return first


def check_scores(R, S):
    """Validate one layer's scores [T, P] against validated selections R [T, K]: same T, every id
    < P, and a finite score for every eligible page, i.e. every page from the step it is first
    selected onwards (selected pages and all residents the score policies read)."""
    if S.ndim != 2 or S.shape[0] != R.shape[0]:
        raise ValueError(f"scores shape {S.shape} does not match ranked shape {R.shape}")
    P = S.shape[1]
    if R.max() >= P:
        raise ValueError(f"page id {int(R.max())} out of range for {P} scored pages")
    first = first_selected(R, P)
    eligible = np.arange(R.shape[0])[:, None] >= first[None, :]
    if not np.isfinite(S[eligible]).all():
        raise ValueError("non-finite score for a selected or previously selected page")


def load(path):
    """Read one dense trace npz: ranked [T, L, K] ints, scores [T, L, P] (returned as float32), rid (str).
    The schema is checked here, at the ingestion boundary, before any simulation."""
    with np.load(path, allow_pickle=False) as z:
        missing = {"ranked", "scores", "rid"} - set(z.files)
        if missing:
            raise ValueError(f"{path}: missing arrays {sorted(missing)}")
        R, S, rid = z["ranked"], z["scores"], z["rid"]
    if rid.ndim != 0 or rid.dtype.kind not in "US" or not str(rid):
        raise ValueError(f"{path}: rid must be a non-empty scalar string")
    rid = str(rid)
    if R.ndim != 3 or S.ndim != 3 or R.shape[:2] != S.shape[:2]:
        raise ValueError(f"{path}: expected ranked [T, L, K] and scores [T, L, P] with equal T, L; "
                         f"got {R.shape} and {S.shape}")
    if S.dtype.kind != "f":
        raise ValueError(f"{path}: scores must be floating point, got {S.dtype}")
    if R.dtype.kind not in "iu":
        raise ValueError(f"{path}: ranked must hold integer page ids, got dtype {R.dtype}")
    S = S.astype(np.float32)
    for l in range(R.shape[1]):
        try:
            check_scores(check_ranked(R[:, l]), S[:, l])
        except ValueError as e:
            raise ValueError(f"{path} ({rid}), layer {l}: {e}") from None
    return R, S, rid


# ---------------------------------------------------------------------------------------------------- compact format

@dataclass
class CompactTrace:
    """In-memory compact trace. Arrays follow docs/DATA.md; ``dense()`` rebuilds replayable arrays."""
    rid: str
    ranked: np.ndarray          # [T, L, K] compact page ids, -1 = padding
    page_offsets: np.ndarray    # [L + 1] int64: layer l owns kept pages page_offsets[l]:page_offsets[l+1]
    orig_page_ids: np.ndarray   # [N] int32: original page id of each kept page (ascending within a layer)
    first_step: np.ndarray      # [N] int32: first step (in the slice) at which the page is selected
    score_offsets: np.ndarray   # [N + 1] int64: page g's scores are score_values[score_offsets[g]:score_offsets[g+1]]
    score_values: np.ndarray    # [M] float16 (or the source dtype): scores for steps first_step[g] .. T-1
    layers: np.ndarray = None   # [L] int32: original layer index of each stored layer (optional)
    step0: int = 0              # original decode step of the slice's step 0 (optional)

    @property
    def shape(self):
        return self.ranked.shape

    def n_pages(self, l):
        return int(self.page_offsets[l + 1] - self.page_offsets[l])

    def orig_ids(self, l):
        """Original page ids of layer l's kept pages, indexed by compact id."""
        return self.orig_page_ids[self.page_offsets[l]:self.page_offsets[l + 1]]

    def layer_scores(self, l, dtype=np.float32):
        """[T, C_l] scores of layer l in compact ids, NaN before a page's first selection."""
        T = self.ranked.shape[0]
        a, b = int(self.page_offsets[l]), int(self.page_offsets[l + 1])
        out = np.full((T, b - a), np.nan, dtype=self.score_values.dtype)
        for c, g in enumerate(range(a, b)):
            f = int(self.first_step[g])
            out[f:, c] = self.score_values[self.score_offsets[g]:self.score_offsets[g + 1]]
        return out.astype(dtype)

    def dense(self, dtype=np.float32):
        """(ranked [T, L, K] int64, scores [T, L, max C_l] dtype, rid), compact ids, NaN padding."""
        T, L, _ = self.ranked.shape
        cmax = max(self.n_pages(l) for l in range(L))
        S = np.full((T, L, cmax), np.nan, dtype=dtype)
        for l in range(L):
            S[:, l, :self.n_pages(l)] = self.layer_scores(l, dtype)
        return self.ranked.astype(np.int64), S, self.rid


def to_compact(ranked, scores, rid, layers=None, steps=None):
    """Build a CompactTrace from dense arrays. ``layers`` (indices) and ``steps`` (a slice or index range) cut a
    sub-trace first; a cut sub-trace is replayed cold, so eligibility is recomputed inside the slice. Scores keep
    their dtype bit for bit (float16 stays float16; -0.0 stays -0.0)."""
    R = np.asarray(ranked)
    S = np.asarray(scores)
    if R.ndim != 3 or S.ndim != 3 or R.shape[:2] != S.shape[:2]:
        raise ValueError(f"expected ranked [T, L, K] and scores [T, L, P]; got {R.shape} and {S.shape}")
    T0, L0, _ = R.shape
    lidx = np.arange(L0) if layers is None else np.asarray(layers, dtype=np.int64)
    if steps is None:
        tsl = slice(0, T0)
    elif isinstance(steps, slice):
        tsl = steps
    else:
        tsl = slice(int(steps[0]), int(steps[-1]) + 1)
    step0 = tsl.start or 0
    R = R[tsl][:, lidx]
    S = S[tsl][:, lidx]
    T, L, K = R.shape
    Rc = np.full((T, L, K), -1, dtype=np.int16 if S.shape[2] < 32768 else np.int32)
    page_offsets, orig, first, soff, vals = [0], [], [], [0], []
    for l in range(L):
        Rl = check_ranked(R[:, l])
        check_scores(Rl, S[:, l])
        fs = first_selected(Rl, S.shape[2])
        kept = np.flatnonzero(fs < T)                  # ascending original ids -> monotone renumbering
        remap = np.full(S.shape[2], -1, dtype=np.int64)
        remap[kept] = np.arange(len(kept))
        valid = Rl >= 0
        Rc[:, l][valid] = remap[Rl[valid]]
        for p in kept:
            f = int(fs[p])
            col = S[f:, l, p]
            vals.append(col)
            soff.append(soff[-1] + len(col))
        orig.append(kept)
        first.append(fs[kept])
        page_offsets.append(page_offsets[-1] + len(kept))
    return CompactTrace(
        rid=str(rid), ranked=Rc,
        page_offsets=np.asarray(page_offsets, dtype=np.int64),
        orig_page_ids=np.concatenate(orig).astype(np.int32),
        first_step=np.concatenate(first).astype(np.int32),
        score_offsets=np.asarray(soff, dtype=np.int64),
        score_values=np.concatenate(vals) if vals else np.zeros(0, S.dtype),
        layers=lidx.astype(np.int32), step0=int(step0))


def save_compact(path, ct, compress=True):
    """Write a CompactTrace to an .npz (np.savez_compressed by default)."""
    fn = np.savez_compressed if compress else np.savez
    fn(path, format=np.array(COMPACT_FORMAT), rid=np.array(ct.rid), ranked=ct.ranked,
       page_offsets=ct.page_offsets, orig_page_ids=ct.orig_page_ids, first_step=ct.first_step,
       score_offsets=ct.score_offsets, score_values=ct.score_values,
       layers=ct.layers if ct.layers is not None else np.arange(ct.ranked.shape[1], dtype=np.int32),
       step0=np.array(ct.step0, dtype=np.int64))


def load_compact(path):
    """Read and validate a compact .npz written by save_compact (or by the slice exporter)."""
    with np.load(path, allow_pickle=False) as z:
        if "format" not in z.files or str(z["format"]) != COMPACT_FORMAT:
            raise ValueError(f"{path}: not a {COMPACT_FORMAT} file")
        ct = CompactTrace(rid=str(z["rid"]), ranked=z["ranked"], page_offsets=z["page_offsets"],
                          orig_page_ids=z["orig_page_ids"], first_step=z["first_step"],
                          score_offsets=z["score_offsets"], score_values=z["score_values"],
                          layers=z["layers"] if "layers" in z.files else None,
                          step0=int(z["step0"]) if "step0" in z.files else 0)
    _check_compact(ct, path)
    return ct


def _check_compact(ct, path="compact trace"):
    T, L, _ = ct.ranked.shape
    po, N = ct.page_offsets, len(ct.orig_page_ids)
    if len(po) != L + 1 or po[0] != 0 or po[-1] != N or (np.diff(po) < 0).any():
        raise ValueError(f"{path}: bad page_offsets")
    if len(ct.first_step) != N or len(ct.score_offsets) != N + 1:
        raise ValueError(f"{path}: per-page arrays have inconsistent lengths")
    if ((ct.first_step < 0) | (ct.first_step >= T)).any():
        raise ValueError(f"{path}: first_step out of range")
    if not np.array_equal(np.diff(ct.score_offsets), T - ct.first_step.astype(np.int64)):
        raise ValueError(f"{path}: score_offsets do not match first_step")
    for l in range(L):
        ids = ct.orig_ids(l)
        if (np.diff(ids) <= 0).any():
            raise ValueError(f"{path}: orig_page_ids of layer {l} are not strictly increasing")
        Rl = check_ranked(ct.ranked[:, l])
        if Rl.max() >= ct.n_pages(l):
            raise ValueError(f"{path}: layer {l} selects a page outside its kept pages")
        fs = first_selected(Rl, ct.n_pages(l))
        if not np.array_equal(fs, ct.first_step[po[l]:po[l + 1]]):
            raise ValueError(f"{path}: first_step of layer {l} disagrees with ranked")
    if not np.isfinite(ct.score_values).all():
        raise ValueError(f"{path}: non-finite stored score")


def load_trace(path, dtype=np.float32):
    """Load either format and return dense, replayable (ranked, scores, rid). For the compact format the page ids
    are compact ids; use load_compact(...).orig_ids(l) to map them back."""
    with np.load(path, allow_pickle=False) as z:
        compact = "format" in z.files
    if compact:
        return load_compact(path).dense(dtype)
    R, S, rid = load(path)
    return R, S.astype(dtype), rid

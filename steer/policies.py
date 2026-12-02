"""Replacement policies for sparse-attention KV page caches (one layer stream at a time).

Semantics (HiSparse-style batched admission): at every decode step the selector's top-K pages of a layer must be
resident, so a step is a batch of compulsory admissions; a policy only chooses which *unselected* residents to evict.
Eviction keys sort ascending (the smallest key leaves first). Every policy keeps state only for resident pages unless
noted (ARC ghosts, LRU-2 history, S3-FIFO ghosts).

The class bodies are carried over unchanged from the research code at evidence-v4@e70636c (kvpolicy.py and
kvpolicy_v2.py); only classes that appear in the reported main table, ablation or held-out tables are kept.

STEER's observation rule is ``ScoreEMA`` with ``signal="z", mode="all"``: every step, every resident page's EMA is
updated with z = (s - s_K) / (s_1 - s_K + 1e-6) (s_1 / s_K = top-1 / K-th selected score) and the lowest EMA is evicted.
The selected-only ablation is ``ScoreEMA(mode="selected")``. Bélády (``Belady``) is the offline reference.
Ports of published rules (InfLLM, ArkVale) are adaptations to the fixed Quest selection trace, not the original systems.
"""
import heapq
import math
import random
from collections import OrderedDict, defaultdict

import numpy as np


class Policy:
    """Base: LRU bookkeeping. evict() returns n victims from candidates (unselected residents)."""
    needs_scores = False

    def __init__(self, K, **kw):
        self.K = K
        self.last = {}
        self.hit = {}
        self.params = kw

    def begin(self, t, ranked, srow):
        self.t, self.ranked, self.srow = t, ranked, srow

    def evict(self, cands, n):
        return heapq.nsmallest(n, cands, key=self.key)

    def key(self, p):
        return self.last[p], self.hit[p], -p

    def dropped(self, p):
        self.last.pop(p, None)
        self.hit.pop(p, None)

    def admit(self, hits, misses):
        for p in self.ranked:
            self.last[p] = self.t
            self.hit[p] = p in hits


class LRU(Policy):
    """tie: how pages last selected at the same step are ordered (key ascending = evicted first)
       "miss_first" (default, as replay.py): among equals, pages that were misses leave first
       "hit_first": pages that were hits leave first (newly loaded pages are protected)
       "id": larger page ID leaves first"""
    def __init__(self, K, tie="miss_first", **kw):
        super().__init__(K, **kw)
        if tie not in ("miss_first", "hit_first", "id"):
            raise ValueError("bad tie")
        self.tie = tie

    def key(self, p):
        if self.tie == "miss_first":
            return self.last[p], self.hit[p], -p
        if self.tie == "hit_first":
            return self.last[p], not self.hit[p], -p
        return self.last[p], -p


class FIFO(Policy):
    def __init__(self, K, **kw):
        super().__init__(K, **kw)
        self.adm = {}

    def key(self, p):
        return self.adm[p], -p

    def dropped(self, p):
        super().dropped(p)
        del self.adm[p]

    def admit(self, hits, misses):
        super().admit(hits, misses)
        for p in misses:
            self.adm[p] = self.t


class LFU(Policy):
    """In-cache selection count (reset on eviction), ties by recency."""
    def __init__(self, K, **kw):
        super().__init__(K, **kw)
        self.cnt = defaultdict(int)

    def key(self, p):
        return self.cnt[p], self.last[p], self.hit[p], -p

    def dropped(self, p):
        super().dropped(p)
        self.cnt.pop(p, None)

    def admit(self, hits, misses):
        super().admit(hits, misses)
        for p in self.ranked:
            self.cnt[p] += 1


class LRU2(Policy):
    """LRU-K with K=2: evict the oldest second-to-last selection (none = oldest). Keeps history
    for every page ever selected (classic LRU-K retained-information period = whole trace)."""
    def __init__(self, K, **kw):
        super().__init__(K, **kw)
        self.prev = {}
        self.hist = {}

    def key(self, p):
        return self.prev.get(p, -1), self.last[p], self.hit[p], -p

    def admit(self, hits, misses):
        super().admit(hits, misses)
        for p in self.ranked:
            if p in self.hist:
                self.prev[p] = self.hist[p]
            self.hist[p] = self.t


class ARC(Policy):
    """ARC adapted to batched compulsory admissions: T1/T2 recency/frequency lists with ghosts
    B1/B2 (|B1|+|B2| <= c) and adaptive target p; victims never come from the current selection."""
    def __init__(self, K, B=None, **kw):
        super().__init__(K, **kw)
        self.c = B
        self.p = 0.0
        self.T1, self.T2, self.B1, self.B2 = OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict()

    def evict(self, cands, n):
        cands = set(cands)
        out = []
        for _ in range(n):
            t1 = [x for x in self.T1 if x in cands]
            t2 = [x for x in self.T2 if x in cands]
            use1 = t1 and (len(self.T1) > self.p or not t2)
            v = t1[0] if use1 else t2[0]
            cands.discard(v)
            out.append(v)
            src, ghost = (self.T1, self.B1) if v in self.T1 else (self.T2, self.B2)
            del src[v]
            ghost[v] = None
            while len(self.B1) + len(self.B2) > self.c:
                (self.B1 if len(self.B1) > len(self.B2) else self.B2).popitem(last=False)
        return out

    def admit(self, hits, misses):
        super().admit(hits, misses)
        for x in self.ranked:
            if x in hits:
                (self.T1 if x in self.T1 else self.T2).pop(x)
                self.T2[x] = None
            elif x in self.B1:
                self.p = min(self.c, self.p + max(len(self.B2) / len(self.B1), 1))
                del self.B1[x]
                self.T2[x] = None
            elif x in self.B2:
                self.p = max(0.0, self.p - max(len(self.B1) / len(self.B2), 1))
                del self.B2[x]
                self.T2[x] = None
            else:
                self.T1[x] = None



def _z(srow, ranked, p):
    """Score of p relative to the K-th selected score, in units of (top1 - K-th)."""
    kth, top = srow[ranked[-1]], srow[ranked[0]]
    return (srow[p] - kth) / (top - kth + 1e-6)


class ScoreCurrent(Policy):
    """Evict the lowest current selector score (candidates nearest to re-selection stay)."""
    needs_scores = True

    def key(self, p):
        return self.srow[p], self.last[p], self.hit[p], -p


def _allrank_table(srow):
    """Sorted finite scores of every eligible page at this step (NaN = not yet a completed page)."""
    a = np.asarray(srow, dtype=np.float64)
    return np.sort(a[np.isfinite(a)])


def _allrank(table, s):
    """Mid-rank percentile of score s among all eligible pages, in [0, 1]:
    (#{q: s_q < s} + (#{q: s_q == s} - 1) / 2) / (N - 1); 1.0 when N == 1, 0.0 for a NaN score.
    Tied scores share the same value (the mean of the ranks they occupy), so the result does not
    depend on page IDs or iteration order, and it is invariant to any strictly increasing transform
    of the score row."""
    n = len(table)
    if not math.isfinite(s) or n == 0:
        return 0.0
    if n == 1:
        return 1.0
    lo = int(np.searchsorted(table, s, side="left"))
    hi = int(np.searchsorted(table, s, side="right"))
    return (lo + 0.5 * (hi - lo - 1)) / (n - 1)


class ScoreEMA(Policy):
    """Evict the lowest exponential moving average of a per-step page signal (one float per resident).

    signal: "z"       score relative to the K-th selected score, in units of (top1 - K-th)
            "raw"     the raw selector score
            "rank"    rank-only information among the *selected* pages (schema v1):
                      (K - rank + 1) / K if selected, else 0. Every unselected page gets the same 0,
                      so this removes both score magnitude and the ordering among unselected pages.
            "allrank" percentile rank of the page's score among *all* eligible pages at this step
                      (mid-rank ties, see _allrank). Keeps the full ordering, discards magnitude:
                      the control that separates "magnitude" from "ranking among unselected pages".
    mode:   "all"       every resident is updated every step (needs every resident's current score)
            "selected"  a resident is updated only on steps where it is selected
    """
    needs_scores = True
    SIGNALS = ("z", "raw", "rank", "allrank")

    def __init__(self, K, alpha=0.5, mode="all", signal="z", **kw):
        super().__init__(K, **kw)
        if mode not in ("all", "selected") or signal not in self.SIGNALS:
            raise ValueError("bad mode or signal")
        self.alpha, self.mode, self.signal = alpha, mode, signal
        self.ema = {}

    def value(self, p):
        if self.signal == "z":
            return _z(self.srow, self.ranked, p)
        if self.signal == "raw":
            return self.srow[p]
        if self.signal == "allrank":
            return _allrank(self.table, self.srow[p])
        r = self.rank_of.get(p)
        return 0.0 if r is None else (self.K - r + 1) / self.K

    def begin(self, t, ranked, srow):
        super().begin(t, ranked, srow)
        self.rank_of = {p: r for r, p in enumerate(ranked, 1)}
        if self.signal == "allrank":
            self.table = _allrank_table(srow)
        a = self.alpha
        pages = self.ema if self.mode == "all" else [p for p in ranked if p in self.ema]
        for p in pages:
            self.ema[p] = a * self.ema[p] + (1 - a) * self.value(p)

    def key(self, p):
        return self.ema[p], self.last[p], self.hit[p], -p

    def dropped(self, p):
        super().dropped(p)
        del self.ema[p]

    def admit(self, hits, misses):
        super().admit(hits, misses)
        for p in misses:
            self.ema[p] = self.value(p)


class DecayedSum(Policy):
    """InfLLM-style decayed sum over every resident: s <- d*s + v, evict the lowest s.
    v: "softmax"   softmax of the Quest scores over the current residents (temperature sqrt(head_dim)),
                   the closest analogue of InfLLM's attention probabilities
       "raw"       the raw Quest score (order-equivalent to ScoreEMA(signal="raw", alpha=d) up to
                   the value given to newly admitted pages)
       "indicator" 1 if selected else 0: a decayed selection count with no score (MoE-style frequency)
    A newly admitted page starts at its current v."""
    needs_scores = True

    def __init__(self, K, decay=0.5, v="softmax", head_dim=128, **kw):
        super().__init__(K, **kw)
        if v not in ("softmax", "raw", "indicator"):
            raise ValueError("bad v")
        self.decay, self.v, self.tau = decay, v, math.sqrt(head_dim)
        self.s = {}

    def begin(self, t, ranked, srow):
        super().begin(t, ranked, srow)
        pages = set(self.s) | set(ranked)
        if self.v == "softmax":
            top = max(srow[p] for p in pages)
            w = {p: math.exp((srow[p] - top) / self.tau) for p in pages}
            z = sum(w.values())
            self.val = {p: x / z for p, x in w.items()}
        elif self.v == "raw":
            self.val = {p: srow[p] for p in pages}
        else:
            sel = set(ranked)
            self.val = {p: float(p in sel) for p in pages}
        d = self.decay
        for p in self.s:
            self.s[p] = d * self.s[p] + self.val[p]

    def key(self, p):
        return self.s[p], self.last[p], self.hit[p], -p

    def dropped(self, p):
        super().dropped(p)
        del self.s[p]

    def admit(self, hits, misses):
        super().admit(hits, misses)
        for p in misses:
            self.s[p] = self.val[p]


class InfLLM(Policy):
    """InfLLM-style unit eviction: a decayed, attention-weighted use frequency per resident page,
    f <- d * f + a_p, where a_p is page p's share of the step's attention. Approximation: the true
    attention mass is not in the trace, so a_p is the softmax of the Quest upper-bound scores over
    the selected pages with temperature sqrt(head_dim) (pages not selected receive 0)."""
    needs_scores = True

    def __init__(self, K, decay=0.9, head_dim=128, **kw):
        super().__init__(K, **kw)
        self.decay, self.tau = decay, math.sqrt(head_dim)
        self.f = {}

    def begin(self, t, ranked, srow):
        super().begin(t, ranked, srow)
        top = srow[ranked[0]]
        w = [math.exp((srow[p] - top) / self.tau) for p in ranked]
        tot = sum(w)
        self.share = {p: x / tot for p, x in zip(ranked, w)}
        for p in self.f:
            self.f[p] = self.decay * self.f[p] + self.share.get(p, 0.0)

    def key(self, p):
        return self.f[p], self.last[p], self.hit[p], -p

    def dropped(self, p):
        super().dropped(p)
        del self.f[p]

    def admit(self, hits, misses):
        super().admit(hits, misses)
        for p in misses:
            self.f[p] = self.share[p]



class Belady(Policy):
    def __init__(self, K, future=None, **kw):
        super().__init__(K, **kw)
        self.future = future

    def key(self, p):
        f = self.future[p]
        return -(f[0] if f else math.inf), p

    def admit(self, hits, misses):
        super().admit(hits, misses)
        for p in self.ranked:
            self.future[p].popleft()



class RandomEvict(Policy):
    """Evict uniformly at random among the unselected residents (seeded, reproducible)."""
    def __init__(self, K, seed=0, **kw):
        super().__init__(K, **kw)
        self.rng = random.Random(seed)

    def evict(self, cands, n):
        return self.rng.sample(sorted(cands), n)


def eligible_pages(srow):
    """Number of completed pages at this step (scores are finite on a prefix, NaN beyond)."""
    lo, hi = 0, len(srow)
    while lo < hi:
        mid = (lo + hi) // 2
        if srow[mid] == srow[mid]:
            lo = mid + 1
        else:
            hi = mid
    return lo


class ArkVale(ScoreCurrent):
    """ArkVale eviction (pku-liang/ArkVale select.cu): evict the lowest current score among the
    unselected residents, never evicting the first `sink` pages or the `win` most recent completed
    pages while they are resident (they keep their slots). Deviation: pinned pages are not
    force-loaded; under the Quest selector a page is fetched only when selected, and forced loads
    would change the access stream. If only pinned pages are candidates, pinned pages are evicted
    in current-score order."""
    def __init__(self, K, sink=2, win=2, **kw):
        super().__init__(K, **kw)
        self.sink, self.win = sink, win

    def begin(self, t, ranked, srow):
        super().begin(t, ranked, srow)
        hp = eligible_pages(srow)
        self.pinned = set(range(self.sink)) | set(range(max(0, hp - self.win), hp))

    def key(self, p):
        return (p in self.pinned, *super().key(p))


def step_mass(pol):
    """Per-selected-page attention mass at this step: the trace's attn_mass if present, else the
    InfLLM-class proxy (softmax of Quest scores over the selected pages, temperature sqrt(128))."""
    if getattr(pol, "arow", None) is not None:
        return {p: float(m) for p, m in zip(pol.ranked, pol.arow)}
    top = pol.srow[pol.ranked[0]]
    w = [math.exp((pol.srow[p] - top) / pol.tau) for p in pol.ranked]
    tot = sum(w)
    return {p: x / tot for p, x in zip(pol.ranked, w)}


class InfLLMEq1(Policy):
    """InfLLM paper App. A Eq. 1: every resident s <- d*s + mass (mass 0 if not selected)."""
    needs_scores = True
    reset_selected = False

    def __init__(self, K, decay=0.1, head_dim=128, **kw):
        super().__init__(K, **kw)
        self.decay, self.tau = decay, math.sqrt(head_dim)
        self.f = {}

    def begin(self, t, ranked, srow):
        super().begin(t, ranked, srow)
        self.share = step_mass(self)
        for p in self.f:
            base = 0.0 if (self.reset_selected and p in self.share) else self.decay * self.f[p]
            self.f[p] = base + self.share.get(p, 0.0)

    def key(self, p):
        return self.f[p], self.last[p], self.hit[p], -p

    def dropped(self, p):
        super().dropped(p)
        del self.f[p]

    def admit(self, hits, misses):
        super().admit(hits, misses)
        for p in misses:
            self.f[p] = self.share[p]


class InfLLMLruS(InfLLMEq1):
    """InfLLM public code, cache_strategy "lru-s": every resident decays (s <- d*s), then a selected
    page's score is replaced by this step's attention mass (its history is cleared)."""
    reset_selected = True


class SIEVE(Policy):
    """SIEVE (NSDI 2024): FIFO queue + visited bit; the hand moves from the oldest toward the newest,
    clears visited bits and evicts the first unvisited page. A step's hits set their bit before
    eviction; pages selected at this step are not candidates and the hand passes over them
    without clearing their bit."""
    def __init__(self, K, **kw):
        super().__init__(K, **kw)
        self.q = []          # oldest first
        self.visited = {}
        self.hand = 0

    def begin(self, t, ranked, srow):
        super().begin(t, ranked, srow)
        for p in ranked:
            if p in self.visited:
                self.visited[p] = True

    def evict(self, cands, n):
        out = []
        cands = set(cands)
        while len(out) < n:
            if self.hand >= len(self.q):
                self.hand = 0
            p = self.q[self.hand]
            if p not in cands:
                self.hand += 1
            elif self.visited[p]:
                self.visited[p] = False
                self.hand += 1
            else:
                out.append(p)
                cands.discard(p)
                del self.q[self.hand]      # the hand now points at the next newer page
                del self.visited[p]
        return out

    def admit(self, hits, misses):
        super().admit(hits, misses)
        for p in sorted(misses):
            self.q.append(p)
            self.visited[p] = False



class S3FIFO(Policy):
    """S3-FIFO, SOSP 2023 Algorithm 1 (followup-v3 A5 fix). Small FIFO S, main FIFO M, ghost FIFO G; 2-bit
    frequency (capped at 3), kept when a page moves from S to M.
      EVICT:  if |S| >= small*B: EVICTS else EVICTM
      EVICTS: repeat while nothing was evicted and S has a candidate: t = tail of S; if freq(t) > 1, move t to
              M and, if M is then full (|M| >= (1-small)*B), EVICTM; else move t to G (evicted).
      EVICTM: repeat while nothing was evicted: t = tail of M; if freq(t) > 0: freq -= 1, reinsert at the
              head; else evict t.
    G keeps at most (1-small)*B entries (as many as M holds). Batched adaptation (same as the other
    policies): a step's hits raise their frequency before eviction; pages selected at this step are not
    candidates, so "tail" means the oldest unselected page of the queue and selected pages stay in
    place. EVICT is repeated until at least n pages are gone; like Algorithm 1 a single EVICT can remove
    two pages (one from M inside EVICTS and one from S), so a step may free more than n slots. If
    EVICTM finds no candidate in M (all of M selected), the oldest unselected page of S is evicted."""
    needs_budget = True

    def __init__(self, K, B=None, small=0.1, **kw):
        super().__init__(K, **kw)
        self.cap, self.small = B, small
        self.s_target = small * B
        self.m_cap = (1 - small) * B
        self.S, self.M, self.G = OrderedDict(), OrderedDict(), OrderedDict()  # first = oldest (tail)
        self.freq = {}

    def begin(self, t, ranked, srow):
        super().begin(t, ranked, srow)
        for p in ranked:
            if p in self.freq:
                self.freq[p] = min(self.freq[p] + 1, 3)

    @staticmethod
    def _oldest(Q, cands):
        for p in Q:
            if p in cands:
                return p
        return None

    def _gone(self, p, out, cands):
        out.append(p)
        cands.discard(p)
        del self.freq[p]

    def _evict_m(self, cands, out):
        while True:
            pm = self._oldest(self.M, cands)
            if pm is None:
                ps = self._oldest(self.S, cands)
                if ps is None:
                    return False
                del self.S[ps]
                self.G[ps] = None
                self._trim_ghost()
                self._gone(ps, out, cands)
                return True
            if self.freq[pm] > 0:
                self.freq[pm] -= 1
                self.M.move_to_end(pm)
            else:
                del self.M[pm]
                self._gone(pm, out, cands)
                return True

    def _trim_ghost(self):
        while len(self.G) > self.m_cap:
            self.G.popitem(last=False)

    def _evict_s(self, cands, out):
        while True:
            ps = self._oldest(self.S, cands)
            if ps is None:
                return False
            del self.S[ps]
            if self.freq[ps] > 1:
                self.M[ps] = None
                if len(self.M) >= self.m_cap:
                    self._evict_m(cands, out)
            else:
                self.G[ps] = None
                self._trim_ghost()
                self._gone(ps, out, cands)
                return True

    def evict(self, cands, n):
        cands = set(cands)
        out = []
        while len(out) < n:
            if len(self.S) >= self.s_target and self._evict_s(cands, out):
                continue
            if len(out) >= n:
                break
            if not self._evict_m(cands, out):
                raise RuntimeError("S3-FIFO: no eviction candidate")
        return out

    def admit(self, hits, misses):
        super().admit(hits, misses)
        for p in sorted(misses):
            self.freq[p] = 0
            if p in self.G:
                del self.G[p]
                self.M[p] = None
            else:
                self.S[p] = None



def powerlaw_mixture(gamma, horizon=1024, terms=10):
    """Non-negative weights w for sum_j w_j * r_j**a ~ (a+1)**-gamma over ages a = 0..horizon-1,
    with fixed rates r_j = 1 - 2**-j' (half-lives ~1, 2.4, 5.2, 11, 22, 44... steps: j' = 1, 2, ...)
    fitted by relative-error NNLS (active-set). Returns (rates, weights, max relative error)."""
    ages = np.arange(horizon, dtype=float)
    target = (ages + 1) ** -gamma
    rates = np.array([1 - 2.0 ** -(0.5 * j + 0.5) for j in range(2 * terms)])
    A = rates[None, :] ** ages[:, None] / target[:, None]
    b = np.ones(horizon)
    active = list(range(len(rates)))
    while True:
        w = np.zeros(len(rates))
        w[active] = np.linalg.lstsq(A[:, active], b, rcond=None)[0]
        neg = [j for j in active if w[j] < 0]
        if not neg:
            break
        active.remove(min(neg, key=lambda j: w[j]))
    err = float(np.max(np.abs(A @ w - b)))
    return rates, w, err


class PowerLawDecay(Policy):
    """Power-law age kernel instead of exponential decay (NoHairCache-style): the page value is the
    sum over steps since admission of x_tau * (t - tau + 1)**-gamma, computed with an exponential
    mixture (powerlaw_mixture) so that the state stays O(1) per resident.

    Optional variants (followup-v3 A1/B1; the defaults are the replication-v2 behaviour):
      normalize  False: the plain (unnormalised) sum. True: divided by the sum of the kernel weights over the
                 page's residency, sum_tau (t - tau + 1)**-gamma (same mixture), i.e. a weighted mean.
      zero       where x = 0 lies: "kth" = the K-th selected score (x = z, steer.policies._z); "median" / "min" = the
                 median / minimum of all eligible pages' scores at this step; x = (s - ref) / (top1 - kth).
                 With the unnormalised sum the zero point decides whether residency adds or subtracts value:
                 most unselected pages have z < 0, so with zero="kth" a page loses value every step it stays.
      shift      constant added to x (e.g. +1 moves the zero point to one (top1 - kth) unit below the K-th)."""
    needs_scores = True
    _cache = {}
    ZEROS = ("kth", "median", "min")

    def __init__(self, K, gamma=1.0, normalize=False, zero="kth", shift=0.0, **kw):
        super().__init__(K, **kw)
        if zero not in self.ZEROS:
            raise ValueError("bad zero")
        if gamma not in self._cache:
            self._cache[gamma] = powerlaw_mixture(gamma)
        self.rates, self.w, self.err = self._cache[gamma]
        keep = [j for j in range(len(self.w)) if self.w[j] > 0]
        self.rates, self.w = [float(self.rates[j]) for j in keep], [float(self.w[j]) for j in keep]
        self.normalize, self.zero, self.shift = normalize, zero, shift
        self.acc, self.norm = {}, {}

    def x(self, p):
        if self.zero == "kth":
            return _z(self.srow, self.ranked, p) + self.shift
        kth, top = self.srow[self.ranked[-1]], self.srow[self.ranked[0]]
        return (self.srow[p] - self.ref) / (top - kth + 1e-6) + self.shift

    def begin(self, t, ranked, srow):
        super().begin(t, ranked, srow)
        if self.zero != "kth":
            a = np.asarray(srow, dtype=np.float64)
            a = a[np.isfinite(a)]
            self.ref = float(np.median(a)) if self.zero == "median" else float(a.min())
        rates = self.rates
        for p, a in self.acc.items():
            x = self.x(p)
            for j, r in enumerate(rates):
                a[j] = r * a[j] + x
            if self.normalize:
                nm = self.norm[p]
                for j, r in enumerate(rates):
                    nm[j] = r * nm[j] + 1.0

    def value(self, p):
        v = sum(w * x for w, x in zip(self.w, self.acc[p]))
        if self.normalize:
            v /= sum(w * x for w, x in zip(self.w, self.norm[p]))
        return v

    def key(self, p):
        return self.value(p), self.last[p], self.hit[p], -p

    def dropped(self, p):
        super().dropped(p)
        del self.acc[p]
        self.norm.pop(p, None)

    def admit(self, hits, misses):
        super().admit(hits, misses)
        for p in misses:
            self.acc[p] = [self.x(p)] * len(self.rates)
            if self.normalize:
                self.norm[p] = [1.0] * len(self.rates)


def powerlaw_direct(xs, gamma):
    """Reference for tests: sum_i xs[i] * (n - i)**-gamma for the signal history xs (oldest first), i.e. the
    exact power-law kernel value that PowerLawDecay approximates with an exponential mixture."""
    n = len(xs)
    return float(sum(x * (n - i) ** -gamma for i, x in enumerate(xs)))




POLICIES = dict(
    # classic baselines
    lru=LRU, fifo=FIFO, lfu=LFU, lru2=LRU2, arc=ARC, random=RandomEvict, sieve=SIEVE, s3fifo=S3FIFO,
    # selector-score rules
    score=ScoreCurrent,          # current score only (ablation: no memory)
    ema=ScoreEMA,                # score EMA; signal="z", mode="all" is STEER's observation rule
    powerlaw=PowerLawDecay,      # normalised power-law kernel with normalize=True ("P2")
    # ports of published rules (adapted to a fixed Quest selection trace)
    infllm=InfLLM, infllm_eq1=InfLLMEq1, infllm_lrus=InfLLMLruS, dsum=DecayedSum, arkvale=ArkVale,
    # offline reference
    belady=Belady,
)
"""Registry used by steer.simulate.simulate(name=...). Names match the config prefixes of the frozen miss tables."""

STEER_DEFAULT = dict(name="ema", signal="z", mode="all")
"""STEER observation rule. alpha is tuned per model on dev documents (leave-one-document-out); see docs/METHOD.md."""

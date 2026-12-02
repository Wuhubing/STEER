"""Statistics shared by the tables: read miss tables, pool over layers, LODO selection, metrics, paired bootstrap.

Conventions (carried over unchanged from analysis_v4/common.py at evidence-v4@e70636c):
- a misses table has columns doc, layer, config, B, accesses, misses, compulsory (one row per layer stream);
  "lru_fine" rows count as "lru";
- per document, misses are summed over all layers ("all layers pooled");
- a family is tuned leave-one-document-out: for each held-out document, the config with the fewest misses
  summed over the other documents (ties by config name) is applied to the held-out document;
- compulsory (first) misses do not depend on the policy; the LRU row's count is used for every policy;
- bootstraps resample documents (2000 reps, seed 0) with the same resamples for every policy (paired).

Metrics: repeat-miss reduction = (LRU repeat misses - policy repeat misses) / LRU repeat misses, repeat = total - first;
gap closed G = (LRU misses - policy misses) / (LRU misses - Belady misses); both pooled before the ratio.
"""
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np

REPS, SEED = 2000, 0


def _open(path):
    path = str(path)
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


class Misses:
    """M[(config, B)][doc] = np.array([accesses, misses, compulsory]) summed over layers."""

    def __init__(self):
        self.M = defaultdict(lambda: defaultdict(lambda: np.zeros(3, np.int64)))
        self.src = {}

    def add_table(self, path, configs=None, prefixes=None, rename=None):
        """Add rows of one table. configs / prefixes restrict which configs are read (None = all).
        rename maps a config name in the file to the name used here. A (config, B) already present from an
        earlier table is not overwritten (the first table listed is the source); conflicting values for
        lru / belady raise."""
        rename = rename or {}
        new = defaultdict(lambda: defaultdict(lambda: np.zeros(3, np.int64)))
        with _open(path) as f:
            for r in csv.DictReader(f):
                c = r["config"]
                c = "lru" if c == "lru_fine" else c
                if r.get("stream", "page") not in ("page", None) or r.get("kind", "std") != "std":
                    continue
                if configs is not None or prefixes is not None:
                    ok = (configs is not None and c in configs) or \
                         (prefixes is not None and c.split(":")[0] in prefixes)
                    if not ok:
                        continue
                c = rename.get(c, c)
                v = np.array([int(r["accesses"]), int(r["misses"]), int(r["compulsory"])], np.int64)
                new[c, int(r["B"])][r["doc"]] += v
        for key, per in new.items():
            if key in self.M:
                if key[0] in ("lru", "belady"):
                    for d, v in per.items():
                        if d in self.M[key] and not np.array_equal(self.M[key][d], v):
                            raise ValueError(f"{path}: {key} differs from {self.src[key]} on {d}")
                continue
            self.M[key] = per
            self.src[key] = str(path)
        return self

    def add_learned(self, path, name, column, B_list=(96, 128), model=None):
        """Per-document totals from a learned.csv (no layer rows). accesses/compulsory taken from LRU."""
        with open(path) as f:
            for r in csv.DictReader(f):
                if model is not None and r["model"] != model:
                    continue
                B = int(r["B"])
                if B not in B_list:
                    continue
                lru = self.M["lru", B][r["doc"]]
                self.M[name, B][r["doc"]] = np.array([lru[0], int(r[column]), lru[2]], np.int64)
                self.src[name, B] = str(path)
        return self

    def docs(self, B):
        return sorted(self.M["lru", B])

    def has(self, config, B):
        return (config, B) in self.M and len(self.M[config, B]) > 0

    def vec(self, config, B, docs, i=1):
        """Per-document values; raises KeyError if the config / budget or any document is missing (no silent zeros)."""
        if (config, B) not in self.M:
            raise KeyError(f"{config} at B={B} not in the tables read")
        per = self.M[config, B]
        miss = [d for d in docs if d not in per]
        if miss:
            raise KeyError(f"{config} at B={B} lacks {len(miss)} document(s), e.g. {miss[0]}")
        return np.array([per[d][i] for d in docs], np.float64)

    def configs(self, prefix):
        return sorted({c for (c, _) in self.M if c.split(":")[0] == prefix})


def lodo(m, family_configs, B, docs):
    """Held-out misses per document and the config chosen for each."""
    cfgs = [c for c in family_configs if m.has(c, B) and all(d in m.M[c, B] for d in docs)]
    if not cfgs:
        raise KeyError(f"no complete config for B={B}: {family_configs[:3]}...")
    tot = {c: m.vec(c, B, docs) for c in cfgs}
    out, chosen = np.zeros(len(docs)), []
    for i in range(len(docs)):
        best = min(cfgs, key=lambda c: (tot[c].sum() - tot[c][i], c))
        chosen.append(best)
        out[i] = tot[best][i]
    return out, chosen


def boot_idx(n, reps=REPS, seed=SEED):
    return np.random.default_rng(seed).integers(0, n, size=(reps, n))


def metrics(pol, lru, opt, comp, acc):
    """Pooled metrics for per-document vectors."""
    rep_lru = lru.sum() - comp.sum()
    return dict(misses=float(pol.sum()), miss_rate=pol.sum() / acc.sum(),
                repeat_drop=(rep_lru - (pol.sum() - comp.sum())) / rep_lru,
                G=(lru.sum() - pol.sum()) / (lru.sum() - opt.sum()))


def with_ci(pol, lru, opt, comp, acc, idx):
    out = metrics(pol, lru, opt, comp, acc)
    bs = [metrics(pol[i], lru[i], opt[i], comp[i], acc[i]) for i in idx]
    for k in ("repeat_drop", "G", "miss_rate"):
        lo, hi = np.percentile([b[k] for b in bs], [2.5, 97.5])
        out[k + "_lo"], out[k + "_hi"] = lo, hi
    out["docs_better"] = int((pol < lru).sum())
    out["docs_worse"] = int((pol > lru).sum())
    return out


def write_csv(path, rows, header=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = header or list(dict.fromkeys(k for r in rows for k in r))   # all keys, first-seen order (never drop a column)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def pct(x, nd=1):
    s = f"{100 * x:+.{nd}f} %"
    return s.replace("-", "−")


def bootstrap(per_doc_lru, per_doc_pol, per_doc_opt, reps=2000, seed=0):
    """Document-clustered bootstrap CI for G = (LRU - pol)/(LRU - Belady) (kvpolicy.bootstrap, unchanged)."""
    rng = np.random.default_rng(seed)
    a = np.array([per_doc_lru, per_doc_pol, per_doc_opt], float)  # misses per doc
    n = a.shape[1]
    gs = []
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        s = a[:, idx].sum(1)
        gs.append((s[0] - s[1]) / (s[0] - s[2]) if s[0] != s[2] else np.nan)
    return np.nanpercentile(gs, [2.5, 97.5])

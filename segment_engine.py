"""Customer segmentation maths: RFM, K-Means, silhouette, cohorts and revenue concentration.

Pure NumPy + pandas on purpose: the app also runs in the browser (Pyodide), where scikit-learn would add a large
download. tests/ checks K-Means and silhouette against scikit-learn.

Method choices:
  * R and M scores (1-5) come from AVERAGE percentile ranks, so customers with identical values always get the same
    score (the common rank(method="first") trick gives tied customers different scores).
  * F uses fixed business bins (1, 2, 3, 4-5, 6+ orders). Order counts are heavily tied (often 40-70% of customers
    order once), and percentile scoring would then give one-time buyers F=2 and empty the "New customers" segment.
  * RFM segment names follow the widely used R x F segment map (Champions, Loyal, At risk, ...).
  * Clustering runs K-Means (k-means++ seeding, several restarts) on log-transformed, standardised R, F and M, because
    raw RFM values are heavily skewed and on different scales.
  * k is suggested by the silhouette score; the app lets you override it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

# R score x F score -> segment (first matching rule wins). Widely used RFM segment map.
SEGMENT_RULES = [
    ("Champions", {5}, {4, 5}),
    ("Loyal", {3, 4}, {4, 5}),
    ("Potential loyalists", {4, 5}, {2, 3}),
    ("New customers", {5}, {1}),
    ("Promising", {4}, {1}),
    ("Need attention", {3}, {3}),
    ("About to sleep", {3}, {1, 2}),
    ("Can't lose them", {1, 2}, {5}),
    ("At risk", {1, 2}, {3, 4}),
    ("Hibernating", {1, 2}, {1, 2}),
]
SEGMENT_ORDER = [r[0] for r in SEGMENT_RULES]


# ======================================================================= RFM
def rfm_table(orders: pd.DataFrame, snapshot: pd.Timestamp | None = None) -> pd.DataFrame:
    """orders: customer_id, order_date, amount (one row per order). Returns one row per customer."""
    if orders.empty:
        raise ValueError("No orders to analyse.")
    snap = pd.Timestamp(snapshot) if snapshot is not None else orders["order_date"].max().normalize() + pd.Timedelta(days=1)
    g = orders.groupby("customer_id")
    rfm = pd.DataFrame({
        "first_order": g["order_date"].min(),
        "last_order": g["order_date"].max(),
        "frequency": g.size().astype(int),
        "monetary": g["amount"].sum().astype(float),
    })
    rfm["recency"] = (snap - rfm["last_order"].dt.normalize()).dt.days.astype(int)
    rfm["avg_order"] = rfm["monetary"] / rfm["frequency"]
    rfm.attrs["snapshot"] = snap.isoformat()   # plain text so tables stay serialisable
    return rfm[["recency", "frequency", "monetary", "avg_order", "first_order", "last_order"]]


def quintile_score(values: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """1-5 score from the average percentile rank. Ties always share a score."""
    v = values if higher_is_better else -values
    pct = v.rank(method="average") / len(v)          # in (0, 1]
    return np.clip(np.ceil(pct * 5), 1, 5).astype(int)


FREQ_BINS = [(1, 1), (2, 2), (3, 3), (4, 5), (6, 10**9)]   # F score 1..5


def frequency_score(orders: pd.Series) -> pd.Series:
    """Fixed bins: 1 order = 1, 2 = 2, 3 = 3, 4-5 = 4, 6+ = 5."""
    return pd.cut(orders, bins=[0, 1, 2, 3, 5, np.inf], labels=[1, 2, 3, 4, 5]).astype(int)


def segment_for(r: int, f: int) -> str:
    for name, rs, fs in SEGMENT_RULES:
        if r in rs and f in fs:
            return name
    return "Need attention"   # unreachable with scores 1-5; kept as a safe default


def score_rfm(rfm: pd.DataFrame) -> pd.DataFrame:
    out = rfm.copy()
    out["R"] = quintile_score(out["recency"], higher_is_better=False)
    out["F"] = frequency_score(out["frequency"])
    out["M"] = quintile_score(out["monetary"])
    out["rfm_segment"] = [segment_for(r, f) for r, f in zip(out["R"], out["F"])]
    return out


def segment_summary(scored: pd.DataFrame) -> pd.DataFrame:
    total_c, total_m = len(scored), scored["monetary"].sum()
    s = scored.groupby("rfm_segment").agg(customers=("frequency", "size"), revenue=("monetary", "sum"),
                                         recency=("recency", "median"), frequency=("frequency", "median"),
                                         avg_order=("avg_order", "median"))
    s["customer_share"] = s["customers"] / total_c
    s["revenue_share"] = s["revenue"] / total_m if total_m else 0.0
    order = [x for x in SEGMENT_ORDER if x in s.index]
    return s.loc[order]


# ======================================================================= K-Means
def features(rfm: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """log1p then z-score R, F, M. Returns (X, mean, std) so centroids can be mapped back."""
    raw = np.log1p(rfm[["recency", "frequency", "monetary"]].to_numpy(dtype=float).clip(min=0))
    mean, std = raw.mean(axis=0), raw.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    return (raw - mean) / std, mean, std


def _sq_dists(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)


def _kmeans_pp(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    C = [X[rng.integers(len(X))]]
    d2 = ((X - C[0]) ** 2).sum(axis=1)
    for _ in range(1, k):
        total = d2.sum()
        idx = rng.integers(len(X)) if total == 0 else rng.choice(len(X), p=d2 / total)
        C.append(X[idx])
        d2 = np.minimum(d2, ((X - X[idx]) ** 2).sum(axis=1))
    return np.array(C)


@dataclass
class KMeansResult:
    labels: np.ndarray
    centers: np.ndarray       # in standardised feature space
    inertia: float
    n_iter: int


def kmeans(X: np.ndarray, k: int, n_init: int = 10, max_iter: int = 300, tol: float = 1e-6, seed: int = 0) -> KMeansResult:
    """Lloyd's algorithm with k-means++ seeding; best of n_init runs by inertia. Labels are sorted by cluster size."""
    n = len(X)
    distinct = len(np.unique(np.round(X, 9), axis=0))
    if not 1 <= k <= n:
        raise ValueError(f"Need at least {k} customers to make {k} clusters (have {n}).")
    if k > distinct:
        raise ValueError(f"Only {distinct} distinct customer profiles, so at most {distinct} groups are possible.")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        C = _kmeans_pp(X, k, rng)
        for it in range(1, max_iter + 1):
            d = _sq_dists(X, C)
            labels = d.argmin(axis=1)
            newC = np.array([X[labels == j].mean(axis=0) if np.any(labels == j) else C[j] for j in range(k)])
            for j in np.flatnonzero(np.bincount(labels, minlength=k) == 0):   # relocate empty clusters, as scikit-learn does
                far = int(d[np.arange(len(X)), labels].argmax())
                newC[j] = X[far]
                labels[far] = j
            shift = ((newC - C) ** 2).sum()
            C = newC
            if shift <= tol:
                break
        labels = _sq_dists(X, C).argmin(axis=1)
        inertia = float(((X - C[labels]) ** 2).sum())
        if best is None or inertia < best.inertia - 1e-12:
            best = KMeansResult(labels, C, inertia, it)
    # relabel so cluster 0 is the largest, for stable colours and order
    sizes = np.bincount(best.labels, minlength=k)
    order = np.argsort(-sizes, kind="stable")
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(k)
    return KMeansResult(remap[best.labels], best.centers[order], best.inertia, best.n_iter)


def silhouette(X: np.ndarray, labels: np.ndarray, sample: int = 2000, seed: int = 0) -> float:
    """Mean silhouette coefficient (Euclidean) on a seeded random sample, matching scikit-learn's definition."""
    k = len(np.unique(labels))
    if k < 2 or k >= len(X):
        return float("nan")
    if len(X) > sample:
        idx = np.random.default_rng(seed).choice(len(X), sample, replace=False)
        X, labels = X[idx], labels[idx]
    sq = (X * X).sum(axis=1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0))   # memory-light pairwise distances
    np.fill_diagonal(D, 0)
    s = np.zeros(len(X))
    uniq = np.unique(labels)
    for i in range(len(X)):
        own = labels == labels[i]
        n_own = own.sum()
        if n_own <= 1:
            s[i] = 0.0          # scikit-learn convention for singleton clusters
            continue
        a = D[i, own].sum() / (n_own - 1)
        b = min(D[i, labels == c].mean() for c in uniq if c != labels[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def choose_k(X: np.ndarray, ks=range(3, 8), seed: int = 0) -> tuple[int, dict[int, float], dict[int, float]]:
    """Silhouette and inertia for each k; suggest the k with the best silhouette."""
    sil, inert = {}, {}
    distinct = len(np.unique(np.round(X, 9), axis=0))
    for k in ks:
        if k >= len(X) or k > distinct:
            break
        res = kmeans(X, k, seed=seed)
        sil[k] = silhouette(X, res.labels, seed=seed)
        inert[k] = res.inertia
    sil = {k: v for k, v in sil.items() if not np.isnan(v)}
    if not sil:
        raise ValueError("Customers are too similar (or too few) to split into personas.")
    best = max(sil, key=lambda k: (sil[k], -k))
    return best, sil, inert


def centers_in_units(res: KMeansResult, mean: np.ndarray, std: np.ndarray) -> pd.DataFrame:
    """Map centroids back to days / orders / money (geometric-mean-like values, because of the log)."""
    raw = np.expm1(res.centers * std + mean)
    return pd.DataFrame(raw, columns=["recency", "frequency", "monetary"])


def adjusted_rand(a, b) -> float:
    """Adjusted Rand index (agreement between two labelings, 1 = identical, ~0 = chance)."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 2:
        return 1.0
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.int64)
    np.add.at(table, (ai, bi), 1)
    comb = lambda x: x * (x - 1) / 2  # noqa: E731
    sum_ij = comb(table).sum()
    sum_a, sum_b = comb(table.sum(axis=1)).sum(), comb(table.sum(axis=0)).sum()
    expected = sum_a * sum_b / comb(len(a))
    max_idx = (sum_a + sum_b) / 2
    return float((sum_ij - expected) / (max_idx - expected)) if max_idx != expected else 1.0


# ======================================================================= cohorts + concentration
def cohort_retention(orders: pd.DataFrame, max_months: int = 12, snapshot: pd.Timestamp | None = None) -> pd.DataFrame:
    """Share of each monthly cohort (month of first order) that ordered again in month +k. Rows: cohort, cols: k.
    Only complete months are shown: months after the snapshot, or the month it falls in mid-way, are unknown (NaN)."""
    o = orders[["customer_id", "order_date"]].copy()
    o["month"] = o["order_date"].dt.to_period("M")
    first = o.groupby("customer_id")["month"].min().rename("cohort")
    o = o.join(first, on="customer_id")
    o["k"] = (o["month"] - o["cohort"]).apply(lambda x: x.n)
    active = o.drop_duplicates(["customer_id", "k"]).groupby(["cohort", "k"]).size().unstack(fill_value=0)
    size = active[0]
    ret = active.div(size, axis=0)
    ret.attrs = {}
    snap = pd.Timestamp(snapshot) if snapshot is not None else o["order_date"].max().normalize() + pd.Timedelta(days=1)
    end = snap.normalize() + pd.Timedelta(days=1)          # orders up to and including the snapshot day count
    last = (end - pd.Timedelta(days=1)).to_period("M")
    if end.day != 1:
        last -= 1                              # the snapshot's own month is only partly observed
    ret = ret.loc[[c for c in ret.index if c <= last]]
    if ret.empty:
        return ret.assign(customers=pd.Series(dtype=int))
    for c in ret.index:                       # months that haven't happened yet are unknown, not 0%
        ret.loc[c, [k for k in ret.columns if c + k > last]] = np.nan
    ret = ret.loc[:, [k for k in ret.columns if k <= max_months]].dropna(axis=1, how="all")
    ret.insert(0, "customers", size)
    return ret


def lorenz(monetary: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative share of customers (biggest first) vs cumulative share of revenue."""
    v = np.sort(monetary.to_numpy(dtype=float))[::-1]
    cum = np.concatenate([[0], np.cumsum(v)]) / v.sum()
    x = np.arange(len(v) + 1) / len(v)
    return x, cum


def top_share(monetary: pd.Series, top: float = 0.2) -> float:
    """Revenue share of the top `top` fraction of customers (by spend)."""
    v = np.sort(monetary.to_numpy(dtype=float))[::-1]
    n = max(1, math.ceil(len(v) * top))
    return float(v[:n].sum() / v.sum())

"""Segmentation maths: hand-checked RFM, and K-Means / silhouette / ARI against scikit-learn."""
import numpy as np
import pandas as pd
import pytest

import data
import segment_engine as se

sk = pytest.importorskip("sklearn")
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.datasets import make_blobs  # noqa: E402
from sklearn.metrics import adjusted_rand_score, silhouette_score  # noqa: E402


def orders(rows):
    return pd.DataFrame(rows, columns=["customer_id", "order_date", "amount"]).assign(
        order_date=lambda d: pd.to_datetime(d["order_date"], format="mixed"))


# ---------------------------------------------------------------- RFM by hand
def test_rfm_table_by_hand():
    o = orders([("a", "2026-01-01", 10), ("a", "2026-01-20 18:30", 30), ("b", "2025-12-01", 5)])
    r = se.rfm_table(o, pd.Timestamp("2026-02-01"))
    assert r.loc["a", "recency"] == 12 and r.loc["a", "frequency"] == 2 and r.loc["a", "monetary"] == 40
    assert r.loc["a", "avg_order"] == 20 and r.loc["b", "recency"] == 62
    default = se.rfm_table(o)                        # day after the last order
    assert default.loc["a", "recency"] == 1


def test_quintile_scores_are_tie_consistent_and_ordered():
    v = pd.Series([1, 1, 1, 1, 2, 3, 5, 8, 13, 100])
    s = se.quintile_score(v)
    assert s.iloc[:4].nunique() == 1                 # identical customers share a score
    assert (np.diff(s.to_numpy()) >= 0).all() and s.min() >= 1 and s.max() == 5
    rec = se.quintile_score(pd.Series([1, 50, 400]), higher_is_better=False)
    assert rec.tolist() == [5, 4, 2]                 # recent = high score
    big = se.quintile_score(pd.Series(np.arange(1000)))
    assert big.value_counts().tolist() == [200] * 5  # exact quintiles when there are no ties


def test_segment_map_covers_every_cell_exactly_once():
    for r in range(1, 6):
        for f in range(1, 6):
            hits = [n for n, rs, fs in se.SEGMENT_RULES if r in rs and f in fs]
            assert len(hits) == 1, (r, f, hits)
    assert se.segment_for(5, 5) == "Champions" and se.segment_for(1, 1) == "Hibernating"
    assert se.segment_for(1, 5) == "Can't lose them" and se.segment_for(5, 1) == "New customers"


def test_segment_summary_shares_add_up():
    rfm = se.score_rfm(se.rfm_table(data.make_sample()[["customer_id", "order_date", "amount"]], data.SAMPLE_SNAPSHOT))
    s = se.segment_summary(rfm)
    assert s["customers"].sum() == len(rfm)
    assert s["customer_share"].sum() == pytest.approx(1) and s["revenue_share"].sum() == pytest.approx(1)


# ---------------------------------------------------------------- K-Means vs scikit-learn
@pytest.mark.parametrize("k, seed", [(3, 0), (5, 1), (8, 2)])
def test_kmeans_matches_sklearn(k, seed):
    X, _ = make_blobs(n_samples=1500, centers=k, n_features=3, cluster_std=1.2, random_state=seed)
    ours = se.kmeans(X, k, seed=seed)
    ref = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    assert ours.inertia <= ref.inertia_ * 1.001          # at least as good a solution
    assert adjusted_rand_score(ref.labels_, ours.labels) > 0.98
    sizes = np.bincount(ours.labels)
    assert (np.diff(sizes) <= 0).all()                   # relabelled largest-first


def test_kmeans_is_repeatable_and_validates_k():
    X, _ = make_blobs(n_samples=300, centers=4, random_state=0)
    a, b = se.kmeans(X, 4, seed=3), se.kmeans(X, 4, seed=3)
    assert (a.labels == b.labels).all() and a.inertia == b.inertia
    with pytest.raises(ValueError):
        se.kmeans(X[:3], 4)


def test_kmeans_refuses_more_groups_than_distinct_customers_and_never_returns_empty_clusters():
    X = np.vstack([np.zeros((50, 3)), np.ones((50, 3)) * 5])
    with pytest.raises(ValueError, match="distinct"):
        se.kmeans(X, 3, seed=0)
    res = se.kmeans(X, 2, seed=0)
    assert res.inertia == pytest.approx(0, abs=1e-12) and sorted(np.bincount(res.labels)) == [50, 50]
    rng = np.random.default_rng(1)
    for _ in range(20):
        Y = rng.integers(0, 4, size=(60, 3)).astype(float)       # heavily tied, like order counts
        k = min(6, len(np.unique(Y, axis=0)))
        assert (np.bincount(se.kmeans(Y, k, seed=2).labels, minlength=k) > 0).all()


def test_choose_k_raises_when_customers_cannot_be_split():
    with pytest.raises(ValueError, match="too similar"):
        se.choose_k(np.zeros((40, 3)))


def test_silhouette_matches_sklearn():
    X, y = make_blobs(n_samples=900, centers=4, random_state=5)
    assert se.silhouette(X, y, sample=5000) == pytest.approx(silhouette_score(X, y), rel=1e-9)
    big, yb = make_blobs(n_samples=5000, centers=4, random_state=6)
    assert se.silhouette(big, yb) == pytest.approx(silhouette_score(big, yb), abs=0.02)   # 2,000-point sample
    assert np.isnan(se.silhouette(X, np.zeros(len(X), int)))


def test_adjusted_rand_matches_sklearn():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b = rng.integers(0, 4, 300), rng.integers(0, 6, 300)
        assert se.adjusted_rand(a, b) == pytest.approx(adjusted_rand_score(a, b), abs=1e-12)
    assert se.adjusted_rand([0, 0, 1, 1], [5, 5, 9, 9]) == 1 and se.adjusted_rand([3], [7]) == 1.0


def test_choose_k_finds_planted_number_of_groups():
    """Clearly separated groups. (Random blob centres can overlap; scikit-learn's silhouette then also prefers
    fewer groups, so those make an ambiguous test.)"""
    corners = np.array([[0, 0, 0], [8, 0, 0], [0, 8, 0], [0, 0, 8], [8, 8, 0], [8, 0, 8], [0, 8, 8]])
    for k_true in (4, 6):
        X, _ = make_blobs(n_samples=2500, centers=corners[:k_true], cluster_std=0.8, random_state=k_true)
        assert se.choose_k(X)[0] == k_true


def test_sample_clusters_recover_planted_customer_types():
    o = data.make_sample()
    rfm = se.score_rfm(se.rfm_table(o[["customer_id", "order_date", "amount"]], data.SAMPLE_SNAPSHOT))
    X, *_ = se.features(rfm)
    best, sil, _ = se.choose_k(X)
    truth = o.groupby("customer_id")["true_type"].first().reindex(rfm.index)
    assert best == 7
    assert se.adjusted_rand(truth, se.kmeans(X, best).labels) > 0.6


def test_centres_map_back_to_original_units():
    rfm = pd.DataFrame({"recency": [10.0, 10, 400, 400], "frequency": [8.0, 8, 1, 1], "monetary": [900.0, 900, 40, 40]})
    X, m, s = se.features(rfm)
    c = se.centers_in_units(se.kmeans(X, 2, seed=0), m, s).sort_values("recency")
    assert c.to_numpy() == pytest.approx(np.array([[10, 8, 900], [400, 1, 40]]))


# ---------------------------------------------------------------- cohorts + concentration
def test_cohort_retention_by_hand():
    o = orders([("a", "2026-01-05", 1), ("a", "2026-02-10", 1), ("b", "2026-01-20", 1), ("b", "2026-03-01", 1),
                ("c", "2026-02-02", 1), ("c", "2026-02-20", 1)])
    r = se.cohort_retention(o, snapshot=pd.Timestamp("2026-04-01"))
    jan, feb = pd.Period("2026-01", "M"), pd.Period("2026-02", "M")
    assert r.loc[jan, "customers"] == 2 and r.loc[jan, 1] == 0.5 and r.loc[jan, 2] == 0.5
    assert r.loc[feb, "customers"] == 1 and r.loc[feb, 0] == 1 and np.isnan(r.loc[feb, 2])   # future month unknown


def test_frequency_uses_fixed_business_bins():
    f = se.frequency_score(pd.Series([1, 1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 40]))
    assert f.tolist() == [1, 1, 1, 1, 1, 1, 2, 3, 4, 4, 5, 5]    # one-timers stay F=1 even when they're the majority
    o = orders([(f"c{i}", "2026-03-20", 10) for i in range(60)] + [(f"r{i}", "2026-03-20", 10) for i in range(40)] * 3)
    scored = se.score_rfm(se.rfm_table(o, pd.Timestamp("2026-04-01")))
    assert set(scored.loc[[f"c{i}" for i in range(60)], "rfm_segment"]) <= {"New customers", "Promising",
                                                                           "About to sleep", "Hibernating"}


def test_cohorts_ignore_the_partial_snapshot_month_and_single_month_data():
    o = orders([("a", "2026-01-05", 1), ("a", "2026-02-03", 1), ("b", "2026-01-09", 1)])
    r = se.cohort_retention(o, snapshot=pd.Timestamp("2026-02-15"))   # February only half observed
    assert list(r.index) == [pd.Period("2026-01", "M")] and 1 not in r.columns   # half-seen February not shown
    one = orders([(f"c{i}", "2026-01-10", 1) for i in range(12)])
    assert se.cohort_retention(one, snapshot=pd.Timestamp("2026-01-20")).empty


def test_lorenz_and_top_share():
    m = pd.Series([100.0] + [0.0] * 4 + [1.0] * 5)
    assert se.top_share(m, 0.2) == pytest.approx(101 / 105)
    x, y = se.lorenz(m)
    assert y[0] == 0 and y[-1] == pytest.approx(1) and (np.diff(y) >= 0).all() and x[-1] == 1
    assert se.top_share(pd.Series([5.0] * 10), 0.2) == pytest.approx(0.2)   # equal spend: top 20% = 20%


def test_cohorts_count_a_fully_observed_month_and_drop_empty_columns():
    rows = [(f"c{i}", f"2026-0{m}-10", 1) for i in range(40) for m in range(1, 7)] + [(f"c{i}", "2026-07-15", 1) for i in range(40)]
    o = orders(rows)
    r = se.cohort_retention(o, snapshot=pd.Timestamp("2026-07-16"))
    assert not r.drop(columns="customers").isna().all().any()          # no all-empty columns ("nan%" KPIs)
    june = se.cohort_retention(orders([("a", "2026-05-02", 1), ("a", "2026-06-20", 1)] +
                                      [(f"b{i}", "2026-05-03", 1) for i in range(5)]), snapshot=pd.Timestamp("2026-06-30"))
    assert june.loc[pd.Period("2026-05", "M"), 1] == pytest.approx(1 / 6)   # June counted: snapshot day is included

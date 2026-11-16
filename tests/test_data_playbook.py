"""Upload cleaning (incl. UCI Online Retail format), the sample, persona naming and insights."""
import pandas as pd
import pytest

import data
import playbook as pb
import segment_engine as se


def simple(n=12):
    return pd.DataFrame({"Customer": [f"c{i % n}" for i in range(n * 2)],
                         "Date": ["2026-03-01"] * n + ["03/15/2026 14:05"] * n, "Total": [20.0] * (n * 2)})


def test_aliases_and_mixed_date_formats():
    df = data.clean_upload(simple())
    assert list(df.columns) == ["customer_id", "order_date", "amount"] and len(df) == 24
    assert df["order_date"].dt.month.unique().tolist() == [3]


def test_uci_online_retail_line_items():
    raw = pd.DataFrame({
        "InvoiceNo": ["536365", "536365", "C536379", "536380", "536381"] + [f"6{i}" for i in range(12)],
        "Quantity": [6, 2, -1, 3, -2] + [1] * 12,
        "InvoiceDate": ["12/1/2010 8:26"] * 5 + ["12/2/2010 9:00"] * 12,
        "UnitPrice": [2.55, 3.39, 27.5, 1.0, 5.0] + [10.0] * 12,
        "CustomerID": [17850.0, 17850.0, 14527.0, None, 13047.0] + [float(20000 + i) for i in range(12)],
    })
    df = data.clean_upload(raw)
    first = df[df["customer_id"] == "17850"]
    assert len(first) == 1 and first["amount"].iloc[0] == pytest.approx(6 * 2.55 + 2 * 3.39)  # summed per invoice
    notes = " ".join(df.attrs["notes"])
    assert "without a customer" in notes and "cancelled" in notes and "negative" in notes
    assert "14527" not in set(df["customer_id"]) and "13047" not in set(df["customer_id"])


@pytest.mark.parametrize("raw, msg", [
    (pd.DataFrame(), "empty"),
    (pd.DataFrame({"x": [1], "y": [2]}), "customer column"),
    (pd.DataFrame({"customer_id": ["a"] * 3, "order_date": ["2026-01-01"] * 3}), "amount"),
    (pd.DataFrame({"customer_id": list("abc"), "order_date": ["not a date"] * 3, "amount": [1, 2, 3]}), "dates"),
    (pd.DataFrame({"customer_id": list("abc"), "order_date": ["2026-01-01"] * 3, "amount": [1, 2, 3]}), "at least 10"),
])
def test_bad_uploads_get_clear_errors(raw, msg):
    with pytest.raises(ValueError, match=msg):
        data.clean_upload(raw)


def test_sample_is_deterministic():
    a, b = data.make_sample(), data.make_sample()
    pd.testing.assert_frame_equal(a, b)
    assert a["customer_id"].nunique() == 4000 and a["order_date"].max() < data.SAMPLE_SNAPSHOT


def test_personas_are_named_after_the_planted_types():
    o = data.make_sample()
    rfm = se.score_rfm(se.rfm_table(o[["customer_id", "order_date", "amount"]], data.SAMPLE_SNAPSHOT))
    X, m, s = se.features(rfm)
    km = se.kmeans(X, 7)
    truth = o.groupby("customer_id")["true_type"].first().reindex(rfm.index)
    expected = {"champion": "Champions", "big_spender": "Big spenders", "new": "New customers",
                "loyal": "Loyal regulars", "at_risk": "At-risk loyalists", "hibernating": "Lapsed customers",
                "occasional": "Occasional shoppers"}
    for i, p in enumerate(pb.name_clusters(pb.cluster_profiles(rfm, km.labels), rfm)):
        majority = truth[km.labels == i].value_counts().index[0]
        assert p.name == expected[majority], (i, p.name, majority)


def profiles_for(rfm, labels):
    return pb.cluster_profiles(rfm.assign(avg_order=rfm["monetary"] / rfm["frequency"]), labels)


def test_duplicate_persona_names_get_suffixes():
    rfm = pd.DataFrame({"recency": [300.0, 310, 10, 12], "frequency": [1.0, 1, 2, 2], "monetary": [20.0, 21, 100, 100]})
    names = [p.name for p in pb.name_clusters(profiles_for(rfm, [0, 1, 2, 2]), rfm.assign(avg_order=1.0))]
    assert len(set(names)) == 3 and any(n.endswith(" 2") for n in names)


def test_one_timer_heavy_shop_never_calls_one_timers_loyal():
    """60% one-timers (common in e-commerce). Reviewer's counterexample: one-timer clusters were named 'Loyal'."""
    rng = __import__("numpy").random.default_rng(0)
    n = 1000
    freq = __import__("numpy").where(rng.random(n) < 0.6, 1, rng.integers(2, 15, n)).astype(float)
    rfm = pd.DataFrame({"recency": rng.integers(1, 600, n).astype(float), "frequency": freq,
                        "monetary": freq * rng.lognormal(4, 0.5, n)})
    rfm["avg_order"] = rfm["monetary"] / rfm["frequency"]
    X, *_ = se.features(rfm)
    for k in range(3, 8):
        km = se.kmeans(X, k)
        prof = pb.cluster_profiles(rfm, km.labels)
        for (_, row), p in zip(prof.iterrows(), pb.name_clusters(prof, rfm)):
            if row["frequency"] < 1.5:
                assert not p.name.startswith(("Loyal", "At-risk", "Champions")), (k, p.name, row.to_dict())


def test_identical_recent_one_timers_are_new_not_at_risk():
    rfm = pd.DataFrame({"recency": [1.0] * 12, "frequency": [1.0] * 12, "monetary": [50.0] * 12, "avg_order": [50.0] * 12})
    assert pb.name_clusters(pb.cluster_profiles(rfm, [0] * 12), rfm)[0].name == "New customers"


def test_order_ids_starting_with_c_are_not_cancellations_in_simple_files():
    raw = pd.DataFrame({"customer_id": [f"u{i % 12}" for i in range(24)], "date": ["2026-01-05"] * 24,
                        "amount": [10.0] * 24, "transaction_id": [f"ch_{i}" for i in range(24)]})
    assert len(data.clean_upload(raw)) == 24


def test_blank_order_ids_are_kept_as_separate_orders_and_duplicates_removed():
    raw = pd.DataFrame({"customer_id": [f"u{i % 12}" for i in range(36)], "date": [f"2026-01-{1 + i % 28:02d}" for i in range(36)],
                        "amount": [10.0] * 36, "order_id": ["A1", None, ""] * 12})
    df = data.clean_upload(pd.concat([raw, raw.iloc[:3]]))
    notes = " ".join(df.attrs["notes"])
    assert "duplicate" in notes and "no order ID" in notes and df["customer_id"].nunique() == 12


def test_dates_use_one_convention_per_column_and_timezones_are_handled():
    d, note = data.parse_dates(pd.Series(["31/01/2026", "01/02/2026"]))
    assert [x.month for x in d] == [1, 2] and "day/month" in note
    d, note = data.parse_dates(pd.Series(["01/02/2026", "02/03/2026"]))
    assert [x.month for x in d] == [1, 2] and "month/day" in note
    d, _ = data.parse_dates(pd.Series(["2026-01-05T23:30:00Z", "2026-01-06T10:00:00+05:00"]))
    assert d.dt.tz is None and str(d.iloc[1]) == "2026-01-06 10:00:00"    # local wall time kept
    with pytest.raises(ValueError, match="mixes"):
        data.parse_dates(pd.Series(["31/01/2026", "01/31/2026"]))


def test_playbook_covers_every_segment_and_insights_adapt():
    assert set(pb.SEGMENT_PLAYBOOK) == set(se.SEGMENT_ORDER)
    rfm = pd.DataFrame({"frequency": [1] * 6 + [3] * 4, "monetary": [10.0] * 10, "recency": [5] * 10})
    rfm["rfm_segment"] = "Need attention"
    lines = pb.headline_insights(rfm, se.segment_summary(rfm.assign(avg_order=10.0)), 0.3)
    assert "only once" in lines[-1]
    rfm["frequency"] = 4
    lines = pb.headline_insights(rfm, se.segment_summary(rfm.assign(avg_order=10.0)), 0.3)
    assert "more than once" in lines[-1]


def test_iso_and_slash_dates_in_one_column_are_never_swapped():
    d, _ = data.parse_dates(pd.Series(["13/01/2026", "2026-03-04"] * 6 + ["05/02/2026"] * 3))
    assert sorted(set(d.dt.strftime("%Y-%m-%d"))) == ["2026-01-13", "2026-02-05", "2026-03-04"]
    d, note = data.parse_dates(pd.Series(["31/01/2026", "01/02/2026", "2026-03-04", "2026-03-05"] * 3))  # exactly half
    assert "2026-02-01" in set(d.dt.strftime("%Y-%m-%d")) and "day/month" in note
    d, _ = data.parse_dates(pd.Series(["12/1/2010 8:26", "12/2/10 9:00", "5 Jan 2026"]))
    assert d.dt.strftime("%Y-%m-%d %H:%M").tolist() == ["2010-12-01 08:26", "2010-12-02 09:00", "2026-01-05 00:00"]


def test_evening_orders_keep_their_local_date():
    d, _ = data.parse_dates(pd.Series(["2026-01-05T23:30:00-05:00", "2026-01-06T10:00:00Z"]))
    assert d.dt.strftime("%Y-%m-%d").tolist() == ["2026-01-05", "2026-01-06"] and d.dt.tz is None


def test_same_day_repeat_orders_survive_in_simple_files():
    raw = pd.DataFrame({"customer_id": ["u0", "u0"] + [f"u{i}" for i in range(1, 12)],
                        "order_date": ["2026-01-05"] * 13, "amount": [10.0] * 13})
    df = data.clean_upload(raw)
    assert (df["customer_id"] == "u0").sum() == 2 and not df.attrs["notes"]

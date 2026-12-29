"""The overview page and README quote these sample-shop results. Fail if the engine stops producing them."""
import re
from pathlib import Path

import pytest

import data
import playbook as pb
import segment_engine as se

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
TYPE_OF = {"Champions": "champion", "Loyal regulars": "loyal", "Big spenders": "big_spender", "New customers": "new",
           "At-risk loyalists": "at_risk", "Lapsed customers": "hibernating", "Occasional shoppers": "occasional"}


def test_misplaced_customers_match_the_published_numbers():
    orders = data.make_sample()
    rfm = se.rfm_table(orders, data.SAMPLE_SNAPSHOT)
    X, _, _ = se.features(rfm)
    km = se.kmeans(X, se.choose_k(X)[0])
    names = [p.name for p in pb.name_clusters(pb.cluster_profiles(rfm, km.labels), rfm)]
    found = rfm.index.to_series().map(dict(zip(rfm.index, (TYPE_OF[names[i]] for i in km.labels))))
    truth = orders.groupby("customer_id")["true_type"].first().reindex(rfm.index)
    wrong = found != truth
    assert (int(wrong.sum()), len(rfm)) == (395, 4000) and "395 of 4,000" in PAGE
    assert rfm["monetary"][wrong].sum() / rfm["monetary"].sum() == pytest.approx(0.053, abs=0.0005)
    assert int(((truth == "hibernating") & (found == "occasional")).sum()) == 238
    assert int(((truth == "at_risk") & (found == "occasional")).sum()) == 26


def test_top_20_share_is_in_the_html_not_counted_up_from_zero():
    share = se.top_share(se.rfm_table(data.make_sample(), data.SAMPLE_SNAPSHOT)["monetary"])
    assert re.search(r'id="share">([^<]+)<', PAGE).group(1) == f"{share:.0%}"
    assert '$("share")' not in PAGE


def test_persona_text_uses_the_chosen_currency():
    rfm = se.rfm_table(data.make_sample(400), data.SAMPLE_SNAPSHOT)
    persona = pb.name_clusters(pb.cluster_profiles(rfm, [0] * len(rfm)), rfm, "₹")[0]
    assert "₹" in persona.description and "$" not in persona.description

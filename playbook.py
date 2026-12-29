"""Names, descriptions and marketing playbooks for segments and clusters. Pure functions, unit-tested."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# RFM segment -> (one-line description, what to do, channel, KPI to watch)
SEGMENT_PLAYBOOK = {
    "Champions": ("Bought very recently and buy often (4+ orders).",
                  "Reward them: early access, VIP perks, ask for reviews and referrals. Don't discount.",
                  "Email + loyalty programme", "Referral rate"),
    "Loyal": ("Buy regularly and respond well to marketing.",
              "Upsell higher-value products and invite them into the loyalty programme.",
              "Email + personalised recommendations", "Average order value"),
    "Potential loyalists": ("Recent customers with a few orders: on the way to becoming loyal.",
                            "Offer membership or a second-category recommendation to build the habit.",
                            "Email + onsite personalisation", "Repeat purchase rate"),
    "New customers": ("One order, placed very recently.",
                      "Onboard well: welcome series, how-to content, a small nudge towards order two.",
                      "Welcome email flow", "Second-order rate within 60 days"),
    "Promising": ("Fairly recent, but only bought once.",
                  "Build awareness of the range; a time-limited offer on a complementary product.",
                  "Email + retargeting", "Second-order rate"),
    "Need attention": ("Average recency and frequency: could go either way.",
                       "Limited-time, personalised offers based on what they bought before.",
                       "Email + paid social", "Reactivation rate"),
    "About to sleep": ("Below-average recency and frequency: drifting away.",
                       "Share bestsellers and a modest discount before they forget you.",
                       "Email + retargeting", "Reactivation rate"),
    "Can't lose them": ("Used to buy very often but haven't for a while.",
                        "Win them back personally: call or a handwritten-style email, a generous offer, ask why.",
                        "Personal outreach + email", "Win-back rate"),
    "At risk": ("Bought often in the past, but not recently.",
                "Personalised win-back emails with renewals or helpful products; survey why they left.",
                "Email + SMS", "Win-back rate"),
    "Hibernating": ("Last order long ago, few orders, low spend.",
                    "Low-cost reactivation only: seasonal campaigns. Don't spend much here.",
                    "Email (low frequency)", "Cost per reactivation"),
}

PERSONA_PLAYBOOK = {
    "Champions": "Protect and reward: VIP perks, early access, referral asks. Never lead with discounts.",
    "Big spenders": "High-value but infrequent: premium recommendations and reminders around their purchase cycle.",
    "New customers": "Win the second order: welcome series, education, a small incentive within 30-60 days.",
    "Loyal regulars": "Grow value: cross-sell, bundles and loyalty-tier upgrades.",
    "At-risk loyalists": "Valuable and slipping away: personal win-back with a strong offer, ask what changed.",
    "Lapsed customers": "Gone quiet after a few orders: cheap, occasional seasonal reactivation only.",
    "Occasional shoppers": "Buy now and then: timely reminders, bestsellers and seasonal campaigns.",
}


@dataclass
class Persona:
    name: str
    description: str
    action: str


def _pct(value: float, population: pd.Series) -> float:
    """Mid-rank percentile (0-1): share below plus half the share tied. Robust to heavy ties (e.g. 60% one-timers)."""
    pop = population.to_numpy(dtype=float)
    return float(((pop < value).sum() + 0.5 * (pop == value).sum()) / len(pop))


def cluster_profiles(rfm: pd.DataFrame, labels) -> pd.DataFrame:
    """Median recency, frequency and spend of each cluster's members, in days / orders / money. Each value is a median
    on its own, so the combination needn't be one real customer, but unlike back-transformed centroids every value is
    a real member's value. Persona names are based on these."""
    g = rfm.assign(_k=np.asarray(labels)).groupby("_k")
    prof = g[["recency", "frequency", "monetary"]].median()
    prof["avg_order"] = g["avg_order"].median() if "avg_order" in rfm else prof["monetary"] / prof["frequency"]
    prof["customers"] = g.size()
    return prof.sort_index()


def name_clusters(profiles: pd.DataFrame, rfm: pd.DataFrame, currency: str = "$") -> list[Persona]:
    """Name each cluster from its median member, using where that member sits in the customer distribution.
    Hard guards keep names honest: a median of one order is never 'loyal', and nobody who ordered in the last
    90 days is 'at risk' or 'lapsed'."""
    aov_pop = rfm["avg_order"] if "avg_order" in rfm else rfm["monetary"] / rfm["frequency"]
    out, used = [], {}
    for _, c in profiles.iterrows():
        r = _pct(c["recency"], rfm["recency"])          # low = recent
        f = _pct(c["frequency"], rfm["frequency"])
        m = _pct(c["monetary"], rfm["monetary"])
        a = _pct(c["avg_order"], aov_pop)
        one_timer = c["frequency"] < 1.5
        recent = c["recency"] <= 30          # absolute guards keep names honest when everyone is alike
        stale = c["recency"] > 90
        if not one_timer and c["frequency"] >= 3 and r < 0.3 and f > 0.85 and m > 0.85:
            name = "Champions"
        elif a > 0.85 and f < 0.75:
            name = "Big spenders"
        elif c["frequency"] <= 2 and (r < 0.35 or recent):
            name = "New customers"
        elif not one_timer and c["frequency"] >= 2 and r < 0.5 and f >= 0.5:
            name = "Loyal regulars"
        elif c["frequency"] >= 3 and r > 0.6 and f > 0.6 and stale:
            name = "At-risk loyalists"
        elif r > 0.6 and f < 0.5 and stale:
            name = "Lapsed customers"
        else:
            name = "Occasional shoppers"
        used[name] = used.get(name, 0) + 1
        label = name if used[name] == 1 else f"{name} {used[name]}"
        orders = f"{c['frequency']:.0f} order{'s' if round(c['frequency']) != 1 else ''}"
        desc = (f"Medians: last order {c['recency']:.0f} days ago, {orders}, "
                f"{currency}{c['monetary']:,.0f} spent in total.")
        out.append(Persona(label, desc, PERSONA_PLAYBOOK[name]))
    return out


def headline_insights(scored: pd.DataFrame, summary: pd.DataFrame, top20: float) -> list[str]:
    """Three plain-English facts for the overview."""
    lines = [f"The top 20% of customers bring in <b>{top20:.0%}</b> of revenue."]
    risk = [s for s in ("At risk", "Can't lose them") if s in summary.index]
    if risk:
        share = summary.loc[risk, "revenue_share"].sum()
        n = int(summary.loc[risk, "customers"].sum())
        lines.append(f"<b>{n:,}</b> once-valuable customers are slipping away (At risk + Can't lose them): "
                     f"they account for <b>{share:.0%}</b> of past revenue.")
    one = (scored["frequency"] == 1).mean()
    if one >= 0.4:
        lines.append(f"<b>{one:.0%}</b> of customers have ordered only once, so winning the second order is the "
                     "biggest lever.")
    else:
        lines.append(f"<b>{1 - one:.0%}</b> of customers have ordered more than once (median "
                     f"{scored['frequency'].median():.0f} orders), so keeping regulars active matters more than "
                     "chasing second orders.")
    return lines

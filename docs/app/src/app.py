"""Persona Lens - customer segmentation for marketers.   Run:  streamlit run app.py"""
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data
import playbook as pb
import segment_engine as se
import ui

st.set_page_config(page_title="Persona Lens", page_icon="✨", layout="wide")
ui.inject_css()
T = ui.tokens()
S = T["series"]
PCT = st.column_config.NumberColumn(format="%.1f%%")
CURRENCIES = {"No symbol": "", "₹ Rupee": "₹", "$ Dollar": "$", "€ Euro": "€", "£ Pound": "£"}
# RFM segments are coloured by health group (the cell label carries the segment name)
GROUP = {"Champions": "grow", "Loyal": "grow", "Potential loyalists": "grow", "New customers": "new", "Promising": "new",
         "Need attention": "watch", "About to sleep": "watch", "Can't lose them": "risk", "At risk": "risk",
         "Hibernating": "lost"}
GROUP_COLOR = {"grow": T["brand"], "new": S[0], "watch": T["gold"], "risk": S[7], "lost": T["muted"]}


@st.cache_data
def load_sample() -> pd.DataFrame:
    return data.make_sample()


@st.cache_data
def analyse(orders: pd.DataFrame, snapshot) -> tuple:
    rfm = se.score_rfm(se.rfm_table(orders, snapshot))
    X, mean, std = se.features(rfm)
    try:
        best, sil, inert = se.choose_k(X)
    except ValueError:
        best, sil, inert = None, {}, {}       # too few distinct customers to cluster; RFM still works
    return rfm, X, mean, std, best, sil, inert


@st.cache_data
def cluster(X: np.ndarray, k: int) -> se.KMeansResult:
    return se.kmeans(X, k)


@st.cache_data
def cohorts(orders: pd.DataFrame, snapshot) -> pd.DataFrame:
    return se.cohort_retention(orders, snapshot=snapshot)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    ui.brand()
    ui.section("Your customers")
    source = st.radio("Data", ["Sample shop", "Upload CSV"], label_visibility="collapsed")
    orders, error, is_sample = None, None, True
    if source == "Sample shop":
        orders = load_sample()
        st.caption(data.SAMPLE_STORY)
    else:
        up = st.file_uploader("Orders CSV: customer_id, order_date, amount", type="csv",
                              help="Line-item files like the UCI Online Retail dataset also work "
                                   "(CustomerID, InvoiceNo, InvoiceDate, Quantity, UnitPrice).")
        if up is None:
            st.info("Showing the sample shop until you upload a file.", icon=":material/info:")
            orders = load_sample()
        else:
            try:
                orders = data.clean_upload(pd.read_csv(up, encoding_errors="replace"))
                is_sample = False
                for note in orders.attrs.get("notes", []):
                    st.warning(note, icon=":material/warning:")
            except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
                error = "The file is empty." if isinstance(e, pd.errors.EmptyDataError) else str(e)

    if error is None:
        st.divider()
        ui.section("Settings")
        default_snap = (data.SAMPLE_SNAPSHOT if is_sample
                        else orders["order_date"].max().normalize() + pd.Timedelta(days=1))
        snapshot = pd.Timestamp(st.date_input("Analysis date", value=default_snap.date(),
                                              min_value=orders["order_date"].min().date(),
                                              help="Recency is measured in days before this date. "
                                                   "Defaults to the day after the last order."))
        cur = "$" if is_sample else CURRENCIES[st.selectbox(
            "Currency", list(CURRENCIES), help="Only changes the symbol shown. Amounts are not converted.")]
        MONEY = st.column_config.NumberColumn(format=f"{cur}%,.0f")

if error:
    ui.hero("Something needs fixing", "Persona Lens", "Turn order history into customer personas.", [])
    st.error(error, icon=":material/error:")
    st.stop()

orders = orders[orders["order_date"] < snapshot + pd.Timedelta(days=1)]
if orders["customer_id"].nunique() < 10:
    st.error("Fewer than 10 customers ordered before the analysis date. Pick a later date.", icon=":material/error:")
    st.stop()
rfm, X, fmean, fstd, best_k, sil, inert = analyse(orders.drop(columns=["true_type", "order_id"], errors="ignore"), snapshot)

distinct = len(np.unique(np.round(X, 9), axis=0))
with st.sidebar:
    if best_k is not None:
        k_choice = st.select_slider("Number of personas", options=["Auto"] + list(range(2, min(8, distinct) + 1)),
                                    value="Auto",
                                    help=f"Auto uses the silhouette score, which suggests {best_k} for this data.")
    else:
        k_choice = "Auto"
if best_k is not None:
    k = best_k if k_choice == "Auto" else int(k_choice)
    km = cluster(X, k)
    profiles = pb.cluster_profiles(rfm, km.labels)
    personas = pb.name_clusters(profiles, rfm, cur)
    rfm["persona"] = [personas[i].name for i in km.labels]
else:
    k, km, profiles, personas = 0, None, None, []
    rfm["persona"] = "Not clustered"
summary = se.segment_summary(rfm)
revenue = rfm["monetary"].sum()
top20 = se.top_share(rfm["monetary"])
pcolor = {p.name: S[i % len(S)] for i, p in enumerate(personas)}

period = f"{orders['order_date'].min():%b %Y} to {orders['order_date'].max():%b %Y}"
ui.hero("Sample shop · synthetic" if is_sample else "Your customers", "Persona Lens",
        "Turn raw order history into customer segments, personas and a playbook for each.",
        [("Customers", f"{len(rfm):,}"), ("Orders", f"{len(orders):,}"), ("Revenue", f"{cur}{revenue:,.0f}"),
         ("Period", period)])

tabs = st.tabs([":material/insights: Overview", ":material/grid_on: RFM segments", ":material/groups: Personas",
                ":material/calendar_view_month: Cohorts", ":material/download: Export & data"])

# ------------------------------------------------------------------ overview
with tabs[0]:
    ui.insights(pb.headline_insights(rfm, summary, top20))
    repeat = (rfm["frequency"] > 1).mean()
    ui.kpi_row([
        ui.kpi("Customers", f"{len(rfm):,}", f"{len(orders):,} orders", accent=True),
        ui.kpi("Revenue", f"{cur}{revenue:,.0f}", f"{cur}{revenue / len(rfm):,.0f} per customer"),
        ui.kpi("Repeat customers", f"{repeat:.0%}", "ordered more than once"),
        ui.kpi("Orders per customer", f"{rfm['frequency'].mean():.1f}", f"median {rfm['frequency'].median():.0f}"),
    ])
    left, right = st.columns([1.35, 1], gap="medium")
    with left, st.container(border=True):
        ui.section("Who you have vs who pays", "share of customers and of revenue, by RFM segment")
        segs = list(summary.index)[::-1]
        fig = go.Figure()
        for col, name, color in [("customer_share", "Share of customers", S[0]), ("revenue_share", "Share of revenue", S[1])]:
            vals = summary.loc[segs, col]
            fig.add_bar(y=segs, x=vals, orientation="h", name=name, marker_color=color,
                        text=[f"{v:.0%}" for v in vals], textposition="outside", cliponaxis=False,
                        textfont=dict(color=T["text2"], size=11),
                        hovertemplate="%{y}: %{x:.1%}<extra>" + name + "</extra>")
        fig = ui.style(fig, 470, legend=True)
        fig.update_layout(barmode="group")
        fig.update_xaxes(tickformat=".0%", showgrid=True)
        fig.update_yaxes(showgrid=False, tickfont=dict(color=T["text2"]), ticklabelstandoff=8)
        ui.show(fig)
    with right, st.container(border=True):
        ui.section("Revenue concentration", f"top 20% of customers = {top20:.0%} of revenue")
        x, y = se.lorenz(rfm["monetary"])
        keep = np.unique(np.r_[np.arange(0, len(x), max(1, len(x) // 400)), len(x) - 1])   # always keep (1, 1)
        x20 = int(np.ceil(0.2 * len(rfm))) / len(rfm)     # same customer count that top_share uses
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=T["axis"], dash="dot", width=1.5),
                        name="If everyone spent the same", hoverinfo="skip")
        fig.add_scatter(x=x[keep], y=y[keep], mode="lines", line=dict(color=T["brand"], width=2.5),
                        fill="tonexty", fillcolor=ui.rgba(T["brand"], 0.08), name="Your customers",
                        hovertemplate="top %{x:.0%} of customers<br>%{y:.0%} of revenue<extra></extra>")
        fig.add_scatter(x=[x20], y=[top20], mode="markers+text", text=[f"  {top20:.0%}"], textposition="middle right",
                        marker=dict(size=11, color=T["brand"], line=dict(color=T["card"], width=2)),
                        textfont=dict(color=T["text1"]), hoverinfo="skip", showlegend=False)
        fig = ui.style(fig, 470, legend=True)
        fig.update_xaxes(tickformat=".0%", title="Customers, biggest spenders first", range=[0, 1])
        fig.update_yaxes(tickformat=".0%", title="Share of revenue", range=[0, 1.02])
        ui.show(fig)

# ------------------------------------------------------------------ RFM segments
with tabs[1]:
    st.markdown("Every customer gets a **Recency**, **Frequency** and **Monetary** score from 1 to 5 (5 = best). "
                "Recency and Frequency place them on the map below; each region is a segment with its own playbook.")
    st.caption("Recency and Monetary scores are quintiles (tied customers share a score). Frequency uses fixed "
               "bands: 1, 2, 3, 4-5 and 6+ orders, so one-time buyers are always F1. In very high-frequency "
               "businesses (e.g. groceries) most customers reach F5; the personas tab adapts to any business.")
    seg_names = list(summary.index)
    pick = st.segmented_control("Segment", seg_names, default="At risk" if "At risk" in seg_names else seg_names[0],
                                key="seg_pick", label_visibility="collapsed") or seg_names[0]
    left, right = st.columns([1.2, 1], gap="medium")
    with left, st.container(border=True):
        ui.section("RFM map", "rows: Frequency score · columns: Recency score · number = customers")
        counts = rfm.groupby(["F", "R"]).size()
        cells = ['<div class="rfmgrid"><div class="ax"></div>'] + [f'<div class="ax">R{r}</div>' for r in range(1, 6)]
        for f in range(5, 0, -1):
            cells.append(f'<div class="ax">F{f}</div>')
            for r in range(1, 6):
                seg = se.segment_for(r, f)
                col = GROUP_COLOR[GROUP[seg]]
                alpha = 0.34 if seg == pick else 0.13
                n = int(counts.get((f, r), 0))
                cells.append(f'<div class="cell{" sel" if seg == pick else ""}" style="background:{ui.rgba(col, alpha)}"'
                             f' title="{escape(seg)}: {n:,} customers"><span class="s">{escape(seg)}</span>'
                             f'<span class="n">{n:,}</span></div>')
        cells.append("</div><div class='axis-title'>← longer ago · Recency · more recent →</div>")
        ui.html("".join(cells))
    with right:
        row = summary.loc[pick]
        desc, action, channel, kpi_name = pb.SEGMENT_PLAYBOOK[pick]
        ui.html(f'<div class="play"><h4>{escape(pick)}</h4><div class="desc">{escape(desc)}</div>'
                f'<div class="row"><span>Customers</span><b>{int(row.customers):,} ({row.customer_share:.0%})</b></div>'
                f'<div class="row"><span>Revenue</span><b>{cur}{row.revenue:,.0f} ({row.revenue_share:.0%})</b></div>'
                f'<div class="row"><span>Typical last order</span><b>{row.recency:.0f} days ago</b></div>'
                f'<div class="row"><span>Typical orders</span><b>{row.frequency:.0f}</b></div>'
                f'<div class="row"><span>Typical order value</span><b>{cur}{row.avg_order:,.0f}</b></div>'
                f'<div class="row"><span>Channel</span><b>{escape(channel)}</b></div>'
                f'<div class="row"><span>KPI to watch</span><b>{escape(kpi_name)}</b></div>'
                f'<div class="do"><b>What to do:</b> {escape(action)}</div></div>')
    with st.container(border=True):
        ui.section("All segments")
        tbl = summary.reset_index().rename(columns={"rfm_segment": "Segment", "customers": "Customers",
                                                    "revenue": "Revenue", "recency": "Median days since order",
                                                    "frequency": "Median orders", "avg_order": "Median order value"})
        tbl["Share of customers"] = tbl.pop("customer_share") * 100
        tbl["Share of revenue"] = tbl.pop("revenue_share") * 100
        st.dataframe(tbl, hide_index=True, width="stretch",
                     column_config={"Revenue": MONEY, "Median order value": MONEY,
                                    "Share of customers": PCT, "Share of revenue": PCT})

# ------------------------------------------------------------------ personas
with tabs[2]:
    if best_k is None:
        st.info("These customers are too few or too similar to split into personas. The RFM segments still work.",
                icon=":material/info:")
    else:
        auto_note = f"Auto picked **{best_k}** using the silhouette score" if k_choice == "Auto" else \
            f"You chose **{k}** (the silhouette score suggests {best_k})"
        st.markdown(f"Machine-learned personas: K-Means clustering on log-scaled Recency, Frequency and Monetary value. "
                    f"{auto_note}. Change it in the sidebar.")
        sizes = np.bincount(km.labels, minlength=k)
        rev = rfm.groupby("persona")["monetary"].sum()
        cards = []
        for i, p in enumerate(personas):
            share_c, share_r = sizes[i] / len(rfm), rev.get(p.name, 0) / revenue
            cards.append(f'<div class="pcard" style="--c:{pcolor[p.name]}"><div class="top"><span class="dot"></span>'
                         f'<span class="nm">{escape(p.name)}</span><span class="sz">{sizes[i]:,} customers</span></div>'
                         f'<div class="desc">{escape(p.description)}</div>'
                         f'<div class="lbl"><span>Customers</span><span>{share_c:.0%}</span></div>'
                         f'<div class="bar"><i style="width:{share_c * 100:.1f}%"></i></div>'
                         f'<div class="lbl"><span>Revenue</span><span>{share_r:.0%}</span></div>'
                         f'<div class="bar"><i style="width:{share_r * 100:.1f}%"></i></div>'
                         f'<div class="act">{escape(p.action)}</div></div>')
        ui.html(f'<div class="pgrid">{"".join(cards)}</div>')

        with st.container(border=True):
            ui.section("Persona profiles", "median member of each persona")
            cols = st.columns(3)
            names = [p.name for p in personas]
            for col, (metric, title, fmt, prefix) in zip(cols, [("recency", "Days since last order", "{:.0f}", ""),
                                                               ("frequency", "Orders", "{:.1f}", ""),
                                                               ("monetary", "Total spend", "{:,.0f}", cur)]):
                vals = profiles[metric].to_numpy()
                fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color=[pcolor[n] for n in names],
                                       text=[prefix + fmt.format(v) for v in vals], textposition="outside", cliponaxis=False,
                                       textfont=dict(color=T["text2"], size=11),
                                       hovertemplate="%{y}: " + prefix + "%{x:,.1f}<extra></extra>"))
                fig = ui.style(fig, 60 + 38 * k)
                fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=T["text2"]), ticklabelstandoff=6,
                                 showticklabels=(metric == "recency"))
                fig.update_xaxes(showticklabels=False, showgrid=False, title=title)
                with col:
                    ui.show(fig)

        left, right = st.columns([1.5, 1], gap="medium")
        with left, st.container(border=True):
            focus = st.selectbox("Highlight a persona", names, index=0, key="focus")
            ui.section("Every customer", "each dot is a customer · highlighted: " + focus)
            sel = rfm["persona"] == focus
            fig = go.Figure()
            fig.add_scattergl(x=rfm.loc[~sel, "recency"], y=rfm.loc[~sel, "monetary"], mode="markers", name="Others",
                              marker=dict(size=5, color=T["neutral"], opacity=0.55), hoverinfo="skip")
            fig.add_scattergl(x=rfm.loc[sel, "recency"], y=rfm.loc[sel, "monetary"], mode="markers", name=focus,
                              marker=dict(size=6, color=pcolor[focus], opacity=0.85,
                                          line=dict(width=0.5, color=T["card"])),
                              customdata=np.c_[rfm.index[sel], rfm.loc[sel, "frequency"]],
                              hovertemplate="%{customdata[0]}<br>%{x} days · %{customdata[1]} orders · " + cur + "%{y:,.0f}<extra></extra>")
            fig = ui.style(fig, 380, legend=True)
            fig.update_xaxes(title="Days since last order")
            fig.update_yaxes(title="Total spend", type="log", tickprefix=cur)
            ui.show(fig)
        with right, st.container(border=True):
            ui.section("How many personas?", "silhouette score: higher = better separated")
            ks = list(sil)
            fig = go.Figure(go.Bar(x=[str(x) for x in ks], y=[sil[x] for x in ks],
                                   marker_color=[T["brand"] if x == best_k else T["neutral"] for x in ks],
                                   text=[f"{sil[x]:.2f}" for x in ks], textposition="outside", cliponaxis=False,
                                   textfont=dict(color=T["text2"]), hovertemplate="k = %{x}: %{y:.3f}<extra></extra>"))
            fig = ui.style(fig, 300)
            fig.update_xaxes(title="Number of personas (k)", showgrid=False)
            fig.update_yaxes(title="Silhouette", rangemode="tozero")
            ui.show(fig)
            best_s = sil[best_k]
            strength = ("strong" if best_s > 0.7 else "reasonable" if best_s > 0.5 else "weak" if best_s > 0.25
                        else "no substantial")
            st.caption(f"Suggested: k = {best_k} (silhouette {best_s:.2f}: {strength} structure on the Kaufman & "
                       "Rousseeuw scale, which is typical for customer data, where groups blend into each other). "
                       "Treat personas as useful summaries, not hard boundaries, and try neighbouring values.")
        with st.expander("Persona table and method"):
            prof = profiles[["recency", "frequency", "monetary"]].copy()
            prof.insert(0, "Persona", names)
            prof["Customers"] = sizes
            st.dataframe(prof.rename(columns={"recency": "Days since order", "frequency": "Orders", "monetary": "Spend"}),
                         hide_index=True, width="stretch",
                         column_config={"Spend": MONEY, "Days since order": st.column_config.NumberColumn(format="%.0f"),
                                        "Orders": st.column_config.NumberColumn(format="%.1f")})
            st.markdown("- **Features:** log(1 + x) of recency, frequency and monetary, then standardised (raw values are "
                        "very skewed and on different scales).\n"
                        "- **Clustering:** K-Means with k-means++ seeding, best of 10 restarts, fixed seed (repeatable).\n"
                        "- **Choosing k:** mean silhouette over k = 3 to 7 on a 2,000-customer sample.\n"
                        "- **Names and profiles:** based on each persona's *median member*, placed in the customer "
                        "distribution with mid-rank percentiles and named by rule, with guards (a median of one order "
                        "is never called loyal; recent customers are never called at risk).")

# ------------------------------------------------------------------ cohorts
with tabs[3]:
    ret = cohorts(orders[["customer_id", "order_date"]], snapshot)
    st.markdown("Each row is a **cohort**: customers whose first order was in that month. Cells show the share who "
                "ordered again *k* months later. Blank cells are months that haven't happened yet.")
    months = [c for c in ret.columns if c != "customers" and c > 0]
    if ret.empty or not months:
        st.info("Not enough complete months yet to measure retention (needs at least two months of orders before "
                "the analysis date).", icon=":material/info:")
    else:
        z = ret[months].to_numpy() * 100
        labels = [f"{c:%b %Y} · {n:,}" for c, n in zip(ret.index.to_timestamp(), ret["customers"])]
        with st.container(border=True):
            ui.section("Retention by cohort", "% of the cohort ordering in month +k")
            steps = T["seq"]
            fig = go.Figure(go.Heatmap(
                z=z, x=[f"+{m}" for m in months], y=labels, zmin=0, zmax=max(5, np.nanmax(z) if np.isfinite(z).any() else 5),
                colorscale=[[i / (len(steps) - 1), c] for i, c in enumerate(steps)], xgap=2, ygap=2, showscale=False,
                text=np.where(np.isnan(z), "", np.vectorize(lambda v: f"{v:.0f}%")(np.nan_to_num(z))),
                texttemplate="%{text}", textfont=dict(size=11),
                hovertemplate="%{y}<br>month %{x}: %{z:.1f}%<extra></extra>"))
            fig = ui.style(fig, 90 + 24 * len(labels))
            fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=T["text2"], family=ui.MONO, size=11))
            fig.update_xaxes(showgrid=False, side="top", title="Months after first order", dtick=1)
            ui.show(fig)
        w = ret["customers"]
        avg = [(ret[m] * w).sum() / w[ret[m].notna()].sum() * 100 for m in months]
        pct_txt = lambda i: f"{avg[i]:.0f}%" if len(avg) > i and np.isfinite(avg[i]) else "-"  # noqa: E731
        ui.kpi_row([
            ui.kpi("Back next month", pct_txt(0), "of new customers, weighted average", accent=True),
            ui.kpi("Back in month 3", pct_txt(2), "ordered in the third month"),
            ui.kpi("Back in month 6", pct_txt(5), "ordered in the sixth month"),
            ui.kpi("Cohorts", f"{len(ret)}", "months of first orders"),
        ])

# ------------------------------------------------------------------ export
with tabs[4]:
    out = rfm.reset_index().rename(columns={"index": "customer_id"})
    out = out[["customer_id", "recency", "frequency", "monetary", "R", "F", "M", "rfm_segment", "persona",
               "first_order", "last_order"]].rename(columns={"recency": "days_since_last_order", "frequency": "orders",
                                                             "monetary": "total_spend"})
    with st.container(border=True):
        ui.section("Download", "ready to import into your email or CRM tool")
        d1, d2 = st.columns(2)
        d1.download_button("Customers with segments (CSV)", out.to_csv(index=False), "persona_lens_customers.csv",
                           "text/csv", icon=":material/download:", width="stretch", type="primary")
        d2.download_button("Sample order file (CSV)", load_sample().drop(columns=["true_type"]).to_csv(index=False),
                           "persona_lens_sample_orders.csv", "text/csv", icon=":material/dataset:", width="stretch")
        st.dataframe(out.head(12), hide_index=True, width="stretch",
                     column_config={"total_spend": MONEY, "first_order": st.column_config.DateColumn(),
                                    "last_order": st.column_config.DateColumn()})
    with st.container(border=True):
        ui.section("Upload format", "one row per order, or one row per order line")
        st.markdown("| Column | Required | Also accepted |\n|---|---|---|\n"
                    "| `customer_id` | yes | `customer`, `CustomerID`, `client_id`, `user_id` |\n"
                    "| `order_date` | yes | `date`, `InvoiceDate`, `purchase_date`, `created_at` |\n"
                    "| `amount` | yes* | `revenue`, `total`, `value`, `sales` |\n"
                    "| `order_id` | no | `InvoiceNo`, `invoice`, `transaction_id` |\n\n"
                    "\\* Or `Quantity` and `UnitPrice`, which are multiplied and summed per invoice. This means the "
                    "public **UCI Online Retail** dataset works as-is: cancelled invoices (starting with C), "
                    "returns and rows without a customer are removed and reported.")

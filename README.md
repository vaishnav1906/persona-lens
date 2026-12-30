# Persona Lens · customer segmentation for marketers

**Who are your customers, really?** Persona Lens turns raw order history into RFM segments, machine-learned
personas, cohort retention and a marketing playbook for every group, then exports each customer with their segment
for your email or CRM tool.

**▶ Try it:** https://persona-lens-flax.vercel.app/app/  ·  **Overview:** https://persona-lens-flax.vercel.app

It runs entirely in your browser (Python compiled to WebAssembly via [stlite](https://github.com/whitphx/stlite)), so
uploaded files never leave your machine. The first visit downloads Python and takes a few seconds.

<p align="center">
  <a href="docs/media/demo.mp4"><img src="docs/media/demo.gif" alt="Persona Lens in use" width="760"></a><br>
  <a href="docs/media/demo.mp4"><b>▶ Watch the full demo video</b></a>
</p>

![Personas: seven machine-learned customer types with a playbook each](docs/screens/personas-light.jpg)

<table>
  <tr>
    <td width="50%"><img src="docs/screens/overview-light.jpg" alt="Overview with insights and revenue concentration"><br><sub><b>Overview</b>: what stands out, who you have vs who pays, revenue concentration</sub></td>
    <td width="50%"><img src="docs/screens/rfm-dark.jpg" alt="RFM map and segment playbook, dark mode"><br><sub><b>RFM segments</b> (dark mode): ten segments on one map, each with a playbook</sub></td>
  </tr>
  <tr>
    <td><img src="docs/screens/cohorts-light.jpg" alt="Cohort retention heatmap"><br><sub><b>Cohorts</b>: who comes back, and when</sub></td>
    <td><img src="docs/screens/export-light.jpg" alt="Export with download and upload format"><br><sub><b>Export</b>: every customer with segment and persona, ready for a CRM</sub></td>
  </tr>
</table>

## What it does
| Tab | What you get |
|---|---|
| **Overview** | Three plain-English insights, KPIs, share of customers vs revenue per segment, a Lorenz curve (top 20% = 54% of revenue in the sample) |
| **RFM segments** | Recency, Frequency and Monetary scores 1-5, a 5×5 R×F map with ten named segments, and a playbook per segment (what to do, channel, KPI to watch) |
| **Personas** | K-Means personas named automatically (Champions, Big spenders, At-risk loyalists, ...), with customer and revenue share, median member, action, a silhouette chart for choosing k, and a customer map |
| **Cohorts** | Monthly retention heatmap and average return rates |
| **Export & data** | Customers with R, F, M, segment and persona as CSV; the upload format |

**Input:** the built-in sample shop, or a CSV with one row per order (`customer_id`, `order_date`, `amount`), or one row
per order line. The public **UCI Online Retail** dataset (`CustomerID`, `InvoiceNo`, `InvoiceDate`, `Quantity`,
`UnitPrice`) works as-is.

## Method (and why)
| Step | Method | Why |
|---|---|---|
| Recency & Monetary scores | Quintiles from average percentile rank | Tied customers always share a score (the usual `rank(method="first")` trick splits identical customers) |
| Frequency score | Fixed bands: 1, 2, 3, 4-5, 6+ orders | Order counts are heavily tied (often 40-70% one-timers); percentile scoring would give one-timers F=2 and empty "New customers" |
| Segments | Standard R×F map, 10 segments | Every one of the 25 cells maps to exactly one segment (tested) |
| Personas | K-Means on log(1+x), standardised R, F, M; k-means++, best of 10, seeded | RFM values are skewed and on different scales |
| Choosing k | Mean silhouette over k = 3-7 | Reported on the Kaufman & Rousseeuw scale; the sample's 0.42 is "weak" structure, typical for customers who blend into each other, so personas are presented as summaries, not hard boundaries |
| Names | From each persona's median member, mid-rank percentiles, ordered rules + guards | A median of one order is never "loyal"; nobody who ordered in the last 90 days is "at risk" |
| Cohorts | Monthly first-order cohorts, complete months only | A half-observed month would bias retention down |
| Uploads | One day/month convention per column, local wall time kept, cancellations (C-invoices), returns, missing customers and duplicate lines removed and reported | Real exports are messy; nothing is dropped silently |

No scikit-learn at runtime (it would slow the browser version down): K-Means, silhouette and the adjusted Rand index are
hand-written and checked against scikit-learn.

## How it was validated
- **50 automated tests** (`python -m pytest -q`): RFM worked by hand, K-Means vs scikit-learn (inertia at least as good,
  adjusted Rand > 0.98), silhouette identical to scikit-learn to 9 decimals, k-selection on separated groups, cohorts by
  hand, upload edge cases, and a headless run of the whole app.
- **Recovery of known structure:** the sample has 7 planted customer types. The silhouette picks **k = 7**, agreement
  with the truth is **ARI 0.75**, and all seven personas are named after the type they mostly contain.
- **What the misses cost:** 395 of the 4,000 sample customers (9.9%, holding 5.3% of revenue) land in a persona that is
  not their planted type. Of those, 238 are lapsed customers read as occasional shoppers, who would get routine reminders
  instead of low-cost reactivation, and 26 are at-risk customers who would miss the win-back offer. A test checks these counts.
- **Independent review, two rounds:** a critical review found real issues that the sample hid. One-timer clusters were
  named "Loyal" on one-timer-heavy shops, F=1 disappeared with heavy ties, any order ID starting with "C" was treated as
  a cancellation, ISO and day-first dates could be swapped, timezone stamps crashed the app, and some edge cases
  crashed. All of these were fixed with regression tests built from the reviewer's own counter-examples.
- **End-to-end browser tests** (Playwright, 23 checks): every tab, segment picking, changing k, the CSV download, and
  eight messy uploads (UCI line items with cancellations, returns and duplicates; day-first dates; timezones; a single
  month; identical customers; too few customers; a wrong file), plus mobile light and dark mode with no console errors.

## Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project structure
| Path | Purpose |
|---|---|
| `segment_engine.py` | RFM, K-Means, silhouette, ARI, cohorts, revenue concentration (NumPy + pandas) |
| `playbook.py` | Persona naming, segment and persona playbooks, insights |
| `data.py` | Sample shop and upload cleaning (incl. UCI Online Retail) |
| `app.py`, `ui.py`, `.streamlit/config.toml` | Streamlit app, design system, light/dark theme |
| `tests/` | Engine, data/playbook, app smoke and web-sync tests |
| `docs/index.html` | Scroll-animated overview page (the "constellation") |
| `docs/app/` | In-browser build (stlite); refresh with `python scripts/build_web.py` |
| `scripts/screenshots.py` | Regenerates the screenshots with Playwright |

## Limitations
- RFM ignores *what* people buy; product affinity would need basket analysis.
- Personas are summaries of customers who blend into each other, not hard boundaries (see the silhouette note).
- Frequency bands suit typical retail; very high-frequency businesses (e.g. groceries) push most customers into F5.
- The sample shop is synthetic and in US dollars. For uploads, pick the currency symbol in the sidebar; amounts are never
  converted.

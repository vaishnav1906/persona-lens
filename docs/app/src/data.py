"""Sample shop data and CSV parsing.

Accepted uploads (one row per order, or one row per order line):
  * Simple:  customer_id, order_date, amount
  * Line items (e.g. the UCI "Online Retail" dataset): CustomerID, InvoiceNo, InvoiceDate, Quantity, UnitPrice.
    Lines are summed per invoice. Cancelled invoices (InvoiceNo starting with "C") and returns (negative quantity)
    are excluded and reported. Exact duplicate rows are removed.
Common aliases (customer, client, date, invoice_date, revenue, total, value, ...) are recognised.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

ALIASES = {
    "customer_id": ["customer_id", "customerid", "customer", "client_id", "client", "user_id", "userid", "buyer_id"],
    "order_date": ["order_date", "date", "invoicedate", "invoice_date", "orderdate", "purchase_date", "timestamp",
                   "created_at"],
    "amount": ["amount", "revenue", "total", "value", "order_value", "sales", "price_total", "gross"],
    "order_id": ["order_id", "invoiceno", "invoice", "invoice_no", "orderid", "transaction_id"],
    "quantity": ["quantity", "qty", "units"],
    "unit_price": ["unitprice", "unit_price", "price"],
}
SAMPLE_SNAPSHOT = pd.Timestamp("2026-11-01")
SAMPLE_STORY = ("An online sneaker shop: about 4,000 customers and 2 years of orders "
                "(Nov 2024 to Oct 2026), in US dollars. Synthetic data with seven built-in customer types.")

# persona: share, orders (lo, hi), days since last order (lo, hi), typical order value
PERSONAS = {
    "champion":    (0.08, (8, 20), (1, 30), 95),
    "loyal":       (0.15, (4, 10), (10, 75), 70),
    "big_spender": (0.05, (2, 4), (20, 160), 320),
    "new":         (0.12, (1, 2), (1, 55), 65),
    "at_risk":     (0.15, (5, 12), (130, 300), 75),
    "hibernating": (0.20, (1, 3), (220, 600), 50),
    "occasional":  (0.25, (2, 4), (60, 220), 60),
}


def make_sample(n_customers: int = 4000, seed: int = 7) -> pd.DataFrame:
    """Synthetic order history with planted customer types (kept in a 'true_type' column for validation)."""
    rng = np.random.default_rng(seed)
    start = SAMPLE_SNAPSHOT - pd.Timedelta(days=730)
    names = list(PERSONAS)
    shares = np.array([PERSONAS[n][0] for n in names])
    types = rng.choice(names, size=n_customers, p=shares / shares.sum())
    rows = []
    for cid, t in enumerate(types, start=10001):
        _, (olo, ohi), (rlo, rhi), aov = PERSONAS[t]
        k = int(rng.integers(olo, ohi + 1))
        last = SAMPLE_SNAPSHOT - pd.Timedelta(days=int(rng.integers(rlo, rhi + 1)))
        span = 60 if t == "new" else int(rng.integers(120, 700))
        first = max(start, last - pd.Timedelta(days=span))
        days = np.sort(rng.integers(0, max((last - first).days, 1), size=k - 1)) if k > 1 else np.array([], int)
        dates = [first + pd.Timedelta(days=int(d)) for d in days] + [last]
        if t == "new":
            dates = [last - pd.Timedelta(days=int(d)) for d in sorted(rng.integers(0, 40, size=k - 1))] + [last]
        for d in dates:
            rows.append((f"C{cid}", d + pd.Timedelta(hours=int(rng.integers(8, 22))),
                         round(float(rng.lognormal(np.log(aov) - 0.08, 0.4)), 2), t))
    df = pd.DataFrame(rows, columns=["customer_id", "order_date", "amount", "true_type"])
    df = df.sort_values("order_date").reset_index(drop=True)
    df.insert(0, "order_id", [f"O{100000 + i}" for i in range(len(df))])
    return df


def _find(cols, key):
    norm = {str(c).strip().lower().replace(" ", "_"): c for c in cols}
    for alias in ALIASES[key]:
        if alias in norm:
            return norm[alias]
    return None


SLASH = re.compile(r"^\s*(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4}|\d{2})(?!\d)(.*)$")
TZ_SUFFIX = re.compile(r"(Z|[+-]\d{2}:?\d{2})$")


def parse_dates(values: pd.Series) -> tuple[pd.Series, str | None]:
    """Parse dates with ONE day/month convention for the whole column, never guessing row by row.

    * Slash/dot/dash dates (03/04/2026, 31.01.26) are split into parts and rebuilt as ISO with a single rule for the
      column: day-first if any first number is above 12, month-first if any second number is above 12, otherwise
      month-first with a note. A column with both is rejected.
    * ISO dates (2026-03-04) are parsed separately, so they are never affected by that rule.
    * Time-zone markers (Z, +05:00) are dropped and the local wall time kept, so an evening order stays on its day.
    """
    text = values.astype("string").str.strip()
    text = text.str.replace(TZ_SUFFIX, "", regex=True)
    parts = text.str.extract(SLASH)
    is_slash = parts[0].notna()
    note = None
    out = pd.Series(pd.NaT, index=text.index, dtype="datetime64[ns]")
    if is_slash.any():
        a, b = parts.loc[is_slash, 0].astype(int), parts.loc[is_slash, 1].astype(int)
        if (a > 12).any() and (b > 12).any():
            raise ValueError("The date column mixes day/month and month/day order. Please use one format.")
        dayfirst = bool((a > 12).any())
        day, month = (a, b) if dayfirst else (b, a)
        year = parts.loc[is_slash, 2].astype(int)
        year = year.where(year >= 100, 2000 + year)
        iso = (year.astype(str) + "-" + month.astype(str).str.zfill(2) + "-" + day.astype(str).str.zfill(2)
               + parts.loc[is_slash, 3].fillna("").str.replace("T", " ", regex=False))
        out.loc[is_slash] = pd.to_datetime(iso, errors="coerce", format="mixed")
        if dayfirst:
            note = "Dates were read as day/month (e.g. 31/01/2026)."
        elif not (b > 12).any():
            note = "Dates like 03/04/2026 were read as month/day (US style), because no day above 12 appears."
    rest = ~is_slash & text.notna()
    if rest.any():   # ISO and written-out dates ("5 Jan 2026") are unambiguous
        out.loc[rest] = pd.to_datetime(text[rest], errors="coerce", format="mixed")
    return out, note


def clean_upload(raw: pd.DataFrame) -> pd.DataFrame:
    """Return one row per order: customer_id, order_date, amount. Notes go in df.attrs['notes']."""
    if raw.empty:
        raise ValueError("The file is empty.")
    cols = list(raw.columns)
    c_cust, c_date = _find(cols, "customer_id"), _find(cols, "order_date")
    c_amt, c_order = _find(cols, "amount"), _find(cols, "order_id")
    c_qty, c_price = _find(cols, "quantity"), _find(cols, "unit_price")
    if not c_cust or not c_date:
        raise ValueError("Need a customer column and a date column (e.g. customer_id, order_date). "
                         f"Found: {', '.join(map(str, cols[:10]))}.")
    line_items = not c_amt and bool(c_qty and c_price)
    if not c_amt and not line_items:
        raise ValueError("Need an order amount column (e.g. amount) or Quantity and UnitPrice columns.")
    notes = []
    if line_items or c_order:   # identical rows are copy errors in line-item/ID files, but can be real repeat orders otherwise
        dups = raw.duplicated()
        if dups.any():
            notes.append(f"{int(dups.sum()):,} exact duplicate rows were removed.")
            raw = raw[~dups]
    df = pd.DataFrame({"customer_id": raw[c_cust], "order_date": raw[c_date]})
    if c_amt:
        df["amount"] = pd.to_numeric(raw[c_amt], errors="coerce")
    else:
        df["amount"] = pd.to_numeric(raw[c_qty], errors="coerce") * pd.to_numeric(raw[c_price], errors="coerce")
    if c_order:
        ids = raw[c_order].astype("string").str.strip()
        blank = ids.isna() | ids.eq("")
        if blank.any():
            notes.append(f"{int(blank.sum()):,} rows had no order ID and were treated as separate orders.")
        df["order_id"] = ids.where(~blank, "row-" + pd.Series(range(len(ids)), index=ids.index).astype(str))

    n0 = len(df)
    missing_cust = df["customer_id"].isna() | df["customer_id"].astype("string").str.strip().isin(["", "nan", "None"])
    if missing_cust.any():
        notes.append(f"{int(missing_cust.sum()):,} rows without a customer ID were skipped.")
    df = df[~missing_cust].copy()
    df["customer_id"] = df["customer_id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)

    try:
        parsed, date_note = parse_dates(df["order_date"])
    except (ValueError, TypeError) as e:
        raise ValueError(str(e) if "date column" in str(e) else "Couldn't read the dates. Use a format like 2026-03-31.")
    if date_note:
        notes.append(date_note)
    bad_dates = parsed.isna()
    if bad_dates.mean() > 0.5:
        raise ValueError("Most dates couldn't be read. Use a format like 2026-03-31 or 03/31/2026 14:05.")
    if bad_dates.any():
        notes.append(f"{int(bad_dates.sum()):,} rows with unreadable dates were skipped.")
    df["order_date"] = parsed
    df = df[~bad_dates]

    if line_items and "order_id" in df:   # UCI-style cancellations: invoice numbers like C536379
        cancelled = df["order_id"].str.match(r"^C\d+$")
        if cancelled.any():
            notes.append(f"{int(cancelled.sum()):,} rows from cancelled invoices were excluded.")
        df = df[~cancelled]
    bad_amt = df["amount"].isna() | (df["amount"] <= 0)
    if bad_amt.any():
        notes.append(f"{int(bad_amt.sum()):,} rows with a missing, zero or negative amount (returns) were excluded.")
    df = df[~bad_amt]

    if "order_id" in df:   # line items -> one row per order
        df = (df.groupby(["customer_id", "order_id"], as_index=False)
                .agg(order_date=("order_date", "min"), amount=("amount", "sum")))
    if df.empty:
        raise ValueError("No usable orders left after cleaning.")
    if df["customer_id"].nunique() < 10:
        raise ValueError(f"Only {df['customer_id'].nunique()} customers. Segmentation needs at least 10.")
    out = df[["customer_id", "order_date", "amount"]].sort_values("order_date").reset_index(drop=True)
    out.attrs["notes"] = notes
    out.attrs["rows_in"] = n0
    return out

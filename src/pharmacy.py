"""15-day cycles, batches, expiry, reorder, reconciliation and privacy. Pure pandas, no Streamlit."""
from __future__ import annotations

import difflib
import re

import numpy as np
import pandas as pd

from . import cleaner, detector

CALENDAR = "Calendar halves (1-15, 16-end)"
ROLLING = "15-day windows ending on the latest date"
EXPIRY_BUCKETS = ["Expired", "<=30d", "<=60d", "<=90d", ">90d", "Unknown"]


# ------------------------------------------------------------- 15-day periods
def period_table(dates: pd.Series, mode: str = CALENDAR) -> pd.DataFrame:
    """Every 15-day period between the first and last transaction, including empty ones."""
    days = dates.dropna().dt.normalize()
    if days.empty:
        return pd.DataFrame(columns=["start", "end", "days", "covered_days", "complete", "label"])
    first, last = days.min(), days.max()
    if mode == ROLLING:
        count = (last - first).days // 15 + 1
        starts = [last - pd.Timedelta(days=15 * i + 14) for i in range(count)][::-1]
        ends = [s + pd.Timedelta(days=14) for s in starts]
    else:
        starts, ends = [], []
        for month in pd.period_range(first, last, freq="M"):
            a = month.to_timestamp()
            for start, end in ((a, a + pd.Timedelta(days=14)),
                               (a + pd.Timedelta(days=15), month.to_timestamp(how="end").normalize())):
                if end >= first and start <= last:
                    starts.append(start)
                    ends.append(end)
    table = pd.DataFrame({"start": starts, "end": ends})
    table["days"] = (table["end"] - table["start"]).dt.days + 1
    # A window still in progress has fewer days of data: daily rates must divide by these.
    table["covered_days"] = (table["end"].clip(upper=last) - table["start"].clip(lower=first)).dt.days + 1
    table["complete"] = (table["start"] >= first) & (table["end"] <= last)
    table["label"] = [f"{s:%d %b} – {e:%d %b %Y}" for s, e in zip(table["start"], table["end"])]
    return table


def assign_periods(data: pd.DataFrame, periods: pd.DataFrame) -> pd.Series:
    """Period index per row from the transaction date (never the expiry date)."""
    days = data["date"].dt.normalize()
    index = np.searchsorted(periods["start"].to_numpy(), days.to_numpy(), side="right") - 1
    return pd.Series(np.where(days.notna(), index, -1), index=data.index)


def fortnights(data: pd.DataFrame, mode: str = CALENDAR) -> dict | None:
    """Per-period product totals (net of returns) and a summary row per period."""
    dated = data.dropna(subset=["date"])
    if dated.empty:
        return None
    periods = period_table(dated["date"], mode)
    dated = dated.assign(period=assign_periods(dated, periods))
    grid = dated.groupby(["period", "product_name"])[["quantity", "revenue"]].sum()
    index = range(len(periods))
    products = sorted(dated["product_name"].unique())
    qty = grid["quantity"].unstack(fill_value=0).reindex(index=index, columns=products, fill_value=0).T
    rev = grid["revenue"].unstack(fill_value=0).reindex(index=index, columns=products, fill_value=0).T
    first_sale = dated[~dated["is_return"]].groupby("product_name")["date"].min().dt.normalize()

    rows = []
    for i, period in periods.iterrows():
        active = pd.DataFrame({"product": products, "quantity": qty[i].to_numpy(), "revenue": rev[i].to_numpy()})
        active = active[active["quantity"] > 0]
        known = int((first_sale <= period["end"]).sum())
        row = {**period.to_dict(), "active": len(active), "dormant": max(known - len(active), 0),
               "units": float(qty[i].sum()), "revenue": float(rev[i].sum())}
        for metric, other, tag in (("quantity", "revenue", "qty"), ("revenue", "quantity", "rev")):
            # ties: the other measure decides, then the name
            ordered = active.sort_values([metric, other, "product"], ascending=[False, False, True])
            low = active.sort_values([metric, other, "product"], ascending=[True, True, True])
            row[f"top_{tag}"] = ordered["product"].iloc[0] if len(active) else None
            row[f"top_{tag}_value"] = float(ordered[metric].iloc[0]) if len(active) else 0.0
            row[f"low_{tag}"] = low["product"].iloc[0] if len(active) else None
            row[f"low_{tag}_value"] = float(low[metric].iloc[0]) if len(active) else 0.0
            row[f"mean_{tag}"] = float(active[metric].mean()) if len(active) else 0.0
            row[f"median_{tag}"] = float(active[metric].median()) if len(active) else 0.0
        rows.append(row)
    return {"periods": periods, "summary": pd.DataFrame(rows), "qty": qty, "rev": rev}


def movers(result: dict, previous: int, current: int) -> pd.DataFrame:
    """Change between two periods. Rates are per day because periods differ in length."""
    days = result["periods"]["covered_days"]
    out = pd.DataFrame({"product": result["qty"].index,
                        "previous_units": result["qty"][previous].to_numpy(float),
                        "current_units": result["qty"][current].to_numpy(float),
                        "previous_revenue": result["rev"][previous].to_numpy(float),
                        "current_revenue": result["rev"][current].to_numpy(float)})
    out = out[(out["previous_units"] != 0) | (out["current_units"] != 0)].copy()
    out["per_day_change"] = out["current_units"] / days[current] - out["previous_units"] / days[previous]
    out["revenue_change"] = out["current_revenue"] - out["previous_revenue"]
    out["status"] = np.select([out["previous_units"] <= 0, out["current_units"] <= 0,
                               out["per_day_change"] > 0, out["per_day_change"] < 0],
                              ["New", "Stopped", "Up", "Down"], "Flat")
    return out.sort_values(["per_day_change", "product"], ascending=[False, True]).reset_index(drop=True)


def cohorts(result: dict, core_share: float = 0.75) -> pd.DataFrame:
    """'Core Formulary' = issued in at least 75% of the 15-day windows."""
    complete = result["periods"].index[result["periods"]["complete"]]
    columns = list(complete) if len(complete) >= 2 else list(result["periods"].index)
    present = result["qty"][columns] > 0
    share = present.mean(axis=1)
    total = (result["qty"] > 0).sum(axis=1)
    cohort = np.select([share >= core_share, total <= 1], ["Core Formulary", "One-off"], "Occasional")
    return pd.DataFrame({"product": share.index, "windows_active": present.sum(axis=1).to_numpy(),
                         "windows_checked": len(columns), "share_pct": (share * 100).round(1).to_numpy(),
                         "cohort": cohort})


def reorder_advice(result: dict, lead_days: int = 7, buffer_days: int = 5, cycle_days: int = 15,
                   stock: pd.Series | None = None) -> pd.DataFrame:
    """Burn rate from recent windows, nudged by the trend, times the days to be covered."""
    periods = result["periods"]
    usable = periods.index[periods["complete"]]
    columns = list(usable if len(usable) else periods.index)[-6:]
    rates = result["qty"][columns].clip(lower=0).div(periods.loc[columns, "covered_days"].to_numpy(), axis=1)
    burn = rates.iloc[:, -4:].mean(axis=1)
    if len(columns) >= 3:
        x = np.arange(len(columns)) - (len(columns) - 1) / 2
        slope = rates.to_numpy() @ x / (x ** 2).sum()
    else:
        slope = np.zeros(len(rates))
    projected = np.maximum(burn.to_numpy() + slope, 0)
    need = projected * (lead_days + buffer_days + cycle_days)
    on_hand = (stock.reindex(rates.index) if stock is not None else pd.Series(np.nan, index=rates.index)).astype(float)
    suggested = np.ceil(np.maximum(need - on_hand.fillna(0).to_numpy(), 0) - 1e-9)
    cover = np.where(projected > 0, on_hand.to_numpy() / np.where(projected > 0, projected, 1), np.nan)
    return pd.DataFrame({"product": rates.index, "burn_per_day": burn.round(2).to_numpy(),
                         "trend_per_window": np.round(slope, 3), "projected_per_day": np.round(projected, 2),
                         "stock_on_hand": on_hand.to_numpy(), "days_of_cover": np.round(cover, 1),
                         "suggested_order": suggested}).sort_values(
        ["suggested_order", "product"], ascending=[False, True]).reset_index(drop=True)


# -------------------------------------------------------------- medicine names
def normalise_key(name: str) -> str:
    text = str(name).lower()
    text = re.sub(r"\btablets?\b|\btabs\b", "tab", text)
    text = re.sub(r"\bcapsules?\b|\bcaps\b", "cap", text)
    text = re.sub(r"\bsyrup\b", "syp", text)
    text = re.sub(r"\binjection\b", "inj", text)
    text = re.sub(r"(\d)\s+(mg|mcg|ml|gm|g|iu)\b", r"\1\2", text)
    text = re.sub(r"[^a-z0-9.%/+]+|\.(?!\d)", " ", text)
    return " ".join(text.split())


def parse_aliases(text: str) -> dict[str, str]:
    """Lines of 'alias = canonical name'."""
    pairs = (line.split("=", 1) for line in text.splitlines() if "=" in line)
    return {normalise_key(a): b.strip() for a, b in pairs if a.strip() and b.strip()}


def merge_names(data: pd.DataFrame, aliases: dict | None = None, fuzzy: bool = False,
                cutoff: float = 0.92) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Unify spellings. Fuzzy mode never merges names whose strengths or forms differ."""
    aliases = aliases or {}
    counts = data["product_name"].value_counts()
    groups: dict[str, str] = {}
    mapping = {}
    for name in sorted(counts.index, key=lambda n: (-counts[n], n)):
        key = normalise_key(name)
        if key in aliases:
            mapping[name] = aliases[key]
            continue
        if key not in groups and fuzzy:
            signature = (re.findall(r"\d+(?:\.\d+)?[a-z%]*", key),
                         set(key.split()) & {"tab", "cap", "syp", "inj", "cream", "gel", "drops"})
            for close in difflib.get_close_matches(key, list(groups), n=5, cutoff=cutoff):
                other = (re.findall(r"\d+(?:\.\d+)?[a-z%]*", close),
                         set(close.split()) & {"tab", "cap", "syp", "inj", "cream", "gel", "drops"})
                if signature == other:
                    groups[key] = groups[close]
                    break
        mapping[name] = groups.setdefault(key, name)
    merged = pd.DataFrame([(a, b) for a, b in mapping.items() if a != b], columns=["original", "merged_into"])
    out = data.assign(product_name=data["product_name"].map(mapping))
    return out, merged


# ------------------------------------------------------------ batches & expiry
def has_batches(data: pd.DataFrame) -> bool:
    return "batch_no" in data and data["batch_no"].notna().any()


def has_expiry(data: pd.DataFrame) -> bool:
    return "expiry_date" in data and data["expiry_date"].notna().any()


def expiry_bucket(expiry: pd.Series, as_of) -> pd.Series:
    days = (expiry - pd.Timestamp(as_of).normalize()).dt.days
    labels = np.select([days.isna(), days < 0, days <= 30, days <= 60, days <= 90],
                       ["Unknown", "Expired", "<=30d", "<=60d", "<=90d"], ">90d")
    return pd.Series(labels, index=expiry.index)


def fefo_skips(data: pd.DataFrame) -> pd.Series:
    """Flag sales of a later-expiry batch while an earlier, unexpired batch went on selling afterwards."""
    flags = pd.Series(False, index=data.index)
    sales = data[~data["is_return"]].dropna(subset=["batch_no", "expiry_date", "date"])
    for _, lines in sales.groupby("product_name"):
        batches = lines.groupby("batch_no").agg(expiry=("expiry_date", "min"), last=("date", "max"))
        if len(batches) < 2:
            continue
        sold = lines["date"].to_numpy()[:, None]
        expiry = batches["expiry"].to_numpy()[None, :]
        older = (expiry < lines["expiry_date"].to_numpy()[:, None]) & (expiry >= sold) \
            & (batches["last"].to_numpy()[None, :] > sold)
        flags.loc[lines.index] = older.any(axis=1)
    return flags


def batch_table(data: pd.DataFrame, as_of, drift_pct: float = 15.0) -> pd.DataFrame:
    """One row per (medicine, batch) with price drift, expiry bucket and audit flags."""
    columns = ["product_name", "batch_no", "units", "revenue", "returned_units", "avg_price", "price_vs_siblings_pct",
               "earliest_expiry", "latest_expiry", "bucket", "days_to_expiry", "sold_after_expiry_units",
               "fefo_skips", "first_sale", "last_sale", "flags"]
    if not has_batches(data):
        return pd.DataFrame(columns=columns)
    frame = data.assign(batch_no=data["batch_no"].fillna("(no batch)"))
    sale = ~frame["is_return"]
    frame = frame.assign(
        _sale_qty=frame["quantity"].where(sale, 0.0), _sale_rev=frame["revenue"].where(sale, 0.0),
        _returned=(-frame["quantity"]).where(~sale, 0.0),
        _after=frame["quantity"].where(sale & (frame["date"].dt.normalize() > frame["expiry_date"]), 0.0),
        _skip=fefo_skips(frame), _price=frame["unit_price"].where(sale), _date=frame["date"].where(sale))
    out = frame.groupby(["product_name", "batch_no"], sort=True).agg(
        units=("quantity", "sum"), revenue=("revenue", "sum"), returned_units=("_returned", "sum"),
        sale_units=("_sale_qty", "sum"), sale_revenue=("_sale_rev", "sum"), list_price=("_price", "median"),
        earliest_expiry=("expiry_date", "min"), latest_expiry=("expiry_date", "max"),
        sold_after_expiry_units=("_after", "sum"), fefo_skips=("_skip", "sum"),
        first_sale=("_date", "min"), last_sale=("_date", "max")).reset_index()
    out["avg_price"] = np.where(out["sale_units"] > 0,
                                out["sale_revenue"] / out["sale_units"].replace(0, np.nan), out["list_price"])
    # compare each batch with the median of its sibling batches, not with itself
    drift = pd.Series(np.nan, index=out.index)
    for _, group in out.groupby("product_name"):
        prices = group["avg_price"].astype(float)
        for i in group.index[prices.notna()]:
            siblings = prices.drop(i).dropna()
            if len(siblings) and siblings.median():
                drift[i] = (prices[i] / siblings.median() - 1) * 100
    out["price_vs_siblings_pct"] = drift.round(1)
    out["bucket"] = expiry_bucket(out["earliest_expiry"], as_of)
    out["days_to_expiry"] = (out["earliest_expiry"] - pd.Timestamp(as_of).normalize()).dt.days
    flags = []
    for row in out.itertuples():
        found = []
        if abs(row.price_vs_siblings_pct) > drift_pct:
            found.append("Price drift")
        if row.sold_after_expiry_units > 0:
            found.append("Sold after expiry")
        if row.returned_units > 0:
            found.append("Returns")
        if row.fefo_skips > 0:
            found.append("FEFO skipped")
        if pd.notna(row.earliest_expiry) and row.earliest_expiry != row.latest_expiry:
            found.append("Conflicting expiry dates")
        flags.append(", ".join(found))
    out["flags"] = flags
    return out[columns]


def sku_batches(data: pd.DataFrame, batches: pd.DataFrame) -> pd.DataFrame:
    """Consolidated view: one row per medicine across all its batches."""
    frame = data.assign(_q=data["quantity"].where(~data["is_return"], 0.0),
                        _r=data["revenue"].where(~data["is_return"], 0.0),
                        _p=data["unit_price"].where(~data["is_return"]))
    out = frame.groupby("product_name").agg(
        units=("quantity", "sum"), revenue=("revenue", "sum"), sale_units=("_q", "sum"), sale_revenue=("_r", "sum"),
        price_min=("_p", "min"), price_max=("_p", "max"), price_std=("_p", "std")).reset_index()
    out["weighted_avg_price"] = out["sale_revenue"] / out["sale_units"].replace(0, np.nan)
    named = batches[batches["batch_no"] != "(no batch)"]
    out["batch_count"] = out["product_name"].map(named.groupby("product_name").size()).fillna(0).astype(int)
    active = named[named["bucket"] != "Expired"].groupby("product_name").size()
    out["active_batches"] = out["product_name"].map(active).fillna(0).astype(int)
    return out.drop(columns=["sale_units", "sale_revenue"]).sort_values(
        ["revenue", "product_name"], ascending=[False, True]).reset_index(drop=True)


def expiry_audit(data: pd.DataFrame, as_of) -> pd.DataFrame:
    """Sale lines that need a human look: sold after expiry."""
    if not has_expiry(data):
        return data.head(0)
    after = (~data["is_return"]) & (data["date"].dt.normalize() > data["expiry_date"])
    columns = ["date", "order_id", "product_name", "batch_no", "expiry_date", "quantity", "revenue", "source"]
    return data.loc[after, columns].sort_values("date", ascending=False)


# ------------------------------------------------------------- reconciliation
def bill_reconciliation(data: pd.DataFrame) -> dict:
    """Line sums vs bill totals vs payment splits, counting each bill-level amount once."""
    totals = {"line_revenue": float(data["revenue"].sum()), "tax": float(data["tax"].sum()),
              "discount": float(data["discount"].sum()), "payments": {}, "bill_total": None,
              "bill_basis": None, "bills_checked": 0, "bills_mismatched": 0, "mismatches": pd.DataFrame()}
    keyed = data.assign(_bill=data["source"].astype(str) + "|" + data["order_id"].astype(str)
                        if data["order_id"].notna().any() else data.index.astype(str))

    def once_per_bill(column):
        """A value repeated on every line of a bill is counted once; differing values are line amounts."""
        grouped = keyed.groupby("_bill")[column]
        multi = grouped.size() > 1
        repeated = bool(multi.any() and (grouped.nunique()[multi] <= 1).mean() >= 0.9)
        return (grouped.max() if repeated else grouped.sum(min_count=1)), repeated

    for column in cleaner.PAY_FIELDS:
        if keyed[column].notna().any():
            totals["payments"][column[4:].upper()] = float(once_per_bill(column)[0].sum())

    if keyed["bill_total"].notna().any():
        billed = keyed.groupby("_bill")["bill_total"].first().dropna()
        totals["bill_total"] = float(billed.sum())
        parts = keyed.groupby("_bill")[["revenue", "tax", "discount"]].sum()
        options = {"line amounts": parts["revenue"], "line amounts + tax": parts["revenue"] + parts["tax"],
                   "line amounts + tax - discount": parts["revenue"] + parts["tax"] - parts["discount"],
                   "line amounts - discount": parts["revenue"] - parts["discount"]}
        ok = {k: (v.reindex(billed.index) - billed).abs() <= 1.0 for k, v in options.items()}
        basis = max(ok, key=lambda k: ok[k].mean())
        computed = options[basis].reindex(billed.index)
        wrong = ~ok[basis]
        totals.update(bill_basis=basis, bills_checked=len(billed), bills_mismatched=int(wrong.sum()),
                      mismatches=pd.DataFrame({"bill": billed.index[wrong], "bill_total": billed[wrong].to_numpy(),
                                               "from_lines": computed[wrong].to_numpy()}).head(100))
    return totals


# -------------------------------------------------------------------- privacy
PII_HEADER = re.compile(r"patient|doctor|\bdr\b|staff|cashier|sales ?man|customer|party|phone|mobile|contact|"
                        r"address|e ?mail|aadhaa?r|\buhid\b|\bmrn\b|prescri")


def _linked_to_people(frame: pd.DataFrame, person: str, mapping: dict) -> list[str]:
    """Header-less details that travel with a named person: ID, age, bed, and the staff on the bill."""
    used = {v for v in mapping.values() if v}
    order = mapping.get("order_id")
    names = frame[person].astype(str).str.strip()
    if not len(names) or names.value_counts().median() < 2:
        return []
    found = []
    for column in frame.columns:
        if column == person or column in used or not re.fullmatch(r"col_\d+", str(column)):
            continue
        values = frame[column].dropna().astype(str).str.strip()
        if len(values) < 0.9 * len(frame) or values.nunique() < 2:
            continue
        # Not all(): the same person admitted twice carries two IDs.
        fixed_per_person = (values.groupby(names.loc[values.index]).nunique() == 1).mean() >= 0.95
        short_code = values.str.match(r"^([A-Za-z]{1,6}[-/]?\d{3,}|\d{1,3})$").mean() > 0.95
        staff = (bool(order) and values.nunique() <= 50 and values.str.match(r"^[A-Za-z][A-Za-z .]*$").mean() > 0.95
                 and not values.str.lower().isin(detector.PAYMENT_WORDS).any()
                 and (values.groupby(frame.loc[values.index, order].astype(str)).nunique() == 1).mean() > 0.95)
        if (fixed_per_person and short_code) or staff:
            found.append(column)
    return found


def pii_columns(frame: pd.DataFrame, mapping: dict | None = None) -> list[str]:
    """Columns that look like they hold people's details, by header or by value."""
    found = []
    for column in frame.columns:
        header = cleaner._norm(column)
        values = frame[column].dropna().astype(str).head(400).str.strip()
        by_value = len(values) > 0 and (
            values.str.match(r"(?i)(dr|mr|mrs|ms|smt|sri)(\.\s*|\s+)").mean() > 0.3
            or values.str.match(r"^(\+91[\s-]?)?[6-9]\d{9}$").mean() > 0.5
            or values.str.match(r"^[^@\s]+@[^@\s]+\.\w+$").mean() > 0.3)
        product_like = re.search(r"product|item|medicine|drug", header)
        if (PII_HEADER.search(header) and not product_like) or by_value:
            found.append(column)
    titled = [c for c in found
              if frame[c].dropna().astype(str).str.match(r"(?i)\s*(mr|mrs|ms|smt|sri)(\.|\s)").mean() > 0.3]
    if titled:
        linked = _linked_to_people(frame, titled[0], mapping or {})
        found = [c for c in frame.columns if c in found or c in linked]
    return found


def redact(data: pd.DataFrame, pii_values: set[str] = frozenset()) -> pd.DataFrame:
    """Blank the party field and any mapped value that came from a PII column."""
    out = data.copy()
    out["party"] = None
    for column in ("category", "region", "channel"):
        hit = out[column].astype(str).isin(pii_values)
        out.loc[hit, column] = "Redacted"
    return out


# -------------------------------------------------------------------- briefing
def briefing(result: dict | None, batches: pd.DataFrame, bills: dict, money,
             report_total: float | None = None) -> list[tuple[str, list[str]]]:
    sections = []
    if result is not None:
        lines = []
        for row in result["summary"].itertuples():
            if not row.active:
                lines.append(f"{row.label}: no medicines issued.")
                continue
            partial = "" if row.complete else " (partial window)"
            lines.append(f"{row.label}{partial}: highest {row.top_qty} ({row.top_qty_value:,.0f} units), "
                         f"lowest {row.low_qty} ({row.low_qty_value:,.0f}), average {row.mean_qty:,.1f} units and "
                         f"{money(row.mean_rev)} per medicine; {row.dormant} dormant.")
        sections.append(("15-day medicine summary", lines))
    notes = []
    if len(batches):
        drift = batches[batches["flags"].str.contains("Price drift")]
        expired = batches[batches["sold_after_expiry_units"] > 0]
        notes.append(f"{len(batches)} batches checked; {len(drift)} show price drift against sibling batches.")
        notes += [f"Price drift: {r.product_name} batch {r.batch_no} is {r.price_vs_siblings_pct:+.0f}%."
                  for r in drift.head(10).itertuples()]
        notes += [f"Sold after expiry: {r.product_name} batch {r.batch_no}, {r.sold_after_expiry_units:,.0f} units."
                  for r in expired.head(10).itertuples()]
    else:
        notes.append("No batch numbers in this data.")
    sections.append(("Batch discrepancies", notes))
    recon = [f"Line revenue {money(bills['line_revenue'])}, line tax {money(bills['tax'])}."]
    if bills["bill_total"] is not None:
        recon.append(f"Bill totals add to {money(bills['bill_total'])}. {bills['bills_mismatched']} of "
                     f"{bills['bills_checked']} bills differ from {bills['bill_basis']}.")
    recon += [f"{name} payments: {money(value)}." for name, value in bills["payments"].items()]
    if report_total:
        recon.append(f"Report total entered: {money(report_total)}; difference from line revenue: "
                     f"{money(bills['line_revenue'] - report_total)}.")
    sections.append(("Reconciliation", recon))
    return sections

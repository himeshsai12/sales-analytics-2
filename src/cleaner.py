"""Auto-detect columns, clean values and normalise everything to one schema."""
from __future__ import annotations

import datetime as dt
import re

import numpy as np
import pandas as pd

SYNONYMS = {
    "product_name": ["product name", "product", "item name", "item", "sku name", "product title",
                     "description", "item description", "material", "article", "goods", "sku",
                     "product code", "item code", "product id"],
    "category": ["category", "product category", "item category", "department", "product type",
                 "item group", "product group", "segment", "class"],
    "quantity": ["quantity", "qty", "units sold", "units", "quantity sold", "quantity ordered",
                 "qty sold", "volume", "pieces", "pcs", "nos", "count"],
    "unit_price": ["unit price", "price", "selling price", "price per unit", "rate", "mrp",
                   "sale price", "list price", "price each", "unit rate"],
    "revenue": ["revenue", "total revenue", "total sales", "sales amount", "net sales", "amount",
                "total amount", "line total", "net amount", "total price", "sales", "total",
                "sales value", "gross sales", "value"],
    "date": ["date", "order date", "invoice date", "sale date", "sales date", "transaction date",
             "bill date", "created at", "timestamp", "purchase date", "day"],
    "region": ["region", "state", "city", "zone", "territory", "country", "location", "area", "branch"],
    "channel": ["channel", "sales channel", "platform", "source", "marketplace", "store type", "mode of sale"],
    "order_id": ["order id", "invoice id", "invoice no", "invoice number", "order no", "order number",
                 "bill no", "receipt no", "transaction id", "invoice", "order"],
    "unit_cost": ["unit cost", "cost price", "cost per unit", "cogs per unit", "purchase price", "cost"],
    "stock": ["stock", "stock on hand", "inventory", "closing stock", "current stock", "available qty",
              "on hand", "stock qty"],
    "status": ["status", "order status", "transaction type", "txn type"],
    "tax": ["tax amount", "tax", "gst amount", "gst", "vat"],
    "batch_no": ["batch no", "batch number", "batch", "lot no", "lot number", "lot", "batch id", "batch code"],
    "expiry_date": ["expiry date", "expiry", "exp date", "exp", "exp dt", "expires on", "use before", "best before"],
    "pack_size": ["pack size", "units per pack", "pack", "packing", "conversion"],
    "pack_qty": ["pack qty", "packs", "strips", "no of packs", "strip qty"],
    "pack_rate": ["pack rate", "rate per pack", "pack price", "strip rate"],
    "discount": ["discount amount", "discount", "disc amt", "disc"],
    "bill_total": ["bill total", "bill amount", "invoice total", "bill value", "net payable", "grand total",
                   "invoice amount"],
    "pay_cash": ["cash"], "pay_card": ["card"], "pay_upi": ["upi"], "pay_bank": ["bank"],
    "pay_ip": ["ip"], "pay_op": ["op"],
    "party": ["patient name", "patient", "doctor name", "doctor", "customer name", "customer", "staff"],
}
FIELDS = list(SYNONYMS)
MISSING_TOKENS = {"", "null", "nan", "n/a", "#n/a", "na", "none", "nil", "-", "--", "\\n"}
PAY_FIELDS = ["pay_cash", "pay_card", "pay_upi", "pay_bank", "pay_ip", "pay_op"]
NUMERIC_FIELDS = {"quantity", "unit_price", "revenue", "unit_cost", "stock", "tax", "pack_size", "pack_qty",
                  "pack_rate", "discount", "bill_total", *PAY_FIELDS}
DATE_FIELDS = {"date", "expiry_date"}
CONFIDENT = 0.75
CURRENCY_SYMBOLS = ["₹", "$", "€", "£"]


def _norm(name: str) -> str:
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name))
    name = name.replace("#", " no ")
    name = re.sub(r"\(.*?\)", " ", name)
    return " ".join(re.sub(r"[^a-z0-9]+", " ", name.lower()).split())


def _name_score(column: str, field: str) -> float:
    col = _norm(column)
    if field in PAY_FIELDS:  # a payment split must be named exactly: "Cash", "Card Amt"
        word = field[4:]
        return 1.0 if col in (word, f"{word} amount", f"{word} amt") else 0.0
    best = 0.0
    for rank, synonym in enumerate(SYNONYMS[field]):
        penalty = rank * 0.004
        if col == synonym or col.replace(" ", "") == synonym.replace(" ", ""):
            score = 1.0 - penalty
            if field == "product_name" and synonym in ("product id", "item code", "product code"):
                score = 0.55
        elif re.search(rf"\b{re.escape(synonym)}\b", col):
            score = 0.7 - penalty + min(len(synonym), 20) / 200
        else:
            continue
        best = max(best, score)
    # Guard against look-alikes: "product id" is not a name, "sales rep" is not revenue.
    words = set(col.split())
    if best < 0.95:
        if field == "product_name" and words & {"id", "code", "category", "type", "price", "cost", "group"}:
            best *= 0.6
        blocked = {"id", "name", "code", "date", "rep", "person", "discount", "tax"} - \
            {"tax": {"tax"}, "discount": {"discount"}}.get(field, set())
        if field in NUMERIC_FIELDS and words & blocked:
            best = 0.0
        if field == "revenue" and words & {"qty", "quantity", "units", "cost"}:
            best = 0.0
        if field == "unit_price" and words & {"total", "cost"}:
            best = 0.0
    return best


def detect_columns(df: pd.DataFrame) -> tuple[dict[str, str | None], dict[str, float]]:
    """Return ({field: column or None}, {field: confidence 0..1})."""
    candidates = []
    for column in df.columns:
        sample = df[column].dropna().head(200)
        if sample.empty:
            continue
        numeric = to_number(sample).notna().mean()
        datelike = None
        for field in FIELDS:
            score = _name_score(column, field)
            if score <= 0:
                continue
            if field in NUMERIC_FIELDS and numeric < 0.6:
                continue
            if field in ("product_name", "category", "region", "channel") and numeric > 0.9:
                score *= 0.5
            if field in DATE_FIELDS:
                if datelike is None:
                    datelike = parse_dates(sample).notna().mean()
                if datelike < 0.6:
                    continue
            candidates.append((score, field, column))

    mapping = {f: None for f in FIELDS}
    confidence = {f: 0.0 for f in FIELDS}
    taken = set()
    for score, field, column in sorted(candidates, key=lambda c: -c[0]):
        if mapping[field] is None and column not in taken:
            mapping[field], confidence[field] = column, score
            taken.add(column)
    return mapping, confidence


def mapping_is_usable(mapping: dict) -> bool:
    return bool(mapping.get("product_name")) and bool(mapping.get("revenue") or mapping.get("unit_price"))


def needs_review(mapping: dict, confidence: dict) -> bool:
    if not mapping_is_usable(mapping):
        return True
    money = "revenue" if mapping.get("revenue") else "unit_price"
    return min(confidence["product_name"], confidence[money]) < CONFIDENT or not mapping.get("quantity")


def detect_currency(frames: list[pd.DataFrame]) -> str:
    for df in frames:
        text = " ".join(map(str, df.columns)) + " " + " ".join(str(v) for v in df.head(50).to_numpy(dtype=object).ravel())
        for symbol in CURRENCY_SYMBOLS:
            if symbol in text:
                return symbol
        for pattern, symbol in ((r"\b(INR|Rs\.?)(?![a-z])", "₹"), (r"\bUSD\b", "$"), (r"\bEUR\b", "€"), (r"\bGBP\b", "£")):
            if re.search(pattern, text, re.I):
                return symbol
    return "₹"


_NOISE = re.compile(r"\b(?:inr|usd|eur|gbp)\b|\brs\.?|[₹$€£\s]|/-$", re.I)
_UNIT_SUFFIX = re.compile(r"(?<=\d)(?:pcs|units?|nos?|kg|'s)$", re.I)


def to_number(series: pd.Series) -> pd.Series:
    """Parse '₹1,23,456.50', '(200)', '1.234,56 €', '12 pcs' and friends."""
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return series.astype(float)
    if pd.api.types.is_datetime64_any_dtype(series) or pd.api.types.is_bool_dtype(series):
        return pd.Series(np.nan, index=series.index)
    is_num = series.map(lambda v: isinstance(v, (int, float, np.number)) and not isinstance(v, bool))
    out = pd.Series(np.nan, index=series.index, dtype=float)
    out[is_num] = series[is_num].astype(float)
    # dtype=object keeps Python's regex engine on every pandas version.
    text = series[~is_num & series.notna()].astype(str).astype(object)
    if text.empty:
        return out
    text = text.map(lambda v: _UNIT_SUFFIX.sub("", _NOISE.sub("", v.strip())))
    negative = text.str.match(r"^\(.*\)$") | text.str.endswith("-")
    text = text.str.replace(r"^\((.*)\)$", r"\1", regex=True).str.replace(r"-$", "", regex=True)
    euro = text.str.match(r"^-?\d{1,3}(\.\d{3})+,\d+$|^-?\d+,\d{1,2}$")
    if euro.mean() > 0.3:  # decimal comma column
        text = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:
        text = text.str.replace(",", "", regex=False)
    valid = text.str.match(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
    values = pd.to_numeric(text.where(valid), errors="coerce")
    values[negative] = -values[negative].abs()
    out[values.index] = values
    return out


def parse_dates(series: pd.Series, dayfirst: bool = True) -> pd.Series:
    """Parse a column that may mix ISO, d/m/y, m/d/y, month names and Excel serials.

    A value with a part above 12 decides its own order; `dayfirst` only settles
    truly ambiguous values such as 03/04/2026.
    """
    def one(value):
        if isinstance(value, (dt.datetime, dt.date, np.datetime64)):
            return pd.Timestamp(value)
        if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
            if 30000 <= value <= 60000:  # Excel serial day
                return pd.Timestamp("1899-12-30") + pd.Timedelta(days=float(value))
            if 19900101 <= value <= 21001231:
                value = str(int(value))
            else:
                return pd.NaT
        text = str(value).strip()
        short = re.fullmatch(r"(0?[1-9]|1[0-2])[-/](\d{2}|20\d{2})", text)
        if short and int(short[2]) >= 20:  # MM/YY, as printed on medicine packs
            year = int(short[2]) + (2000 if len(short[2]) == 2 else 0)
            return pd.Timestamp(year=year, month=int(short[1]), day=1) + pd.offsets.MonthEnd(0)
        named = re.fullmatch(r"([A-Za-z]{3})[- /](\d{2})", text)
        if named:
            try:
                return pd.to_datetime(f"{named[1]} 20{named[2]}", format="%b %Y") + pd.offsets.MonthEnd(0)
            except ValueError:
                return pd.NaT
        if len(text) < 6 or not re.search(r"\d", text):
            return pd.NaT
        try:
            if re.fullmatch(r"\d{8}", text):
                return pd.to_datetime(text, format="%Y%m%d")
            if re.fullmatch(r"\d{5}(\.\d+)?", text):
                return one(float(text))
            parts = re.match(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})(.*)$", text)
            if parts:
                a, b, year = int(parts[1]), int(parts[2]), int(parts[3])
                year += 2000 if year < 100 else 0
                day_first = True if a > 12 else False if b > 12 else dayfirst
                day, month = (a, b) if day_first else (b, a)
                return pd.Timestamp(year=year, month=month, day=day)
            if re.match(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}", text):
                return pd.Timestamp(re.sub(r"[/.]", "-", text[:10]) + text[10:])
            if not re.search(r"[A-Za-z]{3}", text):
                return pd.NaT
            return pd.to_datetime(text, dayfirst=dayfirst)
        except (ValueError, TypeError, OverflowError):
            return pd.NaT

    def naive(value):
        stamp = one(value)
        if stamp is pd.NaT or pd.isna(stamp):
            return pd.NaT
        if stamp.tzinfo is not None:
            stamp = stamp.tz_localize(None)
        return stamp if 1990 <= stamp.year <= 2100 else pd.NaT

    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    lookup = {v: naive(v) for v in pd.unique(series.dropna())}
    return pd.to_datetime(series.map(lookup), errors="coerce")


def _text(series: pd.Series) -> pd.Series:
    def fix(v):
        if pd.isna(v):
            return None
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        v = " ".join(str(v).split())
        return None if v.lower() in MISSING_TOKENS else v
    return series.map(fix).astype(object)


def _unify_case(series: pd.Series) -> pd.Series:
    """'usb cable' and 'USB Cable' are the same product; keep the commonest spelling."""
    present = series.dropna()
    if present.empty:
        return series
    spelling = (present.groupby([present.str.casefold().rename("key"), present.rename("spelling")]).size()
                .sort_values(ascending=False).reset_index())
    best = dict(zip(spelling.iloc[::-1, 0], spelling.iloc[::-1, 1]))
    return series.map(lambda v: best.get(v.casefold(), v) if isinstance(v, str) else v)


def clean_table(df: pd.DataFrame, mapping: dict, source: str, dayfirst: bool = True,
                drop_duplicates: bool = True) -> tuple[pd.DataFrame, dict]:
    """Return one normalised table plus a data-quality report."""
    report = {"source": source, "rows_read": len(df), "blank_rows": 0, "duplicates_dropped": 0,
              "total_rows_removed": 0, "missing_product_dropped": 0, "unusable_rows_dropped": 0,
              "cancelled_dropped": 0, "values_filled": 0, "invalid_dates": 0, "return_rows": 0,
              "rows_kept": 0, "notes": []}
    if not mapping_is_usable(mapping):
        raise ValueError(f"{source}: map a product column and a revenue or unit price column.")

    before = len(df)
    df = df.dropna(how="all")
    report["blank_rows"] = before - len(df)
    if drop_duplicates:
        before = len(df)
        df = df[~df.astype(str).duplicated()]
        report["duplicates_dropped"] = before - len(df)

    out = pd.DataFrame(index=df.index)
    for field in FIELDS:
        column = mapping.get(field)
        if column and column in df.columns:
            raw = df[column]
            if field in NUMERIC_FIELDS:
                out[field] = to_number(raw)
            elif field in DATE_FIELDS:
                out[field] = parse_dates(raw, dayfirst)
                if field == "date":
                    report["invalid_dates"] = int((out[field].isna() & raw.notna()).sum())
            else:
                out[field] = _text(raw)
        else:
            out[field] = np.nan if field in NUMERIC_FIELDS else (pd.NaT if field in DATE_FIELDS else None)

    # Spreadsheet footer lines such as "Grand Total" would double every number.
    is_total = out["product_name"].fillna("").str.match(r"(?i)^(grand\s+|sub\s*)?total\b[\s:]*$")
    footer = df.astype(str).apply(lambda s: s.str.match(r"(?i)^\s*(grand\s+total|sub\s*total|total)\s*:?\s*$")).any(axis=1)
    is_total |= footer & out["product_name"].isna()
    report["total_rows_removed"] = int(is_total.sum())
    out = out[~is_total]

    missing = out["product_name"].isna()
    report["missing_product_dropped"] = int(missing.sum())
    out = out[~missing]

    status = out["status"].fillna("").str.lower()
    cancelled = status.str.contains(r"cancel|void|fail")
    report["cancelled_dropped"] = int(cancelled.sum())
    out, status = out[~cancelled].copy(), status[~cancelled]

    qty, price, rev = out["quantity"].copy(), out["unit_price"].copy(), out["revenue"].copy()
    fill = qty.isna() & rev.notna() & price.notna() & (price != 0)
    qty[fill] = (rev[fill] / price[fill]).round(2)
    filled = int(fill.sum())
    fill = qty.isna() & (rev.notna() | price.notna())
    qty[fill] = np.where(rev[fill] < 0, -1.0, 1.0)
    filled += int(fill.sum())
    if not mapping.get("quantity"):
        report["notes"].append("No quantity column: each row was counted as 1 unit.")
    fill = rev.isna() & qty.notna() & price.notna()
    rev[fill] = qty[fill] * price[fill]
    filled += int(fill.sum()) if mapping.get("revenue") else 0
    fill = price.isna() & rev.notna() & qty.notna() & (qty != 0)
    price[fill] = (rev[fill] / qty[fill]).abs()
    filled += int(fill.sum()) if mapping.get("unit_price") else 0

    returned = (qty < 0) | (rev < 0) | status.str.contains(r"return|refund")
    out["quantity"] = np.where(returned, -qty.abs(), qty)
    out["revenue"] = np.where(returned, -rev.abs(), rev)
    out["unit_price"] = price.abs()
    out["is_return"] = returned.astype(bool)

    unusable = out["revenue"].isna() | out["quantity"].isna()
    report["unusable_rows_dropped"] = int(unusable.sum())
    out = out[~unusable].copy()

    for field, default in (("region", "Unknown"), ("channel", "Unknown")):
        if mapping.get(field):
            filled += int(out[field].isna().sum())
            out[field] = out[field].fillna(default)
    if mapping.get("category"):
        filled += int(out["category"].isna().sum())

    out["source"] = source
    report["values_filled"] = filled
    report["return_rows"] = int(out["is_return"].sum())
    report["rows_kept"] = len(out)
    return out.drop(columns="status"), report


def overlap_between_sources(data: pd.DataFrame) -> list[tuple[str, str, float]]:
    """Find source pairs that largely contain the same sales (which would double-count)."""
    keys = ["order_id", "product_name", "date", "quantity", "revenue"]
    hashes = {source: set(pd.util.hash_pandas_object(
        part[keys].assign(order_id=part["order_id"].astype(str),
                          revenue=part["revenue"].astype(float).round(2),
                          quantity=part["quantity"].astype(float)), index=False))
              for source, part in data.groupby("source")}
    found = []
    names = list(hashes)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            share = len(hashes[a] & hashes[b]) / max(min(len(hashes[a]), len(hashes[b])), 1)
            if share >= 0.5:
                found.append((a, b, share * 100))
    return found


def combine(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Merge cleaned tables and reconcile names and categories across sources."""
    data = pd.concat(frames, ignore_index=True)
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["expiry_date"] = pd.to_datetime(data["expiry_date"], errors="coerce")
    data["product_name"] = _unify_case(data["product_name"])
    data["category"] = _unify_case(data["category"])
    known = data.dropna(subset=["category"]).drop_duplicates("product_name")
    lookup = dict(zip(known["product_name"], known["category"]))
    data["category"] = data["category"].fillna(data["product_name"].map(lookup)).fillna("Uncategorized")
    for field in ("region", "channel"):
        data[field] = data[field].fillna("Unknown")
    return data

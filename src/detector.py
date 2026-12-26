"""Schema and measure detection: header rows, column profiles, math identities, roles.

Offline and deterministic. Heavy checks run on samples so 100k-row files stay fast.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import cleaner

ROLES = ["product_name", "category", "quantity", "unit_price", "revenue", "tax", "date", "order_id", "channel",
         "batch_no", "expiry_date"]
MISSING = cleaner.MISSING_TOKENS
PROFILE_ROWS = 3000   # evenly spaced rows for value profiling
FORMULA_ROWS = 800    # evenly spaced rows for A*B=C checks
GROUP_ROWS = 8000     # consecutive rows for invoice-level checks
TAX_RATES = (0.05, 0.12, 0.18, 0.28, 0.10, 0.20, 0.025, 0.06, 0.09, 0.14)

HEADER_PATTERNS = {
    "product": r"product|item|medicine|drug|description|particulars?|sku|material|article|goods",
    "category": r"categor|department|dept|group|class|segment|therap",
    "party": r"doctor|^dr\b|patient|customer|party|supplier|vendor|client|sales ?man|cashier|referr|manufactur|company|mfr",
    "channel": r"channel|payment|pay ?mode|sale ?type|platform|marketplace|^mode\b|^ip$|^op$|^ip op$",
    "date": r"date|\bdt\b|\bday\b|timestamp|billed on",
    "expiry": r"\bexp|expiry|expires|valid|use by|best before",
    "batch": r"batch|\blot\b",
    "quantity": r"qty|quantity|units?\b|\bpcs\b|\bnos\b|sold",
    "price": r"price|\brate\b|\bmrp\b|selling",
    "amount": r"amount|\bamt\b|total|value|\bnet\b|revenue|sales",
    "tax": r"\btax\b|gst|\bvat\b",
    "discount": r"disc",
    "bill": r"(bill|invoice|inv) ?(total|amount|amt|value)|grand|payable|balance|paid|\bdue\b|^(cash|card|upi|credit|bank|ip|op)( amount| amt)?$",
    "id": r"\bid\b|\bno\b|number|code|barcode|hsn|batch|serial|^s ?no$|^sl\b|phone|mobile",
}
PAYMENT_WORDS = {"cash", "card", "upi", "credit", "debit", "online", "cheque", "wallet", "ip", "op", "retail",
                 "wholesale", "marketplace", "netbanking", "insurance", "paytm", "gpay", "phonepe", "pos",
                 "counter", "website", "app", "store", "cod", "credit card", "debit card", "bank transfer"}
PERSON_RE = re.compile(r"(?i)^(dr|mr|mrs|ms|smt|sri|prof)\b\.?")
PRODUCT_RE = re.compile(r"(?i)\d+\s?(mg|mcg|ml|gm|g|kg|l|iu|cm|inch|in|w|gb|mah)\b|\b(tab|tabs|cap|caps|syp|syrup|inj|cream|gel|drops|pack|box|kit|set)\b")
CODE_RE = re.compile(r"^(?=.*\d)[A-Za-z0-9/\-_.]{3,}$")


@dataclass
class Profile:
    name: str
    header: str
    null_rate: float
    unique: int
    unique_ratio: float
    numeric_ratio: float = 0.0
    date_ratio: float = 0.0
    integer_ratio: float = 0.0
    decimal_ratio: float = 0.0
    minimum: float | None = None
    maximum: float | None = None
    median: float | None = None
    skew: float = 0.0
    kind: str = "empty"  # num | text | date | empty
    semantic: str = "other"
    hints: set = field(default_factory=set)


@dataclass
class Detection:
    roles: dict        # role -> {column, confidence, role_type, reasons}
    profiles: dict     # column -> Profile
    mapping: dict      # every cleaner field -> column or None
    formulas: list     # human-readable identities that hold
    non_additive: dict  # column -> reason
    warnings: list
    signature: str
    extras: dict = field(default_factory=dict)  # bill totals and payment splits: reconciliation only

    def full_mapping(self) -> dict:
        return {**self.mapping, **self.extras}

    def confident(self, minimum: int = 60) -> bool:
        money = "revenue" if self.mapping.get("revenue") else "unit_price"
        return cleaner.mapping_is_usable(self.mapping) and min(
            self.roles["product_name"]["confidence"], self.roles[money]["confidence"]) >= minimum


# ------------------------------------------------------------------ header rows
def is_blank(value) -> bool:
    if value is None or value is pd.NaT:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    return isinstance(value, str) and value.strip().lower() in MISSING


def _cell_kind(value) -> str:
    if is_blank(value):
        return "blank"
    if isinstance(value, (dt.date, dt.datetime, np.datetime64)):
        return "date"
    if isinstance(value, (bool, int, float, np.number)):
        return "num"
    text = str(value).strip()
    if re.match(r"^\d{1,4}[-/.]\d{1,2}([-/.]\d{2,4})?([ T].*)?$|^\d{1,2}[- ][A-Za-z]{3}[- ]\d{2,4}$|^[A-Za-z]{3}[- ]\d{2,4}$|^(0?[1-9]|1[0-2])[-/]20\d{2}$", text):
        return "date"
    if re.match(r"(?i)^[(+-]?\s*(rs\.?|inr|[₹$€£])?\s*-?[\d,]*\.?\d+\s*\)?\s*(/-|%)?$", text):
        return "num"
    if re.match(r"^\d[\d.]+$", text):  # "111269.35.1": a repeated number renamed by another tool
        return "num"
    return "text"


HEADER_WORD_RE = re.compile("|".join(v for v in HEADER_PATTERNS.values()).replace("^", r"\b").replace("$", r"\b")
                            + r"|\bname\b|region|state|city|store|branch|stock|cost|invoice|order|bill|status|pack|source", re.I)


def _norm_header(value) -> str:
    return cleaner._norm(value)


def header_score(row: list, body: list[list]) -> tuple[float, list[str]]:
    """How likely is `row` to be a header for `body`? Returns (0..1, reasons)."""
    width = max([len(row)] + [len(r) for r in body[:20]])
    cells = [v for v in row if not is_blank(v)]
    if not cells:
        return 0.0, ["row is empty"]
    kinds = [_cell_kind(v) for v in cells]
    text_ratio = kinds.count("text") / len(cells)
    words = sum(bool(HEADER_WORD_RE.search(_norm_header(v))) for v, k in zip(cells, kinds)
                if k == "text" and len(str(v)) < 40) / len(cells)
    unique = len({str(v).strip().lower() for v in cells}) / len(cells)
    fill = len(cells) / width
    reasons = [f"{text_ratio:.0%} of cells are text", f"{words:.0%} contain header words"]

    repeats = contrast = compared = 0
    for i, value in enumerate(row):
        if is_blank(value):
            continue
        below = [r[i] for r in body[:40] if i < len(r) and not is_blank(r[i])]
        if not below:
            continue
        if str(value).strip().lower() in {str(v).strip().lower() for v in below}:
            repeats += 1
        below_kinds = [_cell_kind(v) for v in below]
        dominant = max(set(below_kinds), key=below_kinds.count)
        if dominant in ("num", "date"):
            compared += 1
            contrast += _cell_kind(value) == "text"
    repeat_ratio = repeats / len(cells)
    score = 0.34 * text_ratio + 0.36 * min(words * 1.5, 1) + 0.08 * unique + 0.07 * fill
    if compared:
        share = contrast / compared
        score += 0.25 * share - (0.30 if share < 0.5 else 0)
        reasons.append(f"text over a number/date column in {contrast} of {compared}")
    else:
        score += 0.08
    values = [k for k in kinds if k in ("num", "date")]
    if values:
        score -= 0.6 * len(values) / len(cells)
        reasons.append(f"{len(values)} cell(s) look like numbers or dates")
    if repeat_ratio:
        score -= 0.7 * repeat_ratio
        reasons.append(f"{repeats} value(s) reappear lower in the same column")
    numbers = [float(v) for v in pd.to_numeric(pd.Series([str(c).replace(",", "") for c in cells]),
                                               errors="coerce").dropna()][:8]
    if any(abs(a * b - c) <= 0.01 and a != 1 and b != 1 and c
           for i, a in enumerate(numbers) for j, b in enumerate(numbers[i + 1:], i + 1)
           for k, c in enumerate(numbers) if k not in (i, j)):
        score -= 0.3
        reasons.append("row satisfies A x B = C")
    if fill < 0.5:
        score -= 0.35
    return float(np.clip(score, 0, 1)), reasons


def find_header(rows: list[list]) -> tuple[int | None, float, list[str]]:
    """Look at the first 10 non-empty rows; return (header index or None, score, reasons)."""
    best = (None, 0.0, ["no row in the first 10 looks like a header"])
    for i in range(min(len(rows), 10)):
        score, reasons = header_score(rows[i], rows[i + 1:i + 41])
        if score > best[1] + 1e-9:
            best = (i, score, reasons)
    if best[0] is None or best[1] < 0.55:
        return None, best[1], best[2]
    return best


def build_table(rows: list[list], mode: str = "auto") -> pd.DataFrame | None:
    """Turn a raw grid into a frame. mode: 'auto', 'header' (first full row) or 'none'."""
    rows = [list(r) for r in rows if any(not is_blank(v) for v in r)]
    if not rows:
        return None
    widths = [sum(not is_blank(v) for v in r) for r in rows]
    typical = float(np.median(widths[:200]))
    first_full = next((i for i, w in enumerate(widths) if w >= max(1, 0.5 * typical)), 0)
    if mode == "none":
        head, score, reasons = None, 0.0, ["set to 'No header' by you"]
    elif mode == "header":
        head, score, reasons = first_full, 1.0, ["set to 'First row is header' by you"]
    else:
        head, score, reasons = find_header(rows)

    start = first_full if head is None else head + 1
    body = rows[start:]
    width = max([len(r) for r in body] + ([len(rows[head])] if head is not None else []) + [1])
    names, seen = [], {}
    for i in range(width):
        value = rows[head][i] if head is not None and i < len(rows[head]) else None
        base = f"col_{i}" if is_blank(value) else " ".join(str(value).split())
        seen[base] = seen.get(base, 0) + 1
        names.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
    frame = pd.DataFrame([(r + [None] * width)[:width] for r in body], columns=names, dtype=object)
    frame = mask_missing(frame)
    keep = [c for c in frame.columns if not (head is not None and c.startswith("col_") and frame[c].isna().all())]
    frame = frame[keep]
    frame.attrs["header"] = {"detected": head is not None, "row": None if head is None else head + 1,
                             "score": round(score * 100), "reasons": reasons}
    return frame


def mask_missing(frame: pd.DataFrame) -> pd.DataFrame:
    """Treat NULL, N/A, NaN, '-' and blanks as missing."""
    out = frame.copy()
    for column in out.columns:
        series = out[column]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
            continue
        text = series.astype(object)
        mask = text.map(lambda v: isinstance(v, str) and v.strip().lower() in MISSING)
        if mask.any():
            out[column] = text.mask(mask, None)
    return out


# --------------------------------------------------------------------- profiles
def _spaced(frame: pd.DataFrame, n: int) -> pd.DataFrame:
    if len(frame) <= n:
        return frame
    return frame.iloc[np.linspace(0, len(frame) - 1, n).astype(int)]


def _profile(name: str, series: pd.Series) -> Profile:
    present = series.dropna()
    header = "" if re.fullmatch(r"(col|column)_\d+|\d[\d._]*|unnamed.*", str(name), re.I) else _norm_header(name)
    hints = {key for key, pattern in HEADER_PATTERNS.items() if header and re.search(pattern, header)}
    p = Profile(name=name, header=header, null_rate=1 - len(present) / max(len(series), 1),
                unique=int(present.astype(str).nunique()), unique_ratio=0.0, hints=hints)
    if present.empty:
        return p
    p.unique_ratio = p.unique / len(present)
    dateish = ("date" in hints or "expiry" in hints)
    as_dates = pd.api.types.is_datetime64_any_dtype(present)
    if not as_dates:
        looks = present.map(_cell_kind)
        textual_dates = (looks == "date").mean()
        if textual_dates >= 0.6 or dateish:
            p.date_ratio = float(cleaner.parse_dates(present).notna().mean())
    else:
        p.date_ratio = 1.0
    if p.date_ratio >= 0.8:
        p.kind = "date"
        return p
    numbers = cleaner.to_number(present)
    p.numeric_ratio = float(numbers.notna().mean())
    values = numbers.dropna()
    if p.numeric_ratio >= 0.9:
        p.kind = "num"
        p.integer_ratio = float(np.isclose(values, values.round()).mean())
        p.decimal_ratio = 1 - p.integer_ratio
        p.minimum, p.maximum, p.median = float(values.min()), float(values.max()), float(values.median())
        p.skew = float(values.skew()) if len(values) > 2 and values.std() else 0.0
    else:
        p.kind = "text"
    return p


# ------------------------------------------------------------------ math checks
def _close(left: np.ndarray, target: np.ndarray) -> np.ndarray:
    whole = np.isclose(target, np.round(target)) & (np.abs(target) >= 50)  # rounded totals
    return np.abs(left - target) <= np.maximum(np.where(whole, 0.51, 0.02), 0.002 * np.abs(target))


def _formulas(matrix: np.ndarray, names: list[str]) -> list[tuple[str, str, str, str, float]]:
    """Find (A, op, B, C, share) where A op B == C for op in '*' and '+'."""
    found = []
    k = len(names)
    varied = [np.unique(matrix[~np.isnan(matrix[:, i]), i]).size > 2 for i in range(k)]
    for a in range(k):
        for b in range(a + 1, k):
            if not (varied[a] and varied[b]):
                continue
            x, y = matrix[:, a], matrix[:, b]
            for op, result, trivial in (("*", x * y, (np.abs(x - 1) < 1e-9) | (np.abs(y - 1) < 1e-9)
                                         | (x == 0) | (y == 0)),
                                        ("+", x + y, (x == 0) | (y == 0))):
                usable = ~np.isnan(result) & ~trivial
                if usable.sum() < 5:
                    continue
                for c in range(k):
                    if c in (a, b) or not varied[c]:
                        continue
                    rows = usable & ~np.isnan(matrix[:, c])
                    if rows.sum() < max(5, 0.05 * len(matrix)):
                        continue
                    share = float(_close(result[rows], matrix[rows, c]).mean())
                    if share >= 0.85:
                        found.append((names[a], op, names[b], names[c], share))
    return found


def _ratios(matrix: np.ndarray, names: list[str]) -> list[tuple[str, str, float, float]]:
    """Find (part, base, rate, share) where part == base * rate for a common tax rate."""
    rates = sorted(set(TAX_RATES) | {r / (1 + r) for r in (0.05, 0.12, 0.18, 0.28)})
    found = []
    for base in range(len(names)):
        for part in range(len(names)):
            x, y = matrix[:, base], matrix[:, part]
            rows = ~np.isnan(x) & ~np.isnan(y) & (x != 0) & (y != 0)
            if base == part or rows.sum() < 5 or np.unique(x[rows]).size < 4:
                continue
            ratio = y[rows] / x[rows]
            middle = np.median(ratio)
            rate = min(rates, key=lambda r: abs(r - middle))
            if abs(rate - middle) > 0.002:
                continue
            share = float((np.abs(y[rows] - x[rows] * rate) <= np.maximum(0.02, 0.01 * np.abs(y[rows]))).mean())
            if share >= 0.85:
                found.append((names[part], names[base], rate, share))
    return found


def _adjusted_formula(matrix: np.ndarray, names: list[str], profiles: dict, excluded: dict):
    """Explain a total as qty x price / pack size, or qty x price plus a tax rate."""
    usable = [i for i, n in enumerate(names) if n not in excluded]
    qtys = [i for i in usable if profiles[names[i]].integer_ratio > 0.98 and 0 < (profiles[names[i]].median or 0) <= 500]
    packs = [i for i in qtys if 2 <= (profiles[names[i]].median or 0) and profiles[names[i]].unique <= 30]
    best, best_key = (None, ""), (0.0, -1)
    for q in qtys:
        for p in usable:
            for t in usable:
                if len({q, p, t}) < 3:
                    continue
                x, y, z = matrix[:, q], matrix[:, p], matrix[:, t]
                rows = ~np.isnan(x * y * z) & (z != 0) & (x != 0) & (y != 0)
                if rows.sum() < 5:
                    continue
                qn, pn, tn = names[q], names[p], names[t]
                hints = ("quantity" in profiles[qn].hints) + ("price" in profiles[pn].hints) + \
                    ("amount" in profiles[tn].hints)
                options = [(x * y * (1 + r), f"{qn} x {pn} plus {r:.0%} tax = {tn}") for r in (0.05, 0.12, 0.18, 0.28)]
                options += [(x * y / np.where(matrix[:, d] == 0, np.nan, matrix[:, d]),
                             f"{qn} x {pn} / {names[d]} (pack size) = {tn}") for d in packs if d not in (q, p, t)]
                for predicted, label in options:
                    share = float(_close(predicted[rows], z[rows]).mean())
                    if share >= 0.9 and (share, hints) > best_key:
                        best_key = (share, hints)
                        best = ((qn, pn, tn, share), f"{label} on {share:.0%} of rows")
    return best


def _percent_discount(matrix, numeric, profiles, revenue, taken):
    """The column that equals line amount x another column / 100, unless the rates look like GST."""
    amount = matrix[:, numeric.index(revenue)]
    usable = [c for c in numeric if c not in taken and "tax" not in profiles[c].hints]
    for rate_name in usable:
        rate = matrix[:, numeric.index(rate_name)]
        seen = rate[~np.isnan(rate)]
        if not len(seen) or seen.min() < 0 or seen.max() > 100 or set(np.round(seen, 2)) <= {0, 3, 5, 12, 18, 28}:
            continue
        for name in usable:
            value = matrix[:, numeric.index(name)]
            rows = ~np.isnan(value) & ~np.isnan(rate) & ~np.isnan(amount) & (np.nan_to_num(value) != 0)
            if name != rate_name and rows.sum() >= 5 and \
                    (np.abs(amount[rows] * rate[rows] / 100 - value[rows]) <= 0.05).mean() >= 0.98:
                return name
    return None


def reconcile_pricing(data: pd.DataFrame) -> dict:
    """Which pricing rule explains revenue on a cleaned table? Returns mode, share and a badge."""
    sales = data[~data["is_return"]] if "is_return" in data else data

    def column(name):
        return (sales[name].astype(float) if name in sales else pd.Series(np.nan, index=sales.index)).to_numpy()

    revenue, qty, price = column("revenue"), column("quantity"), column("unit_price")
    packs, rate, size = column("pack_qty"), column("pack_rate"), column("pack_size")
    tax = np.nan_to_num(column("tax"))
    discount = np.nan_to_num(column("discount"))
    safe_size = np.where(size == 0, np.nan, size)
    modes = {"qty x unit_price": qty * price,
             "pack_qty x pack_rate": packs * rate,
             "qty / pack_size x pack_rate": qty / safe_size * rate,
             "qty x unit_price / pack_size": qty * price / safe_size,
             "net after tax: qty x price - discount + tax": qty * price - discount + tax,
             "qty x price - discount": qty * price - discount}
    for r in (0.05, 0.12, 0.18, 0.28):
        modes[f"qty x price + {r:.0%} tax"] = qty * price * (1 + r)

    best = {"mode": None, "match_share": -1.0, "checked": 0, "difference": 0.0, "mismatches": sales.head(0)}
    for label, predicted in modes.items():
        rows = ~np.isnan(predicted) & ~np.isnan(revenue)
        if rows.sum() == 0:
            continue
        ok = _close(predicted[rows], revenue[rows])
        if ok.mean() > best["match_share"] + 1e-9:
            best = {"mode": label, "match_share": float(ok.mean()), "checked": int(rows.sum()),
                    "difference": float((revenue[rows] - predicted[rows]).sum()),
                    "mismatches": sales[rows][~ok].assign(expected=predicted[rows][~ok]).head(20)}
    share = best["match_share"] = max(best["match_share"], 0.0)
    best["status"] = "ok" if share >= 0.95 else "partial" if share >= 0.5 else "mismatch"
    best["badge"] = (f"✅ {share:.0%} of rows match {best['mode']}" if best["status"] == "ok" else
                     f"⚠️ Only {share:.0%} of rows match {best['mode']}" if best["status"] == "partial" else
                     "❌ Line amounts do not reconcile with quantity and price")
    return best


# ------------------------------------------------------------- invoice grouping
def _constant_share(codes: np.ndarray, values: pd.Series) -> tuple[float, int]:
    """Among groups with 2+ rows, the share where `values` never changes."""
    grouped = values.groupby(codes)
    size, distinct = grouped.size(), grouped.nunique(dropna=False)
    multi = size > 1
    return (float((distinct[multi] == 1).mean()) if multi.any() else 0.0), int(multi.sum())


def _order_key(block: pd.DataFrame, profiles: dict, date_column: str | None) -> tuple[str | None, int, list[str]]:
    """The column whose repeated values behave like a bill / invoice number."""
    best, best_score, reasons = None, 0.0, []
    for name, p in profiles.items():
        if p.kind in ("date", "empty") or p.null_rate > 0.05 or (p.kind == "num" and p.decimal_ratio > 0.01):
            continue
        values = block[name]
        unique = values.nunique()
        size = len(values) / max(unique, 1)
        if not 1.15 <= size <= 40 or unique < 3:
            continue
        runs = int((values.astype(str) != values.astype(str).shift()).sum())
        contiguous = unique / max(runs, 1)
        if contiguous < 0.8:
            continue
        codes = pd.factorize(values)[0]
        date_const = _constant_share(codes, block[date_column])[0] if date_column else 0.0
        named = bool(re.search(r"bill|invoice|inv\b|order|receipt|voucher|trans", p.header))
        code_like = (p.kind == "num" and p.median is not None and p.median >= 100) or \
            values.dropna().head(200).astype(str).str.match(CODE_RE.pattern).mean() > 0.8
        if not (named or code_like) or (date_column and date_const < 0.9):
            continue
        score = 40 + 20 * contiguous + 20 * date_const + 15 * named + 5 * min(unique / 100, 1)
        if score > best_score:
            best, best_score = name, score
            reasons = [f"same value on consecutive rows ({size:.1f} lines per bill)"]
            if date_column:
                reasons.append(f"date is constant inside {date_const:.0%} of groups")
            if named:
                reasons.append("header names a bill/order")
    return best, int(min(best_score, 98)), reasons


# ------------------------------------------------------------------------ main
def _role(column=None, confidence=0, role_type="dimension", reasons=()):
    return {"column": column, "confidence": int(min(max(confidence, 0), 99)) if column else 0,
            "role_type": role_type, "reasons": list(reasons)}


def signature_of(profiles: dict) -> str:
    """Same layout -> same signature, whatever the file is called."""
    parts = [f"{p.header or 'col'}:{'num' if p.kind == 'num' else 'date' if p.kind == 'date' else 'text'}"
             for p in profiles.values()]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


def detect(frame: pd.DataFrame) -> Detection:
    frame = mask_missing(frame.rename(columns=str))
    sample = _spaced(frame, PROFILE_ROWS)
    profiles = {c: _profile(c, sample[c]) for c in frame.columns}
    block = frame.head(GROUP_ROWS).reset_index(drop=True)
    roles = {r: _role() for r in ROLES}
    for r in ("quantity", "revenue", "tax"):
        roles[r]["role_type"] = "additive_measure"
    roles["unit_price"]["role_type"] = "non_additive_measure"
    roles["order_id"]["role_type"] = "identifier"
    warnings: list[str] = []
    non_additive: dict[str, str] = {}
    used: set[str] = set()

    # ---- dates: transaction vs expiry
    dates = [c for c, p in profiles.items() if p.kind == "date"]
    parsed = {c: cleaner.parse_dates(sample[c]) for c in dates}
    expiry = {c for c in dates if "expiry" in profiles[c].hints}
    for c in dates:
        for other in dates:
            if c != other and other not in expiry:
                both = parsed[c].notna() & parsed[other].notna()
                if both.any():
                    gap = (parsed[c][both] - parsed[other][both]).dt.days
                    if (gap > 0).mean() > 0.9 and gap.median() > 90:
                        expiry.add(c)
    today = pd.Timestamp.today().normalize()
    candidates = [c for c in dates if c not in expiry and not re.search(r"mfg|manufact|birth|dob", profiles[c].header)]
    for c in list(candidates):
        if "date" not in profiles[c].hints and parsed[c].median() > today + pd.Timedelta(days=90):
            expiry.add(c)
            candidates.remove(c)
    if candidates:
        def date_score(c):
            p = profiles[c]
            named = bool(re.search(r"bill|invoice|order|sale|trans|purchase", p.header))
            return (named, "date" in p.hints, (parsed[c] <= today).mean(), -p.null_rate)
        chosen = max(candidates, key=date_score)
        reasons = ["values are dates"]
        if "date" in profiles[chosen].hints:
            reasons.append("header says date")
        if expiry:
            reasons.append(f"not the expiry date ({', '.join(sorted(expiry))}), which runs later")
        confidence = 95 if "date" in profiles[chosen].hints else 85 if len(candidates) == 1 else 60
        roles["date"] = _role(chosen, confidence, "dimension", reasons)
        used.add(chosen)
    for c in dates:
        profiles[c].semantic = "expiry_date" if c in expiry else "txn_date"
    if expiry:
        chosen = max(sorted(expiry), key=lambda c: ("expiry" in profiles[c].hints, -profiles[c].null_rate))
        named = "expiry" in profiles[chosen].hints
        roles["expiry_date"] = _role(chosen, 95 if named else 75, "dimension",
                                     ["header says expiry" if named else "dates run well after the sale dates"])
        used.add(chosen)

    # ---- bill / order key
    key, key_conf, key_reasons = _order_key(block, profiles, roles["date"]["column"])
    if key:
        roles["order_id"] = _role(key, key_conf, "identifier", key_reasons)
        profiles[key].semantic = "id_or_code"
        used.add(key)
    else:
        named = [c for c, p in profiles.items() if re.search(r"(bill|invoice|order|receipt|trans\w*) ?(no|id|number)", p.header)]
        if named:
            roles["order_id"] = _role(named[0], 75, "identifier", ["header names a bill/order number"])
            profiles[named[0]].semantic = "id_or_code"
            used.add(named[0])
            key = named[0]

    # ---- identifiers, then numeric measures
    numeric = []
    for c, p in profiles.items():
        if p.kind != "num" or c in used:
            continue
        values = cleaner.to_number(sample[c]).dropna()
        steps = np.diff(values.to_numpy())
        serial = p.integer_ratio > 0.99 and len(steps) > 5 and (steps > 0).mean() > 0.98 and p.unique_ratio > 0.95
        big_code = p.integer_ratio > 0.99 and p.minimum is not None and p.minimum >= 1e5 and p.unique_ratio > 0.5
        named_id = "id" in p.hints and not p.hints & {"quantity", "price", "amount", "tax", "discount"}
        if serial or big_code or named_id:
            p.semantic = "id_or_code"
        else:
            numeric.append(c)
    spaced = _spaced(frame, FORMULA_ROWS)
    matrix = (np.column_stack([cleaner.to_number(spaced[c]).to_numpy(float) for c in numeric])
              if numeric else np.empty((len(spaced), 0)))
    formulas = _formulas(matrix, numeric)
    ratios = _ratios(matrix, numeric)

    # ---- repeated bill totals
    group_codes, group_label = None, ""
    if key:
        group_codes, group_label = pd.factorize(block[key])[0], key
    elif roles["date"]["column"]:
        party = next((c for c, p in profiles.items() if "party" in p.hints and p.kind == "text"), None)
        if party:
            columns = [roles["date"]["column"], party]
            group_codes = block.groupby(columns, dropna=False, sort=False).ngroup().to_numpy()
            group_label = " + ".join(columns)
    if group_codes is not None:
        for c in numeric:
            p = profiles[c]
            values = cleaner.to_number(block[c])
            share, groups = _constant_share(group_codes, values)
            firsts = values.groupby(group_codes).first().dropna()
            spread = firsts.nunique() / max(len(firsts), 1)
            if groups >= 3 and share >= 0.95 and spread > 0.3 and ((p.median or 0) > 20 or "bill" in p.hints):
                non_additive[c] = f"stays constant across the rows of each {group_label} group ({share:.0%})"
        if non_additive:
            for c in list(non_additive):
                values = cleaner.to_number(block[c]).groupby(group_codes).first()
                for other in numeric:
                    if other in non_additive:
                        continue
                    totals = cleaner.to_number(block[other]).groupby(group_codes).sum()
                    both = values.notna() & (values != 0)
                    if both.sum() >= 3 and _close(totals[both].to_numpy(), values[both].to_numpy()).mean() >= 0.8:
                        non_additive[c] = f"equals the sum of '{other}' per {group_label}: a bill total"
                        break
    for c, p in profiles.items():
        if c in numeric and "bill" in p.hints and c not in non_additive:
            non_additive[c] = "header suggests a bill-level or payment amount"
    for c, why in non_additive.items():
        profiles[c].semantic = "header_or_bill_total"
        warnings.append(f"'{c}' looks like a repeated bill total: {why}. It is excluded from SKU revenue sums.")

    # ---- quantity x price = line total
    additive = [c for c in numeric if c not in non_additive]

    def quantity_evidence(c):
        p = profiles[c]
        small = p.median is not None and abs(p.median) <= 20
        return 3 * ("quantity" in p.hints) - 3 * bool(p.hints & {"price", "amount", "tax"}) + p.integer_ratio + small

    best, best_score = None, -1e9
    for a, op, b, c, share in formulas:
        if op != "*" or {a, b, c} & set(non_additive):
            continue
        qty, price = (a, b) if quantity_evidence(a) >= quantity_evidence(b) else (b, a)
        hints = ("quantity" in profiles[qty].hints) + ("price" in profiles[price].hints) + \
            ("amount" in profiles[c].hints) - bool(profiles[c].hints & {"tax", "discount", "price", "quantity"})
        score = share * 10 + hints * 2 + quantity_evidence(qty) - 2 * bool(profiles[price].hints & {"tax", "discount"})
        if score > best_score:
            best, best_score = (qty, price, c, share), score
    notes = []
    pricing_note = ""
    if not best:
        best, pricing_note = _adjusted_formula(matrix, numeric, profiles, non_additive)
    if best:
        qty, price, total, share = best
        reason = pricing_note or f"Matches {qty} x {price} = {total} on {share:.0%} of rows"
        notes.append(reason)
        bonus = lambda c, hint: 4 if hint in profiles[c].hints else 0
        base = 55 + 40 * share
        roles["quantity"] = _role(qty, base + bonus(qty, "quantity") - (8 if profiles[qty].integer_ratio < 0.9 else 0),
                                  "additive_measure", [reason, f"{profiles[qty].integer_ratio:.0%} whole numbers"])
        roles["unit_price"] = _role(price, base + bonus(price, "price"), "non_additive_measure", [reason])
        roles["revenue"] = _role(total, base + bonus(total, "amount"), "additive_measure", [reason])
        # A net column such as total + tax - discount is preferred over the gross line value.
        for a, op, b, c, share2 in formulas:
            if op == "+" and c not in non_additive:
                terms = {a, b, c}
                if total in terms and c != total and re.search(r"\bnet\b|final|payable", profiles[c].header):
                    note = f"{a} + {b} = {c} on {share2:.0%} of rows; the net column is used as revenue"
                    notes.append(note)
                    roles["revenue"] = _role(c, 50 + 40 * share2, "additive_measure", [note, reason])
        used |= {qty, price, roles["revenue"]["column"], total}
        profiles[qty].semantic, profiles[price].semantic, profiles[total].semantic = \
            "quantity", "unit_price", "line_total"
        profiles[roles["revenue"]["column"]].semantic = "line_total"

    # ---- tax
    tax_named = [c for c in additive if "tax" in profiles[c].hints and c not in used]
    revenue = roles["revenue"]["column"]
    for part, base, rate, share in sorted(ratios, key=lambda r: (r[1] != revenue, -r[3])):
        p = profiles[part]
        if part in used or part in non_additive or "discount" in p.hints or part not in additive:
            continue
        if base in non_additive or (revenue and base != revenue and "tax" not in p.hints):
            continue
        reason = f"equals {base} x {rate:.1%} on {share:.0%} of rows"
        notes.append(f"{part} {reason}")
        if rate in (0.10, 0.20) and "tax" not in p.hints:
            reason += " (could also be a discount)"
        roles["tax"] = _role(part, 55 + 35 * share + (8 if "tax" in p.hints else -10 if rate in (0.1, 0.2) else 0),
                             "additive_measure", [reason])
        break
    if not roles["tax"]["column"] and tax_named:
        c = max(tax_named, key=lambda c: (profiles[c].decimal_ratio, -profiles[c].null_rate))
        if (profiles[c].median or 0) not in (5, 12, 18, 28):  # a rate column is not an amount
            roles["tax"] = _role(c, 70, "additive_measure", ["header names a tax"])
    if roles["tax"]["column"]:
        used.add(roles["tax"]["column"])
        profiles[roles["tax"]["column"]].semantic = "tax_amount"

    # ---- measures without a formula: header first, then shape
    def pick(role, hint, role_type, shape, avoid):
        if roles[role]["column"]:
            return
        options = []
        for c in additive:
            p = profiles[c]
            if c in used or p.hints & avoid:
                continue
            if hint in p.hints:
                options.append((80 + 10 * shape(p), c, [f"header suggests {role.replace('_', ' ')}"]))
            elif not p.header and shape(p) >= 0.9:
                options.append((35 + 10 * shape(p), c, ["value pattern only: please confirm"]))
        if options:
            conf, c, why = max(options, key=lambda o: o[0])
            roles[role] = _role(c, conf, role_type, why)
            used.add(c)
            profiles[c].semantic = {"quantity": "quantity", "unit_price": "unit_price", "revenue": "line_total"}[role]

    pick("quantity", "quantity", "additive_measure",
         lambda p: float(p.integer_ratio > 0.98 and (p.minimum or 0) >= -100 and 0 < (p.median or 0) <= 20), {"tax", "discount", "price"})
    pick("revenue", "amount", "additive_measure",
         lambda p: float((p.median or 0) > 20) * (0.9 + 0.1 * p.decimal_ratio), {"tax", "discount", "price", "quantity", "id"})
    pick("unit_price", "price", "non_additive_measure", lambda p: 0.0, {"tax", "discount"})

    # ---- text dimensions
    texts = [c for c, p in profiles.items() if p.kind == "text" and c not in used]
    product_scores = {}
    for c in texts:
        p = profiles[c]
        values = sample[c].dropna().astype(str).head(600)
        lowered = values.str.strip().str.lower()
        payment = lowered.isin(PAYMENT_WORDS).mean()
        person = values.str.match(PERSON_RE.pattern).mean()
        producty = values.map(lambda v: bool(PRODUCT_RE.search(v))).mean()
        code = values.str.match(CODE_RE.pattern).mean()
        per_bill = _constant_share(group_codes, block[c])[0] if group_codes is not None else None
        if "batch" in p.hints:
            continue
        if payment >= 0.8 or "channel" in p.hints:
            p.semantic = "payment_or_channel"
            continue
        if person >= 0.5 or "party" in p.hints:
            p.semantic = "party_or_doctor"
            continue
        if "product" in p.hints and "category" not in p.hints and "id" not in p.hints:
            product_scores[c] = (92, ["header names a product/item"])
            continue
        if code >= 0.9 and producty < 0.2:
            p.semantic = "id_or_code"
            continue
        if p.null_rate > 0.3 or p.unique < 2:
            continue
        score, why = 30.0, []
        if producty >= 0.3:
            score += 35 * producty
            why.append(f"{producty:.0%} of values look like product descriptions (sizes, tab/cap, pack)")
        if per_bill is not None:
            score += 30 * (1 - per_bill)
            if per_bill < 0.3:
                why.append("changes from line to line inside a bill")
        if p.unique >= 8 and p.unique_ratio < 0.9:
            score += 10
            why.append(f"{p.unique} distinct names that repeat")
        score += min(values.str.len().median(), 20) / 2
        product_scores[c] = (min(score, 88), why or ["text column with many values"])
    if product_scores:
        c = max(product_scores, key=lambda k: product_scores[k][0])
        roles["product_name"] = _role(c, product_scores[c][0], "dimension", product_scores[c][1])
        profiles[c].semantic = "product_or_item"
        used.add(c)

    product = roles["product_name"]["column"]
    category_options = []
    for c in texts:
        p = profiles[c]
        if c in used or p.semantic in ("payment_or_channel", "party_or_doctor", "id_or_code"):
            continue
        dependent = 0.0
        if product:
            pairs = sample[[product, c]].dropna()
            per_product = pairs.groupby(product)[c].nunique()
            counts = pairs.groupby(product).size()
            if (counts > 1).any():
                dependent = float((per_product[counts > 1] == 1).mean())
        if "category" in p.hints:
            category_options.append((95 if dependent > 0.9 else 80, c, ["header names a category"]))
        elif dependent >= 0.95 and 2 <= p.unique <= 60 and product and p.unique < profiles[product].unique:
            category_options.append((70, c, ["each product always has the same value here"]))
    if category_options:
        conf, c, why = max(category_options, key=lambda o: o[0])
        roles["category"] = _role(c, conf, "dimension", why)
        profiles[c].semantic = "category_or_dept"
        used.add(c)
    # ---- batch / lot number: named, or codes that each belong to exactly one product
    batch_options = []
    for c, p in profiles.items():
        if c in used or p.kind in ("date", "empty"):
            continue
        if "batch" in p.hints:
            batch_options.append((95, c, ["header names a batch/lot"]))
        elif product and p.kind == "text" and not p.header:
            pairs = sample[[product, c]].dropna()
            if pairs.empty or pairs[c].astype(str).str.match(CODE_RE.pattern).mean() < 0.9:
                continue
            per_code = pairs.groupby(c)[product].agg(["nunique", "size"])
            repeated = per_code[per_code["size"] > 1]
            if len(repeated) >= 3 and (repeated["nunique"] == 1).mean() >= 0.95 and p.unique >= profiles[product].unique:
                batch_options.append((75, c, ["each code belongs to one product, with several codes per product"]))
    if batch_options:
        conf, c, why = max(batch_options, key=lambda o: o[0])
        roles["batch_no"] = _role(c, conf, "identifier", why)
        profiles[c].semantic = "batch_no"
        used.add(c)

    channels = [c for c, p in profiles.items() if p.semantic == "payment_or_channel" and p.kind == "text"]
    if channels:
        # A column with one value on every row cannot split sales, so one that varies comes first.
        c = max(channels, key=lambda c: ("channel" in profiles[c].hints, profiles[c].unique > 1,
                                         -profiles[c].null_rate))
        roles["channel"] = _role(c, 92 if "channel" in profiles[c].hints else 75, "dimension",
                                 ["header names a channel/payment type" if "channel" in profiles[c].hints
                                  else "values are payment/channel words"])

    for c, p in profiles.items():
        if p.semantic == "other" and p.kind == "num" and ("id" in p.hints):
            p.semantic = "id_or_code"
    mapping, _ = cleaner.detect_columns(sample)  # region, stock, cost, status by header name
    taken = {r["column"] for r in roles.values() if r["column"]}
    for name in cleaner.FIELDS:
        if name in roles:
            mapping[name] = roles[name]["column"]
        elif mapping.get(name) in taken or (mapping.get(name) in non_additive
                                            and name not in ["bill_total", *cleaner.PAY_FIELDS]):
            mapping[name] = None
    extras = {name: mapping.pop(name) for name in ["bill_total", *cleaner.PAY_FIELDS] if mapping.get(name)}
    if "bill_total" not in extras:
        totals = [c for c, why in non_additive.items() if "bill total" in why and c not in extras.values()]
        if totals:
            extras["bill_total"] = totals[0]
    for name in ["bill_total", *cleaner.PAY_FIELDS]:
        mapping[name] = None
    if not mapping.get("discount") and mapping.get("revenue") in numeric:
        found = _percent_discount(matrix, numeric, profiles, mapping["revenue"], set(mapping.values()))
        if found:
            mapping["discount"] = found
    # A column that is revenue plus a standard tax rate is probably the tax-inclusive amount.
    base = mapping.get("revenue")
    if base in numeric:
        x = matrix[:, numeric.index(base)]
        for c in additive:
            if c in taken:
                continue
            y = matrix[:, numeric.index(c)]
            rows = ~np.isnan(x) & ~np.isnan(y) & (x != 0)
            if rows.sum() < 5:
                continue
            for rate in (0.05, 0.12, 0.18, 0.28):
                if _close(x[rows] * (1 + rate), y[rows]).mean() >= 0.9:
                    warnings.append(f"'{c}' equals '{base}' plus {rate:.0%}, so it may be the tax-inclusive "
                                    f"amount. Revenue uses '{base}'; change it under Override if you need tax included.")
                    break
    if not mapping.get("revenue") and not mapping.get("unit_price"):
        warnings.append("No line-level amount or unit price was found. Pick one under Override before analysing.")
    if not roles["quantity"]["column"]:
        warnings.append("No quantity column found: each row will count as 1 unit.")
    return Detection(roles=roles, profiles=profiles, mapping=mapping, formulas=notes,
                     non_additive=non_additive, warnings=warnings, signature=signature_of(profiles), extras=extras)


# --------------------------------------------------------------- saved mappings
def export_mappings(store: dict) -> str:
    return json.dumps({"version": 1, "mappings": store}, indent=2, sort_keys=True)


def import_mappings(raw: bytes) -> dict:
    """Read a saved JSON file, keeping only known fields and string column names."""
    try:
        data = json.loads(raw.decode("utf-8-sig"))["mappings"]
        return {str(sig): {k: (str(v) if v is not None else None) for k, v in m.items() if k in cleaner.FIELDS}
                for sig, m in data.items()}
    except (ValueError, KeyError, TypeError, AttributeError, UnicodeDecodeError) as exc:
        raise ValueError("This is not a SalesPulse mapping file.") from exc

"""In-memory CSV, multi-sheet Excel, Markdown and HTML exports."""
from __future__ import annotations

import html
import io
from datetime import date

import pandas as pd

EXPORT_COLUMNS = {
    "product_name": "Product", "category": "Category", "tier": "Tier", "quadrant": "Matrix",
    "segment": "ML segment", "quantity": "Units (net)", "revenue": "Revenue (net)", "avg_price": "Avg price",
    "revenue_share": "% of revenue", "returned_units": "Returned units", "last_sale": "Last sale",
    "action": "Action", "reason": "Why",
}


def product_report(sku: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in EXPORT_COLUMNS if c in sku.columns]
    return sku[cols].rename(columns=EXPORT_COLUMNS)


def _safe_text(frame: pd.DataFrame) -> pd.DataFrame:
    """Stop spreadsheet apps from running uploaded text as a formula."""
    out = frame.copy()
    for column in out.columns:
        if not (pd.api.types.is_numeric_dtype(out[column]) or pd.api.types.is_datetime64_any_dtype(out[column])):
            out[column] = out[column].map(
                lambda v: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@", "\t", "\r")) else v)
    return out


def to_csv(frame: pd.DataFrame) -> bytes:
    return _safe_text(frame).to_csv(index=False).encode("utf-8-sig")


def to_excel(sheets: dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    options = {"options": {"strings_to_formulas": False, "strings_to_urls": False}}
    with pd.ExcelWriter(buffer, engine="xlsxwriter", engine_kwargs=options,
                        datetime_format="yyyy-mm-dd") as writer:
        header = writer.book.add_format({"bold": True, "bg_color": "#257de0", "font_color": "white"})
        number = writer.book.add_format({"num_format": "#,##0.00"})
        for name, frame in sheets.items():
            frame = frame.head(1_048_000)
            sheet_name = name[:31]
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
            sheet = writer.sheets[sheet_name]
            for i, column in enumerate(frame.columns):
                sheet.write(0, i, str(column), header)
                longest = max((len(str(v)) for v in frame[column].head(500)), default=0)
                width = min(max(longest, len(str(column))) + 2, 90)
                fmt = number if pd.api.types.is_float_dtype(frame[column]) else None
                sheet.set_column(i, i, width, fmt)
            sheet.freeze_panes(1, 0)
            if len(frame.columns):
                sheet.autofilter(0, 0, len(frame), len(frame.columns) - 1)
    return buffer.getvalue()


def to_markdown(sections: list[tuple[str, list[str]]], title: str = "SalesPulse Executive Summary") -> str:
    lines = [f"# {title}", "", f"Generated {date.today():%d %B %Y}", ""]
    for heading, items in sections:
        lines += [f"## {heading}", ""] + [f"- {item}" for item in items] + [""]
    return "\n".join(lines)


def to_html(sections: list[tuple[str, list[str]]], products: pd.DataFrame | None = None,
            title: str = "SalesPulse Executive Summary") -> str:
    body = "".join(
        f"<h2>{html.escape(h)}</h2><ul>" + "".join(f"<li>{html.escape(i)}</li>" for i in items) + "</ul>"
        for h, items in sections)
    if products is not None:
        table = products.head(20).to_html(index=False, escape=True, border=0, float_format=lambda v: f"{v:,.2f}")
        body += f'<h2>Top 20 products</h2><div class="wrap">{table}</div>'
    title = html.escape(title)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:32px auto;padding:0 16px;color:#1d1d1f;line-height:1.5}}
h1{{color:#257de0}}table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{padding:6px 8px;border-bottom:1px solid #ddd;text-align:left}}.wrap{{overflow-x:auto}}
@media print{{body{{margin:0;max-width:none}}h2{{break-after:avoid}}}}</style></head>
<body><h1>{title}</h1><p>Generated {date.today():%d %B %Y}</p>{body}</body></html>"""

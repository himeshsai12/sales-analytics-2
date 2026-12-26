"""The 15-Day Cycles, Batches & Expiry, and Reconciliation & PII tabs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from . import charts, cleaner, detector, exporter, pharmacy


@st.cache_data(show_spinner=False, max_entries=20)
def fortnights(data: pd.DataFrame, mode: str):
    return pharmacy.fortnights(data, mode)


@st.cache_data(show_spinner=False, max_entries=20)
def batch_table(data: pd.DataFrame, as_of, drift: float):
    return pharmacy.batch_table(data, as_of, drift)


def _table(frame: pd.DataFrame, **kwargs):
    """Show dates without a time part and numbers to two decimals."""
    out = frame.copy()
    for column in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[column]):
            out[column] = out[column].dt.date
        elif pd.api.types.is_float_dtype(out[column]):
            out[column] = out[column].round(2)
    st.dataframe(out, hide_index=True, width="stretch", **kwargs)


def _plot(fig):
    st.plotly_chart(fig, width="stretch", config=charts.CONFIG)


def cycles_tab(data: pd.DataFrame, money) -> dict | None:
    mode = st.radio("15-day periods", [pharmacy.CALENDAR, pharmacy.ROLLING], horizontal=True, key="cycle_mode")
    result = fortnights(data, mode)
    if result is None:
        st.info("This needs a transaction date column. Map 'date' in the detected schema (not the expiry date).")
        return None
    summary = result["summary"]
    complete = summary.index[summary["complete"]]
    choice = st.selectbox("Period", list(summary.index), index=int(complete[-1]) if len(complete) else len(summary) - 1,
                          format_func=lambda i: summary["label"][i] + ("" if summary["complete"][i] else " (partial)"),
                          key=f"cycle_{mode}_{len(summary)}")
    row = summary.loc[choice]
    a, b, c, d = st.columns(4)
    a.metric("Revenue", money(row["revenue"]))
    b.metric("Units", f"{row['units']:,.0f}")
    c.metric("Medicines issued", int(row["active"]))
    d.metric("Dormant in window", int(row["dormant"]),
             help="Sold in an earlier or this window, but with no net units in this one.")
    if row["active"]:
        for column, title, tag in zip(st.columns(3), ("⬆️ Highest bought", "⬇️ Lowest bought", "➗ Average per medicine"),
                                      ("top", "low", "mean")):
            with column.container(border=True):
                st.markdown(f"**{title}**")
                if tag == "mean":
                    st.write(f"Units: mean {row['mean_qty']:,.1f}, median {row['median_qty']:,.1f}")
                    st.write(f"Revenue: mean {money(row['mean_rev'])}, median {money(row['median_rev'])}")
                else:
                    st.write(f"By quantity: {row[f'{tag}_qty']} ({row[f'{tag}_qty_value']:,.0f} units)")
                    st.write(f"By revenue: {row[f'{tag}_rev']} ({money(row[f'{tag}_rev_value'])})")
    else:
        st.info("No medicines were issued in this window.")

    st.subheader("All periods")
    st.dataframe(summary[["label", "days", "complete", "top_qty", "top_rev", "low_qty", "low_rev", "mean_qty",
                          "median_qty", "mean_rev", "median_rev", "active", "dormant"]].round(2),
                 hide_index=True, width="stretch")
    measure = st.radio("Trend", ["units", "revenue"], horizontal=True, key="cycle_measure")
    _plot(charts.cycle_trend(summary, measure, f"{measure.title()} per 15-day period (grey = partial)",
                             measure.title()))

    if len(summary) > 1:
        st.subheader("Period-over-period change")
        rates = result["qty"].div(result["periods"]["covered_days"].to_numpy(), axis=1)
        delta = rates.diff(axis=1).iloc[:, 1:]
        delta.columns = summary["label"].iloc[1:]
        top = result["qty"].sum(axis=1).nlargest(20).index
        _plot(charts.cycle_heatmap(delta.loc[top], "Change in units per day vs previous period (top 20 medicines)"))
        current = st.selectbox("Compare with the previous period", list(summary.index[1:]),
                               index=max(int(choice) - 1, 0), format_func=lambda i: summary["label"][i],
                               key=f"mover_{mode}_{choice}")
        table = pharmacy.movers(result, current - 1, current)
        if len(table):
            _plot(charts.climbers(table))
            st.dataframe(table.round(2), hide_index=True, width="stretch")

    st.subheader("Repeat-issue velocity")
    cohort = pharmacy.cohorts(result)
    counts = cohort["cohort"].value_counts()
    for column, name in zip(st.columns(3), ("Core Formulary", "Occasional", "One-off")):
        column.metric(name, int(counts.get(name, 0)))
    st.dataframe(cohort.sort_values("share_pct", ascending=False), hide_index=True, width="stretch")

    st.subheader("Stockout and reorder advisor")
    a, b = st.columns(2)
    lead = a.slider("Supplier lead time (days)", 1, 45, 7)
    buffer = b.slider("Safety buffer (days)", 0, 30, 5)
    known = data.dropna(subset=["stock"]).sort_values("date").groupby("product_name")["stock"].last()
    entry = pd.DataFrame({"product": result["qty"].index,
                          "stock_on_hand": known.reindex(result["qty"].index).astype(float).to_numpy()})
    st.caption("Enter current stock to get days of cover. Blank means unknown, so the order assumes zero on hand.")
    entry = st.data_editor(entry, hide_index=True, disabled=["product"], width="stretch", height=240,
                           key=f"stock_{len(entry)}")
    advice = pharmacy.reorder_advice(result, lead, buffer, 15, entry.set_index("product")["stock_on_hand"])
    st.dataframe(advice, hide_index=True, width="stretch")
    st.caption("Suggested order = projected units per day × (lead time + buffer + 15 days) − stock. "
               "It is a planning estimate and ignores seasons and pack sizes.")
    return result


def batches_tab(data: pd.DataFrame, money) -> pd.DataFrame:
    if not pharmacy.has_batches(data):
        st.info("No batch numbers found, so the app is in medicine-only mode. To enable this tab, map "
                "**batch_no** (and **expiry_date**) under Detected Schema & Measures.")
        return pharmacy.batch_table(data, pd.Timestamp.today())
    a, b = st.columns(2)
    as_of = a.date_input("Measure expiry as of", pd.Timestamp.today().date())
    drift = b.slider("Price drift alert (%)", 5, 50, 15)
    batches = batch_table(data, as_of, float(drift))
    skus = pharmacy.sku_batches(data, batches)

    if pharmacy.has_expiry(data):
        counts = batches["bucket"].value_counts().reindex(pharmacy.EXPIRY_BUCKETS, fill_value=0)
        _plot(charts.expiry_bars(counts))
        st.caption("These are batches that appear in sales. A sales file cannot show what is still on the shelf.")
        audit = pharmacy.expiry_audit(data, as_of)
        if len(audit):
            st.error(f"{len(audit)} sale line(s) are dated after the batch expiry. Verify these against the bills.")
            _table(audit)
        else:
            st.success("No sales dated after expiry.")
    else:
        st.info("No expiry dates mapped, so expiry and FEFO checks are off.")

    # most serious first: sold after expiry, then price drift, then the rest
    severity = (batches["sold_after_expiry_units"] > 0) * 2 + batches["flags"].str.contains("Price drift") * 1
    flagged = batches.loc[severity.sort_values(ascending=False, kind="stable").index]
    flagged = flagged[flagged["flags"] != ""]
    if len(flagged):
        st.warning(f"{len(flagged)} batch(es) need a look: price drift, returns, expiry or FEFO.")
        _table(flagged[["product_name", "batch_no", "flags"] + [c for c in flagged.columns if c not in ("product_name", "batch_no", "flags")]])

    st.subheader("Medicines and their batches")
    _table(skus)
    order = list(dict.fromkeys(flagged["product_name"].tolist() + skus["product_name"].tolist()))
    product = st.selectbox("Drill down into a medicine", order)
    one = batches[batches["product_name"] == product]
    _table(one.drop(columns="product_name"))
    _plot(charts.batch_prices(batches, product))
    return batches


def reconciliation_tab(data: pd.DataFrame, raw: dict[str, pd.DataFrame], pii: dict[str, list], money) -> tuple:
    st.subheader("Line revenue vs bill totals vs payments")
    bills = pharmacy.bill_reconciliation(data)
    a, b, c = st.columns(3)
    a.metric("Line revenue", money(bills["line_revenue"]))
    b.metric("Line tax", money(bills["tax"]) if data["tax"].notna().any() else "Not mapped")
    c.metric("Bill totals", money(bills["bill_total"]) if bills["bill_total"] is not None else "Not mapped")
    if bills["discount"]:
        d, e, _ = st.columns(3)
        d.metric("Line discounts", money(bills["discount"]))
        e.metric("After discount", money(bills["line_revenue"] - bills["discount"]))
        st.caption("Sales rankings and tiers use line amounts before discount.")
    if bills["bill_total"] is not None:
        if bills["bills_mismatched"]:
            st.warning(f"{bills['bills_mismatched']} of {bills['bills_checked']} bills differ from "
                       f"{bills['bill_basis']} by more than 1.")
            st.dataframe(bills["mismatches"], hide_index=True)
        else:
            st.success(f"All {bills['bills_checked']} bills match {bills['bill_basis']}.")
    if bills["payments"]:
        st.markdown("**Payment splits** (kept out of medicine revenue)")
        st.dataframe(pd.DataFrame({"Payment": list(bills["payments"]), "Amount": list(bills["payments"].values())}),
                     hide_index=True)
        paid = sum(bills["payments"].values())
        target = bills["bill_total"] if bills["bill_total"] is not None else bills["line_revenue"]
        st.caption(f"Splits add to {money(paid)}; difference from {money(target)} is {money(paid - target)}.")

    report_total = st.number_input("Total printed on your own report (optional)", min_value=0.0, value=0.0, step=100.0)
    if report_total:
        difference = bills["line_revenue"] - report_total
        st.metric("Difference: preview revenue − report total", money(difference))
        if abs(difference) <= max(1.0, 0.0001 * report_total):
            st.success("Matches your report.")
        else:
            st.warning("Check the sidebar date filter, returns setting, duplicate removal and whether the report "
                       "total includes tax.")

    st.subheader("Pack pricing")
    if data["unit_price"].notna().any() or data["pack_rate"].notna().any():
        pricing = detector.reconcile_pricing(data)
        st.write(pricing["badge"])
        if len(pricing["mismatches"]):
            st.dataframe(pricing["mismatches"][["product_name", "quantity", "unit_price", "pack_size", "revenue",
                                                "expected"]], hide_index=True)

    st.subheader("Privacy")
    hide = st.toggle("Redact PII from exports", value=True, key="redact_pii")
    listed = [f"{source}: {', '.join(columns)}" for source, columns in pii.items() if columns]
    if listed:
        st.write("Columns that look like personal details — " + "; ".join(listed))
    else:
        st.write("No personal-detail columns were recognised. Check your file yourself before sharing it.")
    for index, (name, frame) in enumerate(raw.items()):
        keep = st.multiselect(f"Columns to drop from {name}", list(frame.columns), default=pii.get(name, []),
                              key=f"drop_{index}_{len(frame.columns)}")
        st.download_button(f"Download anonymised copy of {name}",
                           lambda f=frame, k=keep: exporter.to_csv(f.drop(columns=k)),
                           f"anonymised_{index + 1}.csv", "text/csv", key=f"anon_{index}", on_click="ignore")
    st.caption("Redaction works by column. Names typed inside other fields, and bill numbers, are not removed.")
    return bills, report_total, hide


def audit_downloads(data, result, batches, bills, report_total, reports, money, hide):
    st.subheader("Executive audit pack")
    safe = pharmacy.redact(data) if hide else data
    sections = pharmacy.briefing(result, batches, bills, money, report_total or None)
    as_of = pd.Timestamp.today()
    overview = pd.DataFrame(
        [("Line revenue", bills["line_revenue"]), ("Line tax", bills["tax"]), ("Bill totals", bills["bill_total"]),
         ("Report total entered", report_total or None), ("Units", float(data["quantity"].sum())),
         ("Medicines", data["product_name"].nunique()), ("Sales lines", len(data))]
        + [(f"{k} payments", v) for k, v in bills["payments"].items()], columns=["Measure", "Value"])
    sheets = {
        "Overview": overview,
        "Fortnight_Summary": result["summary"] if result else pd.DataFrame({"note": ["No transaction dates"]}),
        "SKU_Consolidated": pharmacy.sku_batches(data, batches if len(batches) else
                                                 pharmacy.batch_table(data, as_of)),
        "Batch_Breakdown": batches,
        "Expiry_Audit": pharmacy.expiry_audit(safe, as_of),
        "Data_Quality": pd.DataFrame(reports).assign(notes=lambda d: d["notes"].map("; ".join)),
    }
    a, b, c = st.columns(3)
    a.download_button("Audit pack (Excel)", lambda: exporter.to_excel(sheets), "pharmacy_audit_pack.xlsx",
                      width="stretch", on_click="ignore")
    title = "Pharmacy & Sales Briefing"
    b.download_button("Briefing (HTML)", exporter.to_html(sections, title=title), "pharmacy_briefing.html",
                      "text/html", width="stretch")
    c.download_button("Briefing (Markdown)", exporter.to_markdown(sections, title), "pharmacy_briefing.md",
                      "text/markdown", width="stretch")

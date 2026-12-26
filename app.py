"""SalesPulse Analytics — Streamlit entry point."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import streamlit as st

from src import (analytics, charts, cleaner, detector, exporter, parsers, pharmacy, pharmacy_ui, sample_data,
                 schema_ui)

st.set_page_config(page_title="SalesPulse Analytics", page_icon="📈", layout="wide")

st.markdown("""<style>
.block-container {padding-top: 3rem;}
div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.28); border-radius: 12px; padding: 14px 16px;}
div[data-testid="stMetricValue"] {font-size: 1.6rem;}
.stTabs [data-baseweb="tab"] {font-weight: 600;}
</style>""", unsafe_allow_html=True)

TIER_BADGE = {"High": "🔵 High", "Medium": "🟢 Medium", "Low": "🟠 Low"}
NOT_MAPPED = "— not in this file —"


# ------------------------------------------------------------------ cached work
@st.cache_data(show_spinner="Reading file…", max_entries=20)
def load_file(name: str, data: bytes, header: str):
    return parsers.parse_file(name, data, header)


@st.cache_data(show_spinner=False, max_entries=50)
def detect(frame: pd.DataFrame):
    return detector.detect(frame)


@st.cache_data(show_spinner="Cleaning data…", max_entries=50)
def clean(frame: pd.DataFrame, mapping: dict, source: str, dayfirst: bool, dedupe: bool):
    return cleaner.clean_table(frame, mapping, source, dayfirst, dedupe)


@st.cache_data(show_spinner="Building the demo dataset…")
def demo_table():
    return sample_data.sample_dataframe()


@st.cache_data(show_spinner=False)
def demo_files():
    frame = demo_table()
    return (sample_data.to_xlsx_bytes(frame), sample_data.to_sql_bytes(frame), sample_data.to_xml_bytes(frame))


@st.cache_data(show_spinner=False, max_entries=20)
def basket(data: pd.DataFrame):
    return analytics.market_basket(data)


@st.cache_data(show_spinner=False, max_entries=20)
def run_forecast(data: pd.DataFrame, value: str):
    return analytics.forecast(data, value)


@st.cache_data(show_spinner=False, max_entries=20)
def run_anomalies(data: pd.DataFrame, method: str, threshold: float):
    return analytics.anomalies(data, method, threshold)


def money_formatter(symbol: str):
    def money(value: float) -> str:
        sign, v = ("-" if value < 0 else ""), abs(float(value))
        if symbol == "₹":
            if v >= 1e7:
                return f"{sign}₹{v / 1e7:,.2f} Cr"
            if v >= 1e5:
                return f"{sign}₹{v / 1e5:,.2f} L"
        elif v >= 1e9:
            return f"{sign}{symbol}{v / 1e9:,.2f}B"
        elif v >= 1e6:
            return f"{sign}{symbol}{v / 1e6:,.2f}M"
        return f"{sign}{symbol}{v:,.0f}"
    return money


def plot(fig):
    st.plotly_chart(fig, width="stretch", config=charts.CONFIG)


def start_demo():
    st.session_state["demo"] = True


def start_pharmacy_demo():
    st.session_state["pharmacy_demo"] = True


@st.cache_data(show_spinner=False)
def pharmacy_demo_table():
    return sample_data.pharmacy_dataframe()


# ---------------------------------------------------------------- sidebar: data
st.sidebar.title("📈 SalesPulse")
uploads = st.sidebar.file_uploader(
    "Upload sales reports", accept_multiple_files=True,
    type=["xlsx", "xls", "csv", "tsv", "sql", "db", "sqlite", "sqlite3", "xml"])
st.sidebar.caption("🔒 For demos, please use sample/non-confidential data")
use_demo = st.sidebar.toggle("Demo dataset", key="demo")
use_pharmacy = st.sidebar.toggle("Pharmacy demo (batches)", key="pharmacy_demo")
header_modes = {}
if uploads:
    with st.sidebar.expander("Header rows"):
        for upload in uploads:
            choice = st.selectbox(upload.name, list(schema_ui.HEADER_CHOICES), key=f"header_{upload.file_id}")
            header_modes[upload.file_id] = schema_ui.HEADER_CHOICES[choice]
schema_ui.mapping_memory_sidebar()
with st.sidebar.expander("Download sample files"):
    xlsx_bytes, sql_bytes, xml_bytes = demo_files()
    st.download_button("Sample .xlsx", xlsx_bytes, "sample_sales.xlsx", width="stretch")
    st.download_button("Sample .sql", sql_bytes, "sample_sales.sql", width="stretch")
    st.download_button("Sample .xml", xml_bytes, "sample_sales.xml", width="stretch")

if not uploads and not use_demo and not use_pharmacy:
    st.title("SalesPulse Analytics")
    st.write("Upload Excel, CSV, SQL, SQLite or XML sales reports to see which products sell well, "
             "which are steady and which are stuck.")
    st.button("Load Sample Dataset", type="primary", on_click=start_demo)
    st.button("Load Pharmacy Demo", on_click=start_pharmacy_demo)
    a, b, c = st.columns(3)
    a.info("**High performers**\n\nThe products that drive most of your revenue or volume.")
    b.info("**Steady performers**\n\nThe middle of the range, worth keeping and bundling.")
    c.info("**Slow movers**\n\nDead-stock risks, with clearance scenarios to test.")
    st.stop()

# ------------------------------------------------------------- parse and select
candidates: dict[str, pd.DataFrame] = {}
defaults: list[str] = []
for index, upload in enumerate(uploads or []):
    try:
        tables, notes = load_file(upload.name, upload.getvalue(), header_modes[upload.file_id])
    except parsers.ParseError as exc:
        st.sidebar.error(str(exc))
        continue
    for note in notes:
        st.sidebar.warning(note)
    prefix = upload.name if upload.name not in [u.name for u in uploads[:index]] else f"{upload.name} #{index + 1}"
    relational = upload.name.lower().endswith((".sql", ".db", ".sqlite", ".sqlite3")) and len(tables) > 1
    scored = {}
    for table, frame in tables.items():
        key = f"{prefix} › {table}"
        if relational:
            frame = parsers.join_lookups(tables, table)
        candidates[key] = frame
        mapping = detect(frame).mapping
        if cleaner.mapping_is_usable(mapping):
            found = {f for f in ("product_name", "quantity", "unit_price", "revenue", "date") if mapping[f]}
            scored[key] = (len(found), len(frame), found)
    if scored:
        best = max(scored.values(), key=lambda s: s[:2])
        if relational:  # one fact table, otherwise the same sales get counted twice
            defaults.append(max(scored, key=lambda k: scored[k][:2]))
        else:
            defaults += [k for k, s in scored.items() if s[2] == best[2]]
    else:
        defaults.append(f"{prefix} › {next(iter(tables))}")

if use_demo:
    candidates["Demo dataset"] = demo_table()
    defaults.append("Demo dataset")
if use_pharmacy:
    candidates["Pharmacy demo"] = pharmacy_demo_table()
    defaults.append("Pharmacy demo")

if not candidates:
    st.error("None of the uploaded files could be read. Check the messages in the sidebar.")
    st.stop()

selected = list(candidates)
if len(candidates) > 1:
    signature = hashlib.md5("|".join(candidates).encode()).hexdigest()[:8]
    selected = st.sidebar.multiselect("Sheets / tables to analyse", list(candidates), default=defaults,
                                      key=f"tables_{signature}")
if not selected:
    st.info("Pick at least one sheet or table in the sidebar.")
    st.stop()

with st.sidebar.expander("Cleaning options"):
    dayfirst = st.radio("Ambiguous dates like 03/04/2026", ["Day first", "Month first"]) == "Day first"
    dedupe = st.checkbox("Drop exact duplicate rows", value=True)
    returns_mode = st.radio("Returns / refunds", ["Net them against sales", "Exclude them"])

# ------------------------------------------------- detected schema and mapping
frames, reports, raw_frames, pii = [], [], {}, {}
for name in selected:
    frame = candidates[name].rename(columns=str)
    mapping = schema_ui.schema_inspector(name, frame, detect(frame), clean, dayfirst, dedupe)
    if mapping is None:
        continue
    cleaned, report = clean(frame, mapping, name, dayfirst, dedupe)
    frames.append(cleaned)
    reports.append(report)
    raw_frames[name] = frame
    pii[name] = pharmacy.pii_columns(frame, mapping)

frames = [f for f in frames if not f.empty]
if not frames:
    st.error("No usable sales rows yet. Check the detected schema above and lock in a mapping.")
    st.stop()
data = cleaner.combine(frames)
for first, second, share in cleaner.overlap_between_sources(data):
    st.warning(f"**{first}** and **{second}** share {share:.0f}% of their sales lines, so totals are "
               "counted twice. Remove one under 'Sheets / tables to analyse' in the sidebar.")
if returns_mode == "Exclude them":
    data = data[~data["is_return"]]
    if data.empty:
        st.info("Only return rows are present. Switch returns back on in Cleaning options.")
        st.stop()
# Words held in PII columns must not leak out through category, region or channel.
pii_values = {str(v) for name, frame in raw_frames.items() for column in pii[name] for v in frame[column].dropna()}

with st.sidebar.expander("Medicine name merging"):
    fuzzy = st.checkbox("Merge near-identical spellings", value=False,
                        help="Never merges different strengths or forms. Review the list it produces.")
    aliases = st.text_area("Aliases, one per line: alias = name", key="aliases")
data, merged_names = pharmacy.merge_names(data, pharmacy.parse_aliases(aliases), fuzzy)
if len(merged_names):
    with st.sidebar.expander(f"{len(merged_names)} name(s) merged"):
        st.dataframe(merged_names, hide_index=True)

# ------------------------------------------------------------- sidebar: filters
st.sidebar.header("Filters")
if data["date"].notna().any():
    low, high = data["date"].min().date(), data["date"].max().date()
    chosen_range = st.sidebar.date_input("Date range", (low, high), min_value=low, max_value=high,
                                         key=f"range_{low}_{high}")
    if len(chosen_range) == 2 and tuple(chosen_range) != (low, high):
        data = data[data["date"].dt.date.between(*chosen_range)]
for column, label in (("category", "Category"), ("region", "Region"), ("channel", "Channel")):
    values = sorted(data[column].astype(str).unique())
    if len(values) > 1:
        picked = st.sidebar.multiselect(label, values, placeholder="All")
        if picked:
            data = data[data[column].isin(picked)]
if data.empty:
    st.info("No sales match these filters.")
    st.stop()

metric_name = st.sidebar.radio("Metric", ["Revenue", "Quantity Sold"], horizontal=True)
metric = "revenue" if metric_name == "Revenue" else "quantity"
method = st.sidebar.radio("Tier method", ["Pareto ABC", "Percentile"], horizontal=True)
high_cut, medium_cut, top_pct, bottom_pct = 80, 95, 20, 20
if method == "Pareto ABC":
    high_cut, medium_cut = st.sidebar.slider("High / Medium cut-offs (cumulative %)", 50, 99, (80, 95))
else:
    top_pct = st.sidebar.slider("High = top %", 5, 50, 20)
    bottom_pct = st.sidebar.slider("Low = bottom %", 5, 50, 20)
detected = cleaner.detect_currency([candidates[n] for n in selected])
symbol = st.sidebar.selectbox("Currency", cleaner.CURRENCY_SYMBOLS,
                              index=cleaner.CURRENCY_SYMBOLS.index(detected))
money = money_formatter(symbol)

# ---------------------------------------------------------------------- compute
sku = analytics.product_summary(data)
sku = analytics.assign_tiers(sku, metric, method, high_cut, medium_cut, top_pct, bottom_pct)
sku = analytics.assign_quadrants(sku)
pairs = basket(data)
sku = analytics.add_actions(sku, set(pairs["product_a"]) | set(pairs["product_b"]))
summary = analytics.executive_summary(data, sku, pairs, money)
k = analytics.kpis(data, sku)
has_dates = data["date"].notna().any()

st.title("SalesPulse Analytics")
span = f"{data['date'].min():%d %b %Y} – {data['date'].max():%d %b %Y}" if has_dates else "no dates"
st.caption(f"{len(data):,} sales lines · {span} · tiers by {metric_name.lower()} ({method})")
overview, breakdown, trends, simulator, explorer, cycles, batch_view, reconcile = st.tabs(
    ["Overview & KPIs", "High / Medium / Low", "Matrix, Clusters & Trends", "What-If Simulator",
     "Data Explorer & Export", "15-Day Cycles", "Batches & Expiry", "Reconciliation & PII"])

# --------------------------------------------------------------------- overview
with overview:
    a, b, c, d = st.columns(4)
    a.metric("Total revenue", money(k["revenue"]))
    b.metric("Units sold", f"{k['units']:,.0f}")
    c.metric(k["aov_label"], money(k["aov"]))
    d.metric("Active SKUs", f"{k['skus']:,}")
    a, b, c, d = st.columns(4)
    a.metric("Top category", k["top_category"])
    b.metric("🔵 High SKUs", k["tiers"]["High"])
    c.metric("🟢 Medium SKUs", k["tiers"]["Medium"])
    d.metric("🟠 Low SKUs", k["tiers"]["Low"])
    with st.container(border=True):
        st.subheader("Executive summary")
        columns = st.columns(2)
        for i, (heading, items) in enumerate(summary):
            text = "\n".join(f"- {item}" for item in items).replace("$", "\\$")
            columns[i % 2].markdown(f"**{heading}**\n\n{text}")
    returns = analytics.returns_summary(data)
    if returns["units_returned"] > 0:
        st.subheader("Returns and refund impact")
        a, b, c, d = st.columns(4)
        a.metric("Gross revenue", money(returns["gross"]))
        b.metric("Refunded", money(returns["refunded"]))
        c.metric("Net revenue", money(returns["net"]))
        d.metric("Return rate (units)", f"{returns['return_rate']:.1f}%")
        with st.expander("Most returned products"):
            st.dataframe(returns["top"], hide_index=True, width="stretch")

# -------------------------------------------------------------------- breakdown
with breakdown:
    tiers = st.pills("Show tiers", analytics.TIERS, selection_mode="multi", default=analytics.TIERS,
                     format_func=TIER_BADGE.get) or analytics.TIERS
    view = sku[sku["tier"].isin(tiers)]
    by = st.radio("Rank charts by", ["Revenue", "Quantity Sold"], horizontal=True,
                  index=0 if metric == "revenue" else 1, key=f"rank_{metric}")
    by_column = "revenue" if by == "Revenue" else "quantity"
    if view.empty:
        st.info("No products in the selected tiers.")
    else:
        left, right = st.columns(2)
        with left:
            plot(charts.ranking_bar(view, by_column, False, by))
        with right:
            plot(charts.ranking_bar(view, by_column, True, by))
        left, right = st.columns([3, 2])
        with left:
            plot(charts.pareto(sku, metric_name))
        with right:
            plot(charts.category_donut(data[data["product_name"].isin(view["product_name"])], metric, metric_name))
        st.dataframe(
            view[["product_name", "category", "tier", "quantity", "revenue", "metric_share", "action"]]
            .assign(tier=view["tier"].map(TIER_BADGE)), hide_index=True, width="stretch",
            column_config={"metric_share": st.column_config.NumberColumn(f"% of {metric_name.lower()}", format="%.2f%%")})

# ----------------------------------------------------------------------- trends
with trends:
    plot(charts.matrix(sku))
    counts = sku["quadrant"].value_counts()
    for column, quadrant in zip(st.columns(4), analytics.QUADRANTS):
        column.metric(quadrant, int(counts.get(quadrant, 0)))

    if st.toggle("ML product segmentation (K-Means)"):
        if len(sku) < 4:
            st.info("K-Means needs at least 4 products.")
        else:
            clusters = st.slider("Number of segments", 2, min(6, len(sku) - 1), min(3, len(sku) - 1))
            sku["segment"] = analytics.kmeans_segments(sku, clusters)
            plot(charts.clusters(sku))
            st.dataframe(sku.groupby("segment").agg(
                products=("product_name", "size"), avg_units=("quantity", "mean"),
                avg_revenue=("revenue", "mean"), avg_price=("avg_price", "mean"),
                examples=("product_name", lambda s: ", ".join(s.head(3)))).reset_index().round(0),
                hide_index=True, width="stretch")

    if has_dates:
        st.subheader("Trend and 30-day forecast")
        result = run_forecast(data, metric)
        a, b = st.columns(2)
        detector = a.radio("Anomaly method", ["Z-score", "IQR"], horizontal=True)
        threshold = b.slider("Z-score sensitivity (lower flags more)", 2.0, 5.0, 3.5, 0.5,
                             disabled=detector == "IQR")
        flagged = run_anomalies(data, detector, threshold)
        if result is None:
            st.info("A forecast needs at least 14 days, 8 weeks or 4 months of history.")
        else:
            step = {"D": "daily", "W": "weekly", "MS": "monthly"}[result["freq"]]
            label = "Revenue" if metric == "revenue" else "Units"
            total = money(result["total"]) if metric == "revenue" else f"{result['total']:,.0f} units"
            horizon = "Next month" if result["freq"] == "MS" else "Next 30 days"
            st.metric(f"{horizon} (forecast)", total)
            plot(charts.trend(result, f"{step.title()} {label.lower()}",
                              flagged if metric == "revenue" else None))
            error = result["backtest_error"]
            st.caption("Linear trend with weekday pattern; it does not model holidays or yearly seasons. "
                       + (f"Back-test error on the most recent periods: {error:.0f}%." if error is not None else ""))
        st.subheader("Anomalies and spikes")
        if flagged.empty:
            st.success("No unusual spikes or drops at this sensitivity.")
        else:
            st.dataframe(flagged, hide_index=True, width="stretch", column_config={
                "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                "revenue": st.column_config.NumberColumn("Revenue", format="%.0f"),
                "typical": st.column_config.NumberColumn("Typical", format="%.0f"),
                "drivers": st.column_config.TextColumn("Main drivers (change vs average)", width="large")})

    if len(pairs):
        st.subheader("Frequently bought together")
        st.dataframe(pairs, hide_index=True, width="stretch", column_config={
            "product_a": "Buyers of", "product_b": "also buy", "orders_together": "Orders together",
            "confidence_pct": st.column_config.NumberColumn("Confidence", format="%.1f%%"),
            "lift": st.column_config.NumberColumn("Lift", help="Above 1 means more often than chance")})

# -------------------------------------------------------------------- simulator
with simulator:
    st.subheader("Discount and clearance simulator")
    a, b, c = st.columns(3)
    group = a.selectbox("Products to discount", ["Low tier (slow movers)", "Dead Stock Risk", "Medium tier", "Choose"])
    discount = b.slider("Discount %", 0, 90, 25)
    clear = c.slider("Stock cleared %", 0, 100, 60)
    a, b, c = st.columns(3)
    horizon = a.slider("Campaign length (days)", 7, 180, 30)
    cover = b.slider("Estimated stock (× units sold in period)", 0.1, 3.0, 0.5, 0.1,
                     help="Used only for products with no stock column.")
    cost_pct = c.slider("Estimated unit cost (% of price)", 10, 95, 60,
                        help="Used only for products with no cost column.")
    if group == "Choose":
        names = st.multiselect("Products", sku["product_name"].tolist())
        target = sku[sku["product_name"].isin(names)]
    elif group == "Dead Stock Risk":
        target = sku[sku["quadrant"] == "Dead Stock Risk"]
    else:
        target = sku[sku["tier"] == group.split()[0]]
    if target.empty:
        st.info("No products in this group.")
    else:
        price = target["list_price"].fillna(target["avg_price"]).astype(float)
        plan = pd.DataFrame({
            "product_name": target["product_name"], "price": price.round(2),
            "quantity": target["quantity"].clip(lower=0),
            "stock": target["stock"].astype(float).fillna(np.ceil(target["quantity"].clip(lower=0) * cover)),
            "unit_cost": target["unit_cost"].astype(float).fillna(price * cost_pct / 100).round(2)})
        st.caption("Stock and cost are estimates unless your file has them. Edit any cell to use real figures.")
        editor_key = hashlib.md5(f"{plan.to_csv()}".encode()).hexdigest()[:10]
        plan = st.data_editor(plan, hide_index=True, width="stretch", key=f"plan_{editor_key}",
                              disabled=["product_name", "quantity"])
        plan[["price", "stock", "unit_cost"]] = plan[["price", "stock", "unit_cost"]].fillna(0)
        period = (data["date"].max() - data["date"].min()).days + 1 if has_dates else 30
        detail, totals = analytics.simulate_clearance(plan, discount, clear, horizon, period)
        a, b, c, d = st.columns(4)
        for column, key, label in ((a, "revenue", "Cash collected"), (b, "profit", "Gross profit"),
                                   (c, "stock_value", "Cash left in stock")):
            change = totals[f"scenario_{key}"] - totals[f"baseline_{key}"]
            column.metric(label, money(totals[f"scenario_{key}"]),
                          delta=("+" if change >= 0 else "") + money(change),
                          delta_color="inverse" if key == "stock_value" else "normal")
        d.metric("Units needed to match revenue", f"{totals['breakeven_units']:,.0f}",
                 help="Units you must sell at the discounted price to match full-price revenue.")
        left, right = st.columns(2)
        with left:
            plot(charts.before_after(totals, [("revenue", "Cash collected"), ("profit", "Gross profit"),
                                              ("stock_value", "Left in stock")], "Money impact", symbol))
        with right:
            plot(charts.before_after(totals, [("units", "Units sold")], "Unit impact", "Units"))
        st.caption("The stock cleared % is your assumption; the simulator does not predict customer demand.")
        st.download_button("Download scenario (CSV)", exporter.to_csv(detail.round(2)),
                           "clearance_scenario.csv", "text/csv")

# --------------------------------------------------------------------- explorer
with explorer:
    a, b, c = st.columns([2, 1, 1])
    search = a.text_input("Search products or categories")
    tier_filter = b.multiselect("Tier", analytics.TIERS, placeholder="All", key="explorer_tier")
    action_filter = c.multiselect("Action", sorted(sku["action"].unique()), placeholder="All")
    table = sku
    if search:
        hit = (table["product_name"].str.contains(search, case=False, regex=False)
               | table["category"].str.contains(search, case=False, regex=False))
        table = table[hit]
    if tier_filter:
        table = table[table["tier"].isin(tier_filter)]
    if action_filter:
        table = table[table["action"].isin(action_filter)]
    report = exporter.product_report(table)
    st.dataframe(report.assign(Tier=report["Tier"].map(TIER_BADGE)), hide_index=True, width="stretch",
                 column_config={
                     "% of revenue": st.column_config.NumberColumn(format="%.2f%%"),
                     "Revenue (net)": st.column_config.NumberColumn(format="%.2f"),
                     "Avg price": st.column_config.NumberColumn(format="%.2f"),
                     "Last sale": st.column_config.DateColumn(format="DD MMM YYYY")})

    st.subheader("Data quality report")
    quality = pd.DataFrame(reports)
    quality["notes"] = quality["notes"].map("; ".join)
    quality.columns = [c.replace("_", " ").capitalize() for c in quality.columns]
    st.dataframe(quality, hide_index=True, width="stretch")

    if st.session_state.get("redact_pii", True):
        data_for_export = pharmacy.redact(data, pii_values)
    else:
        data_for_export = data
    st.subheader("Downloads")
    st.caption("Downloads follow the sidebar filters. The CSV also follows the search boxes above.")
    full = exporter.product_report(sku)
    monthly = (data.dropna(subset=["date"]).assign(Month=lambda d: d["date"].dt.strftime("%Y-%m"))
               .groupby("Month")[["quantity", "revenue"]].sum().reset_index()
               .rename(columns={"quantity": "Units", "revenue": "Revenue"}))
    sheets = {
        "Summary": pd.DataFrame([(h, i) for h, items in summary for i in items], columns=["Section", "Insight"]),
        "Products": full,
        "High": full[full["Tier"] == "High"], "Medium": full[full["Tier"] == "Medium"],
        "Low": full[full["Tier"] == "Low"],
        "Monthly trend": monthly,
        "Anomalies": run_anomalies(data, "Z-score", 3.5),
        "Bought together": pairs,
        "Cleaned data": data_for_export,
        "Data quality": quality,
    }
    a, b, c, d = st.columns(4)
    a.download_button("CSV (products)", exporter.to_csv(report), "salespulse_products.csv", "text/csv",
                      width="stretch")
    b.download_button("Excel (multi-sheet)", lambda: exporter.to_excel(sheets), "salespulse_report.xlsx",
                      width="stretch", on_click="ignore")
    c.download_button("Summary (HTML)", exporter.to_html(summary, full), "executive_summary.html",
                      "text/html", width="stretch")
    d.download_button("Summary (Markdown)", exporter.to_markdown(summary), "executive_summary.md",
                      "text/markdown", width="stretch")

# ------------------------------------------------------- cycles, batches, audit
with cycles:
    cycle_result = pharmacy_ui.cycles_tab(data, money)
with batch_view:
    batches = pharmacy_ui.batches_tab(data, money)
with reconcile:
    bills, report_total, hide = pharmacy_ui.reconciliation_tab(data, raw_frames, pii, money)
    pharmacy_ui.audit_downloads(data_for_export, cycle_result, batches, bills, report_total, reports, money, hide)

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import cleaner, detector, exporter, parsers, pharmacy, sample_data

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def sales(rows):
    """rows: (date, product, qty, revenue[, batch, expiry])"""
    records = []
    for i, row in enumerate(rows):
        date, product, qty, revenue = row[:4]
        batch, expiry = (row[4], row[5]) if len(row) > 4 else (None, None)
        record = {f: np.nan if f in cleaner.NUMERIC_FIELDS else None for f in cleaner.FIELDS}
        record.update(date=pd.Timestamp(date), product_name=product, quantity=float(qty), revenue=float(revenue),
                      unit_price=abs(revenue / qty), batch_no=batch,
                      expiry_date=pd.Timestamp(expiry) if expiry else pd.NaT, order_id=str(i),
                      is_return=qty < 0, source="t", category="c", region="r", channel="h")
        records.append(record)
    return pd.DataFrame(records)


def demo():
    frame = sample_data.pharmacy_dataframe().astype({"Bill No": str})
    found = detector.detect(frame)
    data, _ = cleaner.clean_table(frame, found.full_mapping(), "demo", drop_duplicates=False)
    return frame, found, cleaner.combine([data])


# ------------------------------------------------------------- 15-day periods
@pytest.mark.parametrize("year,last_day", [(2028, 29), (2027, 28), (2100, 28)])
def test_second_half_of_february_follows_leap_years(year, last_day):
    table = pharmacy.period_table(pd.Series(pd.to_datetime([f"{year}-02-01", f"{year}-03-01"])))
    assert table["end"].iloc[1] == pd.Timestamp(year, 2, last_day)
    assert table["days"].iloc[1] == last_day - 15


def test_month_boundaries_and_gaps():
    data = sales([("2028-01-15", "A", 1, 10), ("2028-01-16", "A", 2, 20), ("2028-01-31 23:59", "A", 3, 30),
                  ("2028-03-01", "A", 4, 40)])
    periods = pharmacy.period_table(data["date"])
    assert list(pharmacy.assign_periods(data, periods)) == [0, 1, 1, 4]
    result = pharmacy.fortnights(data)
    assert list(result["summary"]["units"]) == [1, 5, 0, 0, 4]  # empty windows are kept
    assert result["summary"]["dormant"].iloc[2] == 1


def test_rolling_windows_end_on_the_latest_date():
    table = pharmacy.period_table(pd.Series(pd.to_datetime(["2028-01-01", "2028-03-10"])), pharmacy.ROLLING)
    assert table["end"].iloc[-1] == pd.Timestamp("2028-03-10") and (table["days"] == 15).all()
    assert table["start"].iloc[0] <= pd.Timestamp("2028-01-01")
    assert (table["start"].iloc[1:].to_numpy() == (table["end"].iloc[:-1] + pd.Timedelta(days=1)).to_numpy()).all()


def test_highest_lowest_average_and_ties():
    data = sales([("2028-01-02", "Alpha", 5, 50), ("2028-01-03", "Beta", 5, 500), ("2028-01-04", "Gamma", 1, 5),
                  ("2028-01-05", "Delta", 2, 20), ("2028-01-06", "Delta", -2, -20)])
    row = pharmacy.fortnights(data)["summary"].iloc[0]
    assert row["top_qty"] == "Beta"  # tie on units, higher revenue wins
    assert row["low_qty"] == "Gamma" and row["active"] == 3 and row["dormant"] == 1
    assert row["mean_qty"] == pytest.approx(11 / 3) and row["median_qty"] == 5
    assert row["median_rev"] == 50


def test_movers_cohorts_and_reorder():
    rows = []
    for month in range(1, 5):
        rows += [(f"2028-{month:02d}-02", "Core", 15, 150), (f"2028-{month:02d}-17", "Core", 15, 150)]
    rows += [("2028-01-01", "Once", 1, 10), ("2028-04-30", "Core", 1, 10)]
    result = pharmacy.fortnights(sales(rows))
    cohort = pharmacy.cohorts(result).set_index("product")["cohort"]
    assert cohort["Core"] == "Core Formulary" and cohort["Once"] == "One-off"
    advice = pharmacy.reorder_advice(result, lead_days=10, buffer_days=5,
                                     stock=pd.Series({"Core": 10.0})).set_index("product")
    core = advice.loc["Core"]
    expected = np.ceil(max(core["projected_per_day"] * 30 - 10, 0))
    assert core["suggested_order"] == pytest.approx(expected, abs=1)
    assert core["days_of_cover"] > 0 and np.isnan(advice.loc["Once", "stock_on_hand"])
    assert set(pharmacy.movers(result, 0, 1)["status"]) <= {"New", "Stopped", "Up", "Down", "Flat"}


def test_cycles_use_the_sale_date_not_expiry():
    _, found, data = demo()
    assert found.mapping["date"] == "Bill Date" and found.mapping["expiry_date"] == "Expiry"
    assert pharmacy.fortnights(data)["summary"]["start"].max() < pd.Timestamp("2027-01-01")


# -------------------------------------------------------------------- batches
def test_batches_consolidate_with_price_variance():
    data = sales([("2028-01-02", "Med  500mg", 10, 100, "L1", "2029-01-31"),
                  ("2028-01-03", "med 500 MG", 10, 100, "L2", "2029-02-28"),
                  ("2028-01-04", "Med 500mg", 10, 130, "L3", "2029-03-31")])
    data["product_name"] = data["product_name"].str.split().str.join(" ")
    merged, report = pharmacy.merge_names(data)
    assert merged["product_name"].nunique() == 1 and list(report["original"]) == ["med 500 MG"]
    batches = pharmacy.batch_table(merged, "2028-02-01")
    sku = pharmacy.sku_batches(merged, batches).iloc[0]
    assert sku["batch_count"] == 3 and sku["active_batches"] == 3 and sku["units"] == 30
    assert (sku["price_min"], sku["price_max"]) == (10, 13)
    assert sku["weighted_avg_price"] == pytest.approx(11) and sku["price_std"] > 0
    drift = batches.set_index("batch_no")
    assert drift.loc["L3", "price_vs_siblings_pct"] == 30 and "Price drift" in drift.loc["L3", "flags"]
    assert "Price drift" not in drift.loc["L1", "flags"]


def test_fuzzy_merge_never_joins_different_strengths():
    data = sales([("2028-01-02", "Amoxicillin 500mg Cap", 1, 1), ("2028-01-02", "Amoxicillin 250mg Cap", 1, 1),
                  ("2028-01-02", "Amoxycillin 500mg Cap", 1, 1), ("2028-01-02", "Dolo", 1, 1)])
    merged, _ = pharmacy.merge_names(data, pharmacy.parse_aliases("Dolo = Paracetamol 650mg Tab"), fuzzy=True)
    names = set(merged["product_name"])
    assert "Amoxicillin 250mg Cap" in names and "Paracetamol 650mg Tab" in names and len(names) == 3


def test_expiry_buckets_sold_after_expiry_and_fefo():
    data = sales([("2028-01-10", "M", 1, 10, "OLD", "2028-01-31"), ("2028-01-12", "M", 1, 10, "NEW", "2029-01-31"),
                  ("2028-01-20", "M", 1, 10, "OLD", "2028-01-31"), ("2028-02-05", "M", 2, 20, "OLD", "2028-01-31")])
    as_of = pd.Timestamp("2028-03-01")
    days = pd.Series(as_of + pd.to_timedelta([-1, 0, 30, 31, 61, 91], unit="D"))
    assert list(pharmacy.expiry_bucket(days, as_of)) == ["Expired", "<=30d", "<=30d", "<=60d", "<=90d", ">90d"]
    table = pharmacy.batch_table(data, as_of).set_index("batch_no")
    assert table.loc["OLD", "sold_after_expiry_units"] == 2 and table.loc["OLD", "bucket"] == "Expired"
    assert table.loc["NEW", "fefo_skips"] == 1 and table.loc["OLD", "fefo_skips"] == 0
    assert len(pharmacy.expiry_audit(data, as_of)) == 1


def test_missing_batch_and_expiry_degrade_quietly():
    data = sales([("2028-01-02", "A", 1, 10)])
    assert not pharmacy.has_batches(data)
    batches = pharmacy.batch_table(data, "2028-01-03")
    assert batches.empty and pharmacy.sku_batches(data, batches)["batch_count"].iloc[0] == 0


def test_headerless_batch_codes_are_found():
    frame = sample_data.pharmacy_dataframe()[["Bill No", "Bill Date", "Medicine Name", "Batch No", "Qty", "Rate",
                                              "Amount"]]
    text = frame.to_csv(index=False, header=False, date_format="%d-%m-%Y")
    table = parsers.parse_file("x.csv", text.encode())[0]["data"]
    assert detector.detect(table).mapping["batch_no"] == "col_3"


# ------------------------------------------------- pack pricing and reconciliation
def pack_frame(formula):
    rng = np.random.default_rng(5)
    qty = rng.integers(1, 40, 80)
    pack = rng.choice([10, 15, 30], 80)
    rate = rng.choice([23.5, 41.0, 87.5, 120.0], 80)
    return pd.DataFrame({"Item": rng.choice(["A tab", "B tab", "C tab"], 80), "Qty": qty, "Pack Size": pack,
                         "MRP": rate, "Amount": np.round(formula(qty, pack, rate), 2)})


def test_pack_pricing_reconciles():
    frame = pack_frame(lambda q, p, r: q * r / p)
    found = detector.detect(frame)
    assert found.mapping["revenue"] == "Amount" and found.mapping["pack_size"] == "Pack Size"
    assert any("pack size" in note for note in found.formulas)
    data, _ = cleaner.clean_table(frame, found.mapping, "p", drop_duplicates=False)
    result = detector.reconcile_pricing(data)
    assert result["status"] == "ok" and "pack_size" in result["mode"]


def test_tax_inclusive_and_broken_pricing_are_labelled():
    frame = pack_frame(lambda q, p, r: q * r * 1.12).drop(columns="Pack Size")
    found = detector.detect(frame)
    data, _ = cleaner.clean_table(frame, found.mapping, "p", drop_duplicates=False)
    assert detector.reconcile_pricing(data)["mode"] == "qty x price + 12% tax"
    frame["Amount"] = np.arange(80) * 7.3 + 1
    data, _ = cleaner.clean_table(frame, detector.detect(frame).mapping, "p", drop_duplicates=False)
    broken = detector.reconcile_pricing(data)
    assert broken["status"] == "mismatch" and "❌" in broken["badge"] and len(broken["mismatches"])


def test_bill_totals_and_payment_splits_count_once():
    frame, found, data = demo()
    assert found.mapping["revenue"] == "Amount" and found.extras["bill_total"] == "Bill Amount"
    assert {"pay_cash", "pay_card", "pay_upi"} <= set(found.extras)
    bills = pharmacy.bill_reconciliation(data)
    assert bills["line_revenue"] == pytest.approx(frame["Amount"].sum())
    assert bills["bill_total"] == pytest.approx(frame["Amount"].sum())
    assert sum(bills["payments"].values()) == pytest.approx(frame["Amount"].sum())
    assert bills["bills_mismatched"] == 0


# ------------------------------------------------------------ privacy and exports
def test_pii_is_found_and_redacted():
    frame, _, data = demo()
    assert pharmacy.pii_columns(frame) == ["Patient Name", "Doctor"]
    data["channel"] = "Dr. Demo Rao"
    safe = pharmacy.redact(data, {"Dr. Demo Rao"})
    assert safe["party"].isna().all() and (safe["channel"] == "Redacted").all()
    phones = pd.DataFrame({"col_0": ["9876543210", "9123456780"], "col_1": ["Pen", "Cup"]})
    assert pharmacy.pii_columns(phones) == ["col_0"]


def test_audit_workbook_and_briefing():
    _, _, data = demo()
    result = pharmacy.fortnights(data)
    batches = pharmacy.batch_table(data, "2026-12-31")
    assert batches["sold_after_expiry_units"].sum() > 0 and batches["flags"].str.contains("Price drift").any()
    bills = pharmacy.bill_reconciliation(data)
    sheets = {"Fortnight_Summary": result["summary"], "Batch_Breakdown": batches}
    book = pd.read_excel(io.BytesIO(exporter.to_excel(sheets)), sheet_name=None)
    assert list(book) == list(sheets)
    sections = pharmacy.briefing(result, batches, bills, lambda v: f"{v:,.0f}", 100.0)
    text = exporter.to_markdown(sections, "Pharmacy & Sales Briefing")
    assert "highest" in text and "Sold after expiry" in text and "Report total entered" in text


def test_pharmacy_demo_runs_in_the_app():
    app = AppTest.from_file(APP, default_timeout=120).run()
    next(b for b in app.button if b.label == "Load Pharmacy Demo").click().run()
    assert not app.exception and not app.error or all("expiry" in e.value for e in app.error)
    labels = [m.label for m in app.metric]
    assert "Line revenue" in labels and "Medicines issued" in labels
    next(r for r in app.radio if r.label == "15-day periods").set_value(pharmacy.ROLLING).run()
    assert not app.exception


def test_a_window_still_in_progress_is_not_reported_as_a_drop():
    rows = [(f"2028-01-{d:02d}", "A", 2, 20) for d in range(1, 21)]  # steady 2 a day, data stops on the 20th
    result = pharmacy.fortnights(sales(rows))
    assert list(result["periods"]["covered_days"]) == [15, 5]
    assert pharmacy.movers(result, 0, 1)["per_day_change"].iloc[0] == pytest.approx(0)


# ---------------------------------------------------- headerless hospital export
def headerless_export(rows: int = 240) -> pd.DataFrame:
    """Invented data laid out like a header-less ward export."""
    items = [("PARA 500MG TAB", 2.0), ("NS 100ML", 21.0), ("SYRINGE 5ML", 9.0),
             ("GLOVE BOX M", 450.0), ("PANTO 40MG INJ", 55.0), ("IV SET", 120.0)]
    people = [(f"Mr. Test {w}", f"ZZ{100200 + i}", 30 + i * 3, 3 + i)
              for i, w in enumerate(["Alpha", "Bravo", "Cedar", "Delta", "Ember", "Flint"])]
    staff = ["KIRAN", "MEENA", "ARJUN"]
    out = []
    for i in range(rows):
        bill = i // 4
        name, code, age, bed = people[bill % 6]
        item, price = items[(i * 5 + bill) % 6]
        qty = 1 + i % 7
        pct = (0, 10, 20)[i % 3]
        out.append([i + 1, "Direct Issue", code, bed, name, age, "DR.SOME ONE (GEN)", item, qty, price,
                    qty * price, f"2026-12-{1 + bill % 25:02d} 10:00", f"IPB{5000 + bill}", staff[bill % 3],
                    "Cash", ("Cash", "UPI", "Card")[bill % 7 % 3], pct, round(qty * price * pct / 100, 2)])
    return pd.DataFrame(out, columns=[f"col_{i}" for i in range(18)])


def test_headerless_people_details_are_all_found():
    frame = headerless_export()
    found = pharmacy.pii_columns(frame, detector.detect(frame).full_mapping())
    assert {"col_2", "col_4", "col_5", "col_6", "col_13"} <= set(found)
    assert not {"col_7", "col_8", "col_9", "col_10", "col_12", "col_15", "col_16", "col_17"} & set(found)


def test_payment_column_that_varies_beats_a_constant_one():
    assert detector.detect(headerless_export()).mapping["channel"] == "col_15"


def test_percentage_discount_is_detected_on_headerless_files():
    assert detector.detect(headerless_export()).mapping["discount"] == "col_17"


def test_patient_id_is_found_even_when_one_person_was_admitted_twice():
    frame = headerless_export(1200)
    people = [f"Mrs. Person {chr(65 + i % 26)}{chr(65 + i // 26)}" for i in range(40)]
    person = (frame.index // 4) % 40
    frame["col_4"] = [people[i] for i in person]
    frame["col_2"] = [f"ZZ{100200 + i}" for i in person]
    frame.loc[frame.index[-4:], "col_2"] = "ZZ999999"
    frame["col_5"], frame["col_3"] = 30 + person, 1 + person
    assert {"col_2", "col_3"} <= set(pharmacy.pii_columns(frame, detector.detect(frame).full_mapping()))


def _reconciliation_screen():
    import pandas as pd
    from src import pharmacy_ui
    data = pd.DataFrame({"product_name": ["A"], "quantity": [2.0], "unit_price": [50.0], "revenue": [100.0],
                         "discount": [10.0], "tax": [float("nan")], "bill_total": [float("nan")],
                         "order_id": ["B1"], "date": pd.to_datetime(["2026-12-01"]), "is_return": [False],
                         **{c: [float("nan")] for c in ["pack_rate", "pack_qty", "pack_size", "pay_cash",
                                                        "pay_card", "pay_upi", "pay_bank", "pay_ip", "pay_op"]},
                         "source": ["x"]})
    pharmacy_ui.reconciliation_tab(data, {}, {}, lambda v: f"{v:,.2f}")


def test_reconciliation_shows_discount_and_amount_after_it():
    app = AppTest.from_function(_reconciliation_screen, default_timeout=60).run()
    assert not app.exception
    shown = {m.label: m.value for m in app.metric}
    assert shown["Line discounts"] == "10.00" and shown["After discount"] == "90.00"

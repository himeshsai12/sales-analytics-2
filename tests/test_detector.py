import sqlite3

import numpy as np
import pandas as pd
import pytest

from src import cleaner, detector, parsers, sample_data

PRODUCTS = ["Paracetamol 500mg Tab", "Azithromycin 250mg Cap", "Cough Syrup 100ml", "Vitamin C 500mg Tab",
            "Pantoprazole 40mg Tab", "ORS Pack 21g", "Cetirizine 10mg Tab", "Insulin Inj 10ml",
            "Bandage 5cm", "Antacid Gel 200ml", "Metformin 500mg Tab", "Calcium 500mg Tab"]


def pharmacy_rows(bills=150, seed=3, extra_columns=0):
    """A headerless ERP-style export. Returns (rows, truth)."""
    rng = np.random.default_rng(seed)
    prices = dict(zip(PRODUCTS, [2.5, 21.4, 95.0, 3.2, 8.75, 22.0, 4.1, 410.0, 37.5, 120.0, 2.9, 6.6]))
    rows, revenue, serial = [], 0.0, 1
    for bill in range(bills):
        date = pd.Timestamp("2026-04-01") + pd.Timedelta(days=int(bill * 180 / bills))
        doctor = f"Dr. {rng.choice(['Rao', 'Khan', 'Iyer', 'Das'])}"
        mode = str(rng.choice(["CASH", "CARD", "UPI"]))
        lines = []
        for product in rng.choice(PRODUCTS, size=rng.integers(2, 6), replace=False):
            qty = int(rng.integers(1, 15))
            amount = round(qty * prices[product], 2)
            expiry = f"{rng.integers(1, 13):02d}/{rng.integers(28, 31)}"
            lines.append([str(serial), str(70000 + bill), date.strftime("%d-%m-%Y"), str(product), expiry,
                          str(qty), f"{prices[product]:.2f}", f"{amount:.2f}", f"{amount * 0.12:.2f}",
                          doctor, mode, "NULL"])
            revenue += amount
            serial += 1
        total = round(sum(float(x[7]) for x in lines), 2)
        for line in lines:
            line.insert(9, f"{total:.2f}")
            line += [f"X{rng.integers(1, 4)}"] * extra_columns
        rows += lines
    return rows, {"revenue": revenue, "rows": len(rows)}


def to_csv(rows):
    return "\n".join(",".join(r) for r in rows).encode()


def load(name, data, **kw):
    tables, _ = parsers.parse_file(name, data, **kw)
    return next(iter(tables.values()))


# (a) headerless export with qty * price = total and repeated bill totals
def test_headerless_export_is_understood():
    rows, truth = pharmacy_rows()
    frame = load("erp.csv", to_csv(rows))
    assert not frame.attrs["header"]["detected"]
    assert list(frame.columns)[:3] == ["col_0", "col_1", "col_2"] and len(frame) == truth["rows"]
    found = detector.detect(frame)
    expect = {"order_id": "col_1", "date": "col_2", "product_name": "col_3", "quantity": "col_5",
              "unit_price": "col_6", "revenue": "col_7", "tax": "col_8", "channel": "col_11"}
    assert {k: found.roles[k]["column"] for k in expect} == expect
    assert "col_9" in found.non_additive and "col_9" not in found.mapping.values()
    assert any("x" in r and "=" in r for r in found.roles["revenue"]["reasons"])
    assert found.roles["revenue"]["role_type"] == "additive_measure"
    assert found.profiles["col_4"].semantic == "expiry_date"
    assert found.profiles["col_0"].semantic == "id_or_code"
    assert found.profiles["col_10"].semantic == "party_or_doctor"
    assert found.confident()
    data, _ = cleaner.clean_table(frame, found.mapping, "erp")
    assert data["revenue"].sum() == pytest.approx(truth["revenue"])


def test_wide_export_with_30_plus_columns():
    rows, truth = pharmacy_rows(extra_columns=20)
    found = detector.detect(load("wide.csv", to_csv(rows)))
    assert len(found.profiles) >= 30
    assert [found.mapping[k] for k in ("product_name", "quantity", "unit_price", "revenue")] == \
        ["col_3", "col_5", "col_6", "col_7"]


def test_headers_are_kept_when_present_and_can_be_forced():
    frame = load("s.xlsx", sample_data.to_xlsx_bytes())
    assert frame.attrs["header"]["detected"] and "Product Name" in frame.columns
    assert detector.detect(frame).mapping["revenue"] == "Total Amount"
    rows, truth = pharmacy_rows(20)
    assert not load("x.csv", to_csv(rows), header="header").attrs["header"]["row"] is None
    assert len(load("x.csv", to_csv(rows), header="header")) == truth["rows"] - 1


def test_payment_named_amount_columns_are_not_summed():
    frame = pd.DataFrame({"Bill No": [1, 1, 2, 2, 3, 3, 4, 4], "Item": list("abcdabcd"),
                          "Qty": [2, 3, 4, 5, 2, 6, 3, 2], "Rate": [10, 20, 30, 40, 10, 20, 30, 40],
                          "Amount": [20, 60, 120, 200, 20, 120, 90, 80],
                          "Cash": [80, 80, 320, 320, 140, 140, 170, 170]})
    found = detector.detect(frame)
    assert found.mapping["revenue"] == "Amount" and "Cash" in found.non_additive


# (b) NULL strings and mixed currency formatting
def test_null_strings_and_currency():
    text = ("Item,Qty,Rate,Amount,Remarks,Department\n"
            'Pen,2,Rs. 10,"₹20.00",NULL,Stationery\nCup,NULL,INR 50,"$50",N/A,Home\n'
            'Bag,1,"1,200.00","1,200.00",-,Home\nPen,3,₹10,30,nan,Stationery\nNULL,1,5,5,,Home\n')
    frame = load("n.csv", text.encode())
    assert frame["Remarks"].isna().all()
    found = detector.detect(frame)
    assert found.profiles["Remarks"].null_rate == 1 and found.profiles["Qty"].null_rate == pytest.approx(0.2)
    data, report = cleaner.clean_table(frame, found.mapping, "n")
    assert data["revenue"].sum() == 1300 and report["missing_product_dropped"] == 1


# (c) transaction date vs expiry date
@pytest.mark.parametrize("names", [("col_a", "col_b"), ("Expiry", "Bill Date")])
def test_transaction_date_vs_expiry(names):
    bill = [f"{d:02d}-05-2026" for d in range(1, 21)]
    expiry = [f"{(d % 12) + 1:02d}-2028" for d in range(20)]
    values = {"Expiry": expiry, "Bill Date": bill, "col_a": expiry, "col_b": bill}
    frame = pd.DataFrame({names[0]: values[names[0]], names[1]: values[names[1]],
                          "Item": [f"Item {d % 7}" for d in range(20)], "Amount": range(100, 120)})
    found = detector.detect(frame)
    assert found.roles["date"]["column"] == names[1]
    assert found.profiles[names[0]].semantic == "expiry_date"


# (d) XML and SQL with missing optional fields
def test_xml_with_missing_optional_fields():
    xml = b"""<sales><sale><product>Pen</product><qty>2</qty><price>10</price><doctor>Dr. A</doctor></sale>
    <sale><product>Cup</product><price>50</price></sale><sale><product>Pen</product><qty>NULL</qty><price>10</price></sale></sales>"""
    frame = load("m.xml", xml)
    found = detector.detect(frame)
    assert found.roles["date"]["column"] is None and found.roles["category"]["confidence"] == 0
    data, _ = cleaner.clean_table(frame, found.mapping, "m")
    assert data["revenue"].sum() == 80


def test_sql_with_missing_fields_and_no_column_names():
    sql = b"INSERT INTO s (item, amount) VALUES ('Pen', 20), ('Cup', NULL), ('Bag', 90);"
    frame = load("a.sql", sql)
    found = detector.detect(frame)
    assert found.mapping["revenue"] == "amount" and found.mapping["quantity"] is None
    assert any("quantity" in w for w in found.warnings)
    bare = load("b.sql", b"INSERT INTO s VALUES ('Item','Qty','Price'), ('Pen',2,10), ('Cup',1,50), ('Bag',3,90);")
    assert list(bare.columns) == ["Item", "Qty", "Price"] and len(bare) == 3
    none = load("c.sql", b"INSERT INTO s VALUES ('Pen',2,10), ('Cup',1,50), ('Bag',3,90), ('Mat',4,25);")
    assert list(none.columns) == ["col_0", "col_1", "col_2"]


def test_sqlite_and_saved_mappings(tmp_path):
    path = tmp_path / "s.db"
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE s (item TEXT, amount REAL, note TEXT)")
        con.execute("INSERT INTO s VALUES ('Pen', 20, NULL)")
    found = detector.detect(load("s.db", path.read_bytes()))
    store = {found.signature: found.mapping}
    assert detector.import_mappings(detector.export_mappings(store).encode()) == store
    with pytest.raises(ValueError):
        detector.import_mappings(b"[1,2]")


def test_signature_depends_on_layout_not_values():
    a, _ = pharmacy_rows(40, seed=1)
    b, _ = pharmacy_rows(60, seed=2)
    assert detector.detect(load("a.csv", to_csv(a))).signature == detector.detect(load("b.csv", to_csv(b))).signature


def test_detection_is_deterministic():
    frame = load("e.csv", to_csv(pharmacy_rows(60)[0]))
    assert detector.detect(frame).roles == detector.detect(frame).roles


def test_tax_inclusive_column_is_pointed_out():
    frame = load("e.csv", to_csv(pharmacy_rows(60)[0]))
    frame["col_8"] = (frame["col_7"].astype(float) * 1.12).round(2).astype(str)
    found = detector.detect(frame)
    assert found.mapping["revenue"] == "col_7"
    assert any("tax-inclusive" in w for w in found.warnings)

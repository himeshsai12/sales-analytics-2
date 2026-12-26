import io
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import analytics, cleaner, exporter, parsers, sample_data

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def run(name, data, table=None):
    tables, _ = parsers.parse_file(name, data)
    frame = tables[table] if table else next(iter(tables.values()))
    mapping, _ = cleaner.detect_columns(frame)
    cleaned, report = cleaner.clean_table(frame, mapping, name)
    return cleaner.combine([cleaned]), report


def test_sample_formats_agree():
    frame = sample_data.sample_dataframe()
    expected = frame["Total Amount"].sum()
    for name, maker in (("a.xlsx", sample_data.to_xlsx_bytes), ("a.sql", sample_data.to_sql_bytes),
                        ("a.xml", sample_data.to_xml_bytes)):
        data, _ = run(name, maker(frame))
        assert data["revenue"].sum() == pytest.approx(expected), name
        assert data["quantity"].sum() == frame["Qty"].sum(), name
        assert data["date"].notna().all() and data["order_id"].notna().all(), name
        assert set(data["product_name"]) == set(frame["Product Name"]), name


def test_sql_comments_quotes_multirow_and_missing_semicolons():
    dump = """-- header; with semicolon
    /* block ( comment ; */
    CREATE TABLE `shop`.`sales` (`id` int, `product` varchar(50), `qty` int, `price` decimal(8,2), PRIMARY KEY (`id`)) ENGINE=InnoDB;
    INSERT INTO `shop`.`sales` VALUES (1,'O\\'Brien; (large)',2,10.50),(2,'it''s -- fine',NULL,3);
    INSERT INTO sales (id, product, qty, price) VALUES (3, N'Pen', 4, 2)
    INSERT IGNORE INTO sales VALUES (4,'Cup',1,5);
    """
    frame = parsers.parse_file("x.sql", dump.encode())[0]["sales"]
    assert list(frame["product"]) == ["O'Brien; (large)", "it's -- fine", "Pen", "Cup"]
    assert frame["price"].sum() == pytest.approx(20.5)


def test_postgres_copy_block():
    dump = "COPY public.sales (product, qty, price) FROM stdin;\nPen\t2\t5\nCup\t\\N\t7\n\\.\n"
    assert len(parsers.parse_file("p.sql", dump.encode())[0]["sales"]) == 2


def test_normalised_sql_tables_are_joined():
    dump = """INSERT INTO products (id, name, category, price) VALUES (1,'Pen','Stationery',10),(2,'Cup','Home',50);
    INSERT INTO orders (id, order_date) VALUES (7,'2026-01-05');
    INSERT INTO order_items (order_id, product_id, quantity) VALUES (7,1,3),(7,2,1);"""
    tables, _ = parsers.parse_file("n.sql", dump.encode())
    joined = parsers.join_lookups(tables, "order_items")
    mapping, _ = cleaner.detect_columns(joined)
    data, _ = cleaner.clean_table(joined, mapping, "n")
    assert data["revenue"].sum() == 80
    assert sorted(data["product_name"]) == ["Cup", "Pen"]
    assert data["date"].notna().all()


def test_sqlite_database():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "s.db"
        con = sqlite3.connect(path)
        con.execute("CREATE TABLE sales (item TEXT, qty INT, amount REAL)")
        con.execute("CREATE TABLE empty_table (x INT)")
        con.execute("INSERT INTO sales VALUES ('Pen', 2, 20)")
        con.commit()
        con.close()
        tables, notes = parsers.parse_file("s.db", path.read_bytes())
    assert list(tables) == ["sales"] and any("empty_table" in n for n in notes)


def test_nested_xml_with_namespace():
    xml = b"""<r:report xmlns:r="urn:x"><r:meta><r:by>me</r:by></r:meta>
    <r:store city="Hyd"><r:sale><r:product>Pen</r:product><r:qty>2</r:qty><r:amount>20</r:amount></r:sale>
    <r:sale><r:product>Cup</r:product><r:qty>1</r:qty><r:amount>50</r:amount></r:sale></r:store>
    <r:store city="Pune"><r:sale><r:product>Pen</r:product><r:qty>5</r:qty><r:amount>50</r:amount></r:sale></r:store></r:report>"""
    data, _ = run("n.xml", xml)
    assert len(data) == 3 and data["revenue"].sum() == 120
    assert set(data["region"]) == {"Hyd", "Pune"}


def test_messy_csv():
    text = ("Monthly report,,,\n\nItem Name;;;\n")
    text = ("My Shop Sales Report\nGenerated today\n\n"
            "Item Name;Qty;Unit Price;Total;Date\n"
            "usb cable;2;Rs. 100;₹200;03/04/2026\n"
            "USB Cable;1;100;100;25/04/2026\n"
            "USB Cable;1;100;100;25/04/2026\n"
            "Mouse;-1;500;-500;04/28/2026\n"
            "Grand Total;;;400;\n")
    data, report = run("m.csv", text.encode("utf-8"))
    assert report["duplicates_dropped"] == 1 and report["total_rows_removed"] == 1
    assert data["revenue"].sum() == -200
    assert data["product_name"].nunique() == 2 and data["is_return"].sum() == 1
    assert list(data["date"].dt.month) == [4, 4, 4]


@pytest.mark.parametrize("raw,value", [("₹1,23,456.50", 123456.5), ("$ 1,000", 1000), ("(200)", -200),
                                       ("€15", 15), ("£0.5", 0.5), ("abc", None)])
def test_numbers(raw, value):
    out = cleaner.to_number(pd.Series([raw]))[0]
    assert pd.isna(out) if value is None else out == value


@pytest.mark.parametrize("name,data", [("e.csv", b""), ("h.csv", b"product,qty,price\n"),
                                       ("e.sql", b"CREATE TABLE a (x int);"), ("b.xml", b"<a><b></a>"),
                                       ("z.xlsx", b"PK\x03\x04junk"), ("e.xml", b"<root/>")])
def test_bad_files_raise_friendly_error(name, data):
    with pytest.raises(parsers.ParseError):
        parsers.parse_file(name, data)


def test_analytics_and_exports():
    data, _ = run("a.sql", sample_data.to_sql_bytes())
    sku = analytics.assign_quadrants(analytics.assign_tiers(analytics.product_summary(data)))
    pairs = analytics.market_basket(data)
    sku = analytics.add_actions(sku, set(pairs["product_a"]))
    assert set(sku["tier"]) == {"High", "Medium", "Low"}
    assert set(sku["quadrant"]) == set(analytics.QUADRANTS)
    assert pd.Timestamp("2026-10-17") in set(analytics.anomalies(data)["date"])
    result = analytics.forecast(data)
    assert len(result["table"]) == 30
    assert (result["table"]["lower"] <= result["table"]["upper"]).all()
    assert len(pairs) and analytics.returns_summary(data)["return_rate"] > 0
    summary = analytics.executive_summary(data, sku, pairs, lambda v: f"{v:,.0f}")
    book = pd.read_excel(io.BytesIO(exporter.to_excel({"Products": exporter.product_report(sku)})))
    assert len(book) == len(sku)
    assert "<script>" not in exporter.to_html([("<script>", ["x"])], sku.head())
    assert exporter.to_markdown(summary).startswith("# SalesPulse")
    assert b"'=1+1" in exporter.to_csv(pd.DataFrame({"a": ["=1+1"]}))


def test_app_runs_with_demo_and_controls():
    app = AppTest.from_file(APP, default_timeout=90).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert any(m.label == "Total revenue" for m in app.metric)
    for radio in app.sidebar.radio:
        if radio.label == "Metric":
            radio.set_value("Quantity Sold")
        if radio.label == "Tier method":
            radio.set_value("Percentile")
    app.run()
    assert not app.exception
    next(t for t in app.toggle if "K-Means" in t.label).set_value(True).run()
    assert not app.exception
    for radio in app.sidebar.radio:
        if radio.label.startswith("Returns"):
            radio.set_value("Exclude them")
    app.run()
    assert not app.exception


def test_blank_cells_survive_currency_detection_and_excel_export():
    tables, _ = parsers.parse_file("b.csv", b"product,qty,price,note\nPen,1,$5,\nCup,,7,\n,,,x\n")
    assert cleaner.detect_currency(list(tables.values())) == "$"
    frame = tables["data"]
    assert exporter.to_excel({"raw": frame, "empty": frame.head(0), "nan": pd.DataFrame({"a": [None, float("nan")]})})


def test_same_sales_in_two_formats_are_flagged():
    a, _ = run("a.xlsx", sample_data.to_xlsx_bytes())
    b, _ = run("b.xml", sample_data.to_xml_bytes())
    found = cleaner.overlap_between_sources(cleaner.combine([a, b]))
    assert found and found[0][2] > 95
    assert not cleaner.overlap_between_sources(a)

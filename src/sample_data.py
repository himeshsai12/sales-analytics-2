"""Deterministic demo data, written as XLSX, SQL and XML."""
from __future__ import annotations

import io
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

# (product, category, price in INR, relative popularity)
CATALOG = [
    ("Wireless Earbuds Pro", "Electronics", 2499, 30), ("Smartwatch Fit 2", "Electronics", 3999, 18),
    ("Bluetooth Speaker Mini", "Electronics", 1499, 14), ("4K Action Camera", "Electronics", 12999, 2.2),
    ("Power Bank 20000mAh", "Electronics", 1799, 16), ("USB-C Cable 1m", "Accessories", 249, 40),
    ("Fast Charger 33W", "Accessories", 899, 24), ("Phone Case Clear", "Accessories", 299, 28),
    ("Screen Guard Tempered", "Accessories", 199, 26), ("Laptop Sleeve 15in", "Accessories", 799, 6),
    ("Mechanical Keyboard", "Computing", 3499, 7), ("Wireless Mouse", "Computing", 699, 17),
    ("27in Monitor", "Computing", 15999, 2.5), ("Webcam 1080p", "Computing", 1999, 4),
    ("USB Hub 7-Port", "Computing", 1199, 3), ("Ergonomic Chair", "Furniture", 8999, 1.6),
    ("Study Table", "Furniture", 4999, 1.8), ("LED Desk Lamp", "Home", 999, 9),
    ("Electric Kettle", "Home", 1299, 11), ("Water Bottle Steel", "Home", 449, 19),
    ("Yoga Mat", "Fitness", 699, 8), ("Resistance Bands Set", "Fitness", 499, 7),
    ("Dumbbell Pair 5kg", "Fitness", 1599, 3), ("Notebook A5 Pack", "Stationery", 199, 15),
    ("Gel Pens Box", "Stationery", 149, 13), ("Fountain Pen Gift", "Stationery", 1299, 0.6),
    ("Wired Earphones", "Electronics", 399, 1.0), ("CD Storage Wallet", "Accessories", 349, 0.3),
    ("VGA Adapter", "Computing", 299, 0.4), ("Scented Candle Set", "Home", 599, 0.7),
]
PAIRS = {"Wireless Mouse": "Mechanical Keyboard", "Phone Case Clear": "Screen Guard Tempered",
         "Fast Charger 33W": "USB-C Cable 1m", "Yoga Mat": "Resistance Bands Set"}
STALLED = {"CD Storage Wallet", "VGA Adapter"}


def sample_dataframe(seed: int = 7, orders: int = 2600) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2026-06-01", "2026-11-30", freq="D")
    weight = np.where(days.dayofweek >= 5, 1.5, 1.0) * np.linspace(0.85, 1.25, len(days))
    popularity = np.array([c[3] for c in CATALOG], float)
    popularity /= popularity.sum()
    info = {c[0]: c for c in CATALOG}
    rows = []

    def add(order, date, name, qty, region, channel):
        _, category, price, _ = info[name]
        price = round(price * rng.choice([1.0, 1.0, 1.0, 0.95, 0.9]), 2)
        rows.append({"Invoice No": order, "Order Date": date, "Product Name": name, "Category": category,
                     "Qty": int(qty), "Unit Price": price, "Total Amount": round(qty * price, 2),
                     "Region": region, "Sales Channel": channel})

    order_dates = np.sort(rng.choice(len(days), size=orders, p=weight / weight.sum()))
    for i, day in enumerate(order_dates):
        date, order = days[day], f"INV-{10001 + i}"
        region = rng.choice(["South", "North", "West", "East"], p=[0.35, 0.25, 0.25, 0.15])
        channel = rng.choice(["Online", "Retail", "Marketplace"], p=[0.5, 0.3, 0.2])
        basket = set(rng.choice(len(CATALOG), size=rng.choice([1, 2, 3], p=[0.65, 0.25, 0.1]), p=popularity))
        names = [CATALOG[j][0] for j in basket]
        names += [PAIRS[n] for n in names if n in PAIRS and rng.random() < 0.5 and PAIRS[n] not in names]
        for name in names:
            if name in STALLED and date > pd.Timestamp("2026-09-15"):
                continue
            cheap = info[name][2] < 500
            add(order, date, name, rng.integers(1, 5 if cheap else 3), region, channel)

    for i in range(45):  # a flash-sale spike for the anomaly detector
        add(f"INV-F{i:03d}", pd.Timestamp("2026-10-17"), "Wireless Earbuds Pro", rng.integers(1, 4),
            "South", "Online")
    frame = pd.DataFrame(rows)
    returns = frame.sample(60, random_state=seed).copy()
    returns["Invoice No"] = returns["Invoice No"] + "-R"
    returns["Order Date"] = (returns["Order Date"] + pd.Timedelta(days=5)).clip(upper=days[-1])
    returns[["Qty", "Total Amount"]] *= -1
    return pd.concat([frame, returns], ignore_index=True).sort_values(
        ["Order Date", "Invoice No"]).reset_index(drop=True)


def to_xlsx_bytes(frame: pd.DataFrame | None = None) -> bytes:
    """A deliberately messy report: title rows, text currency and duplicate lines."""
    frame = sample_dataframe() if frame is None else frame
    messy = frame.copy().astype(object)
    for i in range(0, len(messy), 17):
        messy.at[i, "Total Amount"] = f"₹{frame.at[i, 'Total Amount']:,.2f}"
    messy = pd.concat([messy, messy.iloc[5:17]], ignore_index=True)
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="xlsxwriter", datetime_format="dd-mm-yyyy") as writer:
        messy.to_excel(writer, sheet_name="Sales", index=False, startrow=3)
        sheet = writer.sheets["Sales"]
        sheet.write(0, 0, "SalesPulse demo — half-year sales report")
        sheet.write(1, 0, "All amounts in INR")
        sheet.set_column(0, 8, 18)
    return buffer.getvalue()


def to_sql_bytes(frame: pd.DataFrame | None = None) -> bytes:
    frame = sample_dataframe() if frame is None else frame
    quote = lambda s: "'" + str(s).replace("'", "''") + "'"
    lines = ["-- SalesPulse demo dump", "/* multi-row INSERT statements */",
             "CREATE TABLE sales (", "  invoice_no VARCHAR(20),", "  order_date DATE,",
             "  product_name VARCHAR(80),", "  category VARCHAR(40),", "  quantity INT,",
             "  unit_price DECIMAL(10,2),", "  total_amount DECIMAL(12,2),", "  region VARCHAR(20),",
             "  channel VARCHAR(20)", ");", ""]
    rows = [f"({quote(r[0])}, {quote(r[1].date())}, {quote(r[2])}, {quote(r[3])}, {r[4]}, {r[5]}, {r[6]}, "
            f"{quote(r[7])}, {quote(r[8])})" for r in frame.itertuples(index=False, name=None)]
    for start in range(0, len(rows), 500):
        lines.append("INSERT INTO sales VALUES\n" + ",\n".join(rows[start:start + 500]) + ";")
    return "\n".join(lines).encode("utf-8")


def to_xml_bytes(frame: pd.DataFrame | None = None) -> bytes:
    """Nested: report > order > items > item > product."""
    frame = sample_dataframe() if frame is None else frame
    root = ET.Element("salesReport", currency="INR")
    for number, lines in frame.groupby("Invoice No", sort=False):
        head = lines.iloc[0]
        order = ET.SubElement(root, "order", invoice_no=str(number))
        ET.SubElement(order, "order_date").text = str(head["Order Date"].date())
        ET.SubElement(order, "region").text = head["Region"]
        ET.SubElement(order, "channel").text = head["Sales Channel"]
        items = ET.SubElement(order, "items")
        for _, line in lines.iterrows():
            item = ET.SubElement(items, "item")
            product = ET.SubElement(item, "product", category=line["Category"])
            ET.SubElement(product, "name").text = line["Product Name"]
            ET.SubElement(item, "quantity").text = str(line["Qty"])
            ET.SubElement(item, "unit_price").text = str(line["Unit Price"])
            ET.SubElement(item, "amount").text = str(line["Total Amount"])
    ET.indent(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


MEDICINES = [  # (name, unit price, popularity)
    ("Paracetamol 500mg Tab", 2.5, 30), ("Azithromycin 250mg Tab", 21.4, 9), ("Cough Syrup 100ml", 95.0, 7),
    ("Vitamin C 500mg Tab", 3.2, 14), ("Pantoprazole 40mg Tab", 8.75, 18), ("ORS Sachet 21g", 22.0, 11),
    ("Cetirizine 10mg Tab", 4.1, 16), ("Insulin Glargine Inj", 410.0, 3), ("Metformin 500mg Tab", 2.9, 22),
    ("Amoxicillin 500mg Cap", 11.0, 10), ("Calcium 500mg Tab", 6.6, 8), ("Antacid Gel 200ml", 120.0, 4),
    ("Salbutamol Inhaler", 165.0, 2), ("Ondansetron 4mg Tab", 5.5, 1), ("Diclofenac Gel 30g", 78.0, 5),
]


def pharmacy_dataframe(seed: int = 11, bills: int = 900) -> pd.DataFrame:
    """Invented pharmacy bills with batches, expiry dates, payment splits and fictional names."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2026-07-01", "2026-12-20", freq="D")
    weights = np.array([m[2] for m in MEDICINES], float)
    weights /= weights.sum()
    batches = {}
    for i, (name, price, _) in enumerate(MEDICINES):
        expiries = [pd.Timestamp("2027-01-31") + pd.offsets.MonthEnd(int(rng.integers(0, 18))) for _ in range(3)]
        batches[name] = [(f"B{i:02d}{k}A{rng.integers(10, 99)}", expiry, price) for k, expiry in enumerate(sorted(expiries))]
    # deliberate audit cases: one expired batch still sold, one price jump
    code, _, price = batches["Cough Syrup 100ml"][0]
    batches["Cough Syrup 100ml"][0] = (code, pd.Timestamp("2026-10-31"), price)
    code, expiry, price = batches["Pantoprazole 40mg Tab"][2]
    batches["Pantoprazole 40mg Tab"][2] = (code, expiry, round(price * 1.3, 2))

    rows = []
    for n, day in enumerate(np.sort(rng.integers(0, len(days), bills))):
        date = days[day]
        patient = f"Patient {rng.integers(1000, 9999)}"
        doctor = f"Dr. {rng.choice(['Demo Rao', 'Demo Khan', 'Demo Iyer'])}"
        mode = str(rng.choice(["Cash", "Card", "UPI"], p=[0.5, 0.2, 0.3]))
        lines = []
        for j in rng.choice(len(MEDICINES), size=rng.integers(1, 5), replace=False, p=weights):
            name = MEDICINES[j][0]
            stage = min(int(day / len(days) * 3), 2)
            batch, expiry, price = batches[name][stage if rng.random() < 0.85 else int(rng.integers(0, 3))]
            qty = int(rng.integers(1, 4 if price > 50 else 16))
            lines.append({"Bill No": 5001 + n, "Bill Date": date, "Medicine Name": name, "Batch No": batch,
                          "Expiry": f"{expiry:%m/%y}", "Qty": qty, "Rate": price, "Amount": round(qty * price, 2)})
        total = round(sum(x["Amount"] for x in lines), 2)
        for line in lines:
            line.update({"Bill Amount": total, "Cash": total if mode == "Cash" else 0.0,
                         "Card": total if mode == "Card" else 0.0, "UPI": total if mode == "UPI" else 0.0,
                         "Patient Name": patient, "Doctor": doctor})
        rows += lines
    return pd.DataFrame(rows)


if __name__ == "__main__":  # python -m src.sample_data  -> refresh sample_data/
    from pathlib import Path

    folder = Path(__file__).resolve().parent.parent / "sample_data"
    folder.mkdir(exist_ok=True)
    data = sample_dataframe()
    (folder / "sample_sales.xlsx").write_bytes(to_xlsx_bytes(data))
    (folder / "sample_sales.sql").write_bytes(to_sql_bytes(data))
    (folder / "sample_sales.xml").write_bytes(to_xml_bytes(data))
    pharmacy_dataframe().to_csv(folder / "pharmacy_sales.csv", index=False, date_format="%d-%m-%Y")

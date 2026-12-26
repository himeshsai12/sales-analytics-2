# SalesPulse Analytics

Upload Excel, CSV, SQL, SQLite or XML sales reports and get a dashboard that sorts products into
High, Medium and Low sellers, finds dead stock, forecasts the next 30 days and exports reports.
No API keys. The app's code sends your data to no other service and keeps no copy on disk
(SQLite uploads use a temporary file that is deleted straight after reading).

## Run it locally

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Python 3.11 or newer. Click **Load Sample Dataset** to try it.

## Deploy to Streamlit Community Cloud

1. Create an empty repository on GitHub, for example `salespulse-analytics`.
2. From this folder:
   ```bash
   git init
   git add .
   git commit -m "SalesPulse Analytics"
   git branch -M main
   git remote add origin https://github.com/<your-username>/salespulse-analytics.git
   git push -u origin main
   ```
3. Sign in at https://share.streamlit.io with GitHub.
4. Click **Create app**, choose to deploy from a GitHub repository, and set
   Repository `<your-username>/salespulse-analytics`, Branch `main`, Main file path `app.py`.
5. Under **Advanced settings** pick Python 3.12, then click **Deploy**.
6. The app gets a `*.streamlit.app` address you can share. Later pushes to `main` redeploy it.

A public link means anyone can use the app. Ask visitors to upload only non-confidential data,
because files are processed on Streamlit's servers.

## Project layout

```
app.py                  Streamlit UI: sidebar, eight tabs
src/parsers.py          Excel, CSV, SQL dump, SQLite and XML readers
src/detector.py         Header rows, column profiles, math checks, role confidence
src/schema_ui.py        Detected-schema panel, overrides, preview, saved mappings
src/pharmacy.py         15-day cycles, batches, expiry, reorder, reconciliation, privacy
src/pharmacy_ui.py      The three pharmacy tabs and the audit pack
src/cleaner.py          Number and date cleaning, merging
src/analytics.py        Tiers, matrix, K-Means, forecast, anomalies, basket, simulator, summary
src/charts.py           Plotly figures
src/exporter.py         CSV, Excel, HTML and Markdown exports
src/sample_data.py      Demo data generator (python -m src.sample_data)
sample_data/            The same demo sales as .xlsx, .sql and .xml
tests/                  pip install pytest && python -m pytest
.streamlit/config.toml  Theme and upload limit
```

The three sample files hold the **same** sales. Try them one at a time; loading two together
doubles the totals, and the app warns you.

## How products are classified

| Label | Rule |
|---|---|
| Pareto ABC | Products ranked by the metric: High up to 80% cumulative, Medium to 95%, Low after that (adjustable) |
| Percentile | Top 20% High, bottom 20% Low, rest Medium (adjustable) |
| Stars / Volume Drivers / High-Ticket Niche / Dead Stock Risk | Above or below the median units and median revenue |
| Restock | High tier with a sale in the last 45 days of the data |
| Discount | Low tier that is also a dead-stock risk or stalled |
| Bundle | Bought with another product, high volume at low revenue, or a remaining slow mover |
| Maintain | Everything else |

## Schema and measure detection

Every table goes through `src/detector.py` before analysis:

- **Header row:** the first 10 rows are scored. If none looks like a header, columns become `col_0 ... col_n`.
  Force the choice under **Header rows** in the sidebar.
- **Column profile:** missing values (`NULL`, `N/A`, `NaN`, `-`, blank), distinct values, range and skew.
- **Math checks:** finds `quantity x price = total`, tax ratios, and bill totals that repeat on every line.
- **Dates:** separates the sale date from expiry dates.
- **Inspector:** shows each role with a confidence score and reason, lets you override it and preview totals.
  Below 60% confidence on product or money columns, the app waits for **Lock in mapping**.
- **Memory:** a locked mapping is reused for files with the same layout during the session.
  Export it as JSON to keep it between sessions.

Confidence scores are rule-based ratings, not measured probabilities.

## Pharmacy features

- **15-Day Cycles:** highest, lowest, mean and median per medicine for calendar halves (1-15, 16-end) or
  15-day windows ending on the latest date. Based on the sale date, never expiry. Lowest means lowest among
  medicines with net units above zero; the rest are counted as dormant.
- **Batches & Expiry:** one row per medicine plus a batch drilldown, price drift against sibling batches,
  expiry buckets, sales dated after expiry, and FEFO skips (inferred from sales order, so verify them).
- **Reconciliation & PII:** line amounts vs bill totals vs cash/card/UPI/bank/IP/OP splits, pack pricing
  check, redaction and an anonymised copy of the source table.
- **Audit pack:** six-sheet Excel workbook and an HTML or Markdown briefing.

A sales export does not show stock on the shelf. Expiry buckets cover batches that were sold, and days of
cover needs stock you enter or a stock column.

## Verify with your own export

1. `pip install -r requirements.txt pytest` then `python -m pytest`.
2. Make a copy of the export for testing. `streamlit run app.py`, upload it, and open
   **Detected Schema & Measures**. Check product, quantity, price, revenue, sale date, batch and expiry.
   Map payment columns with **Show pack pricing, payment split and privacy fields**.
3. In **Cleaning options**, turn off "Drop exact duplicate rows" if two identical lines can be genuine.
4. Under **Reconciliation & PII**, enter the total printed on your report. The difference should be zero.
   If not, check the date filter, returns, duplicates and whether the report total includes tax.
5. Pick five bills and compare their lines with the source system.
6. Check a few expired or drift-flagged batches against the physical records.
7. Before sharing, open the anonymised copy and confirm no names or phone numbers remain.

## Edge cases handled

- **Excel/CSV:** title rows above the header, footer total rows, currency symbols and commas,
  Indian digit grouping, decimal commas, `(200)` negatives, `;` and tab delimiters, mixed dates,
  "xls" files that are really text.
- **SQL:** comments, multi-row `INSERT`, quotes and semicolons inside strings, missing semicolons,
  `REPLACE`/`INSERT IGNORE`, PostgreSQL `COPY`, joining `*_id` lookup tables. SQL is parsed, never run.
- **SQLite:** tables and views, opened query-only.
- **XML:** attributes, namespaces, nested orders and items, custom entities rejected.
- **Data:** empty tables, duplicates, returns, cancelled orders, the same report loaded twice.
- **Performance:** `@st.cache_data` caches file parsing, cleaning, the forecast, anomalies and basket analysis.

## Limits

- Ambiguous dates such as 03/04 are read day-first; change this under **Cleaning options**.
- "Drop exact duplicate rows" also drops two genuinely identical lines in a file with no line ID.
  Turn it off if your report can contain those.
- The forecast is a linear trend with a weekday pattern. It ignores holidays and yearly seasons,
  and the app shows its back-test error.
- The simulator estimates stock and cost when your file has neither.
- Amounts are not converted between currencies.
- `.sql` support covers `INSERT` and `COPY` data, not stored procedures or `INSERT ... SELECT`.
- Very large files can exceed the memory of a free Streamlit Cloud app.

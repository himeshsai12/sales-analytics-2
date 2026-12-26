"""Tiering, matrix, clustering, forecasting, anomalies, baskets and simulation."""
from __future__ import annotations

from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

TIERS = ["High", "Medium", "Low"]
QUADRANTS = ["Stars", "Volume Drivers", "High-Ticket Niche", "Dead Stock Risk"]


def product_summary(data: pd.DataFrame) -> pd.DataFrame:
    """One row per product. Returns are already negative, so totals are net."""
    frame = data.assign(
        _sale=~data["is_return"],
        _returned=np.where(data["is_return"], -data["quantity"], 0.0),
        _sale_date=data["date"].where(~data["is_return"]),
        _sale_price=data["unit_price"].where(~data["is_return"]),
    )
    grouped = frame.groupby("product_name", sort=False)
    sku = grouped.agg(
        category=("category", "first"), quantity=("quantity", "sum"), revenue=("revenue", "sum"),
        lines=("_sale", "sum"), returned_units=("_returned", "sum"),
        first_sale=("_sale_date", "min"), last_sale=("_sale_date", "max"),
        list_price=("_sale_price", "median"),
    ).reset_index()
    sku["avg_price"] = np.where(sku["quantity"] > 0, sku["revenue"] / sku["quantity"].where(sku["quantity"] > 0),
                                sku["list_price"])
    sku["avg_price"] = sku["avg_price"].fillna(0).astype(float)
    for column, how in (("unit_cost", "median"), ("stock", "last")):
        source = data.sort_values("date") if how == "last" else data
        sku[column] = sku["product_name"].map(source.groupby("product_name")[column].agg(how))
    total = sku["revenue"].clip(lower=0).sum()
    sku["revenue_share"] = sku["revenue"].clip(lower=0) / total * 100 if total else 0.0
    end = data["date"].max()
    sku["days_since_sale"] = (end - sku["last_sale"]).dt.days if pd.notna(end) else np.nan
    return sku


def assign_tiers(sku: pd.DataFrame, metric: str = "revenue", method: str = "Pareto ABC",
                 high: float = 80, medium: float = 95, top_pct: float = 20,
                 bottom_pct: float = 20) -> pd.DataFrame:
    """Sort by the metric and label each product High / Medium / Low."""
    out = sku.sort_values([metric, "product_name"], ascending=[False, True]).reset_index(drop=True)
    values = out[metric].clip(lower=0)
    total = values.sum()
    out["metric_share"] = values / total * 100 if total else 0.0
    out["cumulative_share"] = out["metric_share"].cumsum()
    n = len(out)
    if method == "Pareto ABC":
        before = out["cumulative_share"] - out["metric_share"]
        tier = np.select([before < high - 1e-9, before < medium - 1e-9], ["High", "Medium"], "Low")
    else:
        position = np.arange(n)
        n_high = max(1, int(round(n * top_pct / 100))) if top_pct else 0
        n_low = min(int(round(n * bottom_pct / 100)), n - n_high)
        tier = np.where(position < n_high, "High", np.where(position >= n - n_low, "Low", "Medium"))
    out["tier"] = np.where(out[metric] <= 0, "Low", tier)
    return out


def assign_quadrants(sku: pd.DataFrame) -> pd.DataFrame:
    """Median split on volume and revenue ('high' means strictly above the median)."""
    out = sku.copy()
    high_qty = out["quantity"] > out["quantity"].median()
    high_rev = out["revenue"] > out["revenue"].median()
    out["quadrant"] = np.select([high_qty & high_rev, high_qty, high_rev], QUADRANTS[:3], QUADRANTS[3])
    return out


# NumPy only: Windows Application Control can block scikit-learn's compiled files.
def _kmeans(points: np.ndarray, k: int, starts: int = 10, seed: int = 42) -> np.ndarray:
    """Lloyd's algorithm with k-means++ seeding; keeps the tightest of several starts."""
    rng = np.random.default_rng(seed)
    best, best_cost = None, np.inf
    for _ in range(starts):
        centres = points[[rng.integers(len(points))]]
        while len(centres) < k:
            far = ((points[:, None] - centres) ** 2).sum(axis=2).min(axis=1)
            centres = np.vstack([centres, points[rng.choice(len(points), p=far / far.sum())]])
        for _ in range(300):
            distance = ((points[:, None] - centres) ** 2).sum(axis=2)
            labels = distance.argmin(axis=1)
            moved = np.array([points[labels == i].mean(axis=0) if (labels == i).any() else centres[i]
                              for i in range(k)])
            if np.allclose(moved, centres):
                break
            centres = moved
        cost = distance.min(axis=1).sum()
        if cost < best_cost:
            best, best_cost = labels, cost
    return best


def _ridge(x: np.ndarray, y: np.ndarray, alpha: float = 1.0):
    """Ridge regression with an unpenalised intercept; returns a predict function."""
    x_mean, y_mean = x.mean(axis=0), y.mean()
    centred = x - x_mean
    weights = np.linalg.solve(centred.T @ centred + alpha * np.eye(x.shape[1]), centred.T @ (y - y_mean))
    return lambda new: y_mean + (new - x_mean) @ weights


def kmeans_segments(sku: pd.DataFrame, k: int = 3) -> pd.Series:
    """Cluster on log-scaled, standardised (quantity, revenue, price)."""
    features = np.log1p(sku[["quantity", "revenue", "avg_price"]].clip(lower=0).to_numpy(float))
    k = min(k, len(np.unique(features, axis=0)))
    if k < 2:
        return pd.Series("Segment 1", index=sku.index)
    spread = features.std(axis=0)
    scaled = (features - features.mean(axis=0)) / np.where(spread == 0, 1, spread)
    labels = _kmeans(scaled, k)
    order = sku.groupby(labels)["revenue"].mean().sort_values(ascending=False).index
    names = {label: f"Segment {rank + 1}" for rank, label in enumerate(order)}
    return pd.Series([names[x] for x in labels], index=sku.index)


def add_actions(sku: pd.DataFrame, bundle_products: set[str] = frozenset()) -> pd.DataFrame:
    """Restock / Maintain / Bundle / Discount, with the reason."""
    out = sku.copy()
    actions, reasons = [], []
    for row in out.itertuples():
        stale = pd.notna(row.days_since_sale) and row.days_since_sale > 45
        if row.tier == "High" and not stale:
            action, reason = "Restock", "Top performer that is still selling"
        elif row.tier == "High":
            action, reason = "Maintain", f"Top performer, but no sale in {int(row.days_since_sale)} days"
        elif row.tier == "Low" and (row.quadrant == "Dead Stock Risk" or stale):
            action, reason = "Discount", "Low volume and revenue" if not stale else "Sales have stalled"
        elif row.product_name in bundle_products:
            action, reason = "Bundle", "Often bought with another product"
        elif row.quadrant == "Volume Drivers":
            action, reason = "Bundle", "Sells in volume at a low price: pair with higher-value items"
        elif row.tier == "Low":
            action, reason = "Bundle", "Slow mover: attach to a stronger product"
        else:
            action, reason = "Maintain", "Steady performer"
        actions.append(action)
        reasons.append(reason)
    out["action"], out["reason"] = actions, reasons
    return out


def time_series(data: pd.DataFrame, value: str) -> tuple[pd.Series, str]:
    """Aggregate at the data's own rhythm: daily, weekly or monthly."""
    dated = data.dropna(subset=["date"])
    if dated.empty:
        return pd.Series(dtype=float), "D"
    days = dated["date"].dt.normalize()
    unique = np.sort(days.unique())
    gap = np.median(np.diff(unique)).astype("timedelta64[D]").astype(int) if len(unique) > 1 else 1
    freq = "MS" if gap >= 25 else "W" if gap >= 6 else "D"
    series = dated.groupby(days)[value].sum().resample(freq).sum()
    return series.astype(float), freq


def _design(index: pd.DatetimeIndex, origin: pd.Timestamp, weekly: bool) -> np.ndarray:
    t = ((index - origin).days.to_numpy() / 30.0).reshape(-1, 1)
    if not weekly:
        return t
    dummies = np.eye(7)[index.dayofweek.to_numpy()]
    return np.hstack([t, dummies])


def forecast(data: pd.DataFrame, value: str = "revenue", horizon_days: int = 30) -> dict | None:
    """Linear trend (+ day-of-week effect) with a ~95% band from the residuals."""
    series, freq = time_series(data, value)
    minimum = {"D": 14, "W": 8, "MS": 4}[freq]
    if len(series) < minimum:
        return None
    steps = {"D": horizon_days, "W": int(np.ceil(horizon_days / 7)), "MS": 1}[freq]

    def fit_predict(train: pd.Series, future: pd.DatetimeIndex):
        train = train.tail({"D": 180, "W": 52, "MS": 24}[freq])
        weekly = freq == "D" and len(train) >= 28
        predict = _ridge(_design(train.index, train.index[0], weekly), train.to_numpy(float))
        residual = train.to_numpy() - predict(_design(train.index, train.index[0], weekly))
        return predict(_design(future, train.index[0], weekly)), residual

    future = pd.date_range(series.index[-1], periods=steps + 1, freq=freq)[1:]
    predicted, residual = fit_predict(series, future)
    spread = 1.96 * np.std(residual, ddof=1)
    widen = np.sqrt(1 + np.arange(1, steps + 1) / len(series))
    table = pd.DataFrame({
        "date": future,
        "forecast": np.clip(predicted, 0, None),
        "lower": np.clip(predicted - spread * widen, 0, None),
        "upper": np.clip(predicted + spread * widen, 0, None),
    })
    error = None
    holdout = {"D": 14, "W": 4, "MS": 1}[freq]
    if len(series) >= minimum + holdout:
        past, actual = series.iloc[:-holdout], series.iloc[-holdout:]
        guess = np.clip(fit_predict(past, actual.index)[0], 0, None)
        if np.abs(actual).sum():
            error = float(np.abs(actual - guess).sum() / np.abs(actual).sum() * 100)
    return {"history": series, "table": table, "freq": freq,
            "total": float(table["forecast"].sum()), "backtest_error": error}


def anomalies(data: pd.DataFrame, method: str = "Z-score", threshold: float = 3.5) -> pd.DataFrame:
    """Flag periods far from their rolling median and name the products behind them."""
    columns = ["date", "type", "revenue", "typical", "score", "drivers"]
    series, freq = time_series(data, "revenue")
    if len(series) < 10:
        return pd.DataFrame(columns=columns)
    window = {"D": 15, "W": 9, "MS": 5}[freq]
    typical = series.rolling(window, center=True, min_periods=3).median()
    residual = series - typical
    if method == "IQR":
        q1, q3 = residual.quantile([0.25, 0.75])
        iqr = q3 - q1
        flags = (residual > q3 + 1.5 * iqr) | (residual < q1 - 1.5 * iqr)
        score = residual / iqr if iqr else residual * 0
    else:  # robust (median/MAD) z-score, so spikes don't hide themselves
        mad = (residual - residual.median()).abs().median()
        scale = mad / 0.6745 if mad else residual.std()
        score = (residual - residual.median()) / scale if scale else residual * 0
        flags = score.abs() > threshold
    if not flags.any():
        return pd.DataFrame(columns=columns)

    dated = data.dropna(subset=["date"]).copy()
    period = {"D": "D", "W": "W-SUN", "MS": "M"}[freq]
    dated["_period"] = dated["date"].dt.to_period(period)
    matrix = dated.pivot_table(index="_period", columns="product_name", values="revenue",
                               aggfunc="sum", fill_value=0)
    usual = matrix.sum() / len(series)
    rows = []
    for date in series.index[flags]:
        key = pd.Period(date, freq=period)
        actual = matrix.loc[key] if key in matrix.index else usual * 0
        change = actual - usual
        spike = residual[date] > 0
        movers = change.sort_values(ascending=not spike).head(3)
        movers = movers[movers > 0] if spike else movers[movers < 0]
        drivers = ", ".join(f"{name} ({delta:+,.0f})" for name, delta in movers.items())
        rows.append({"date": date, "type": "Spike" if spike else "Drop", "revenue": series[date],
                     "typical": typical[date], "score": round(float(score[date]), 1),
                     "drivers": drivers or "No single product"})
    return pd.DataFrame(rows, columns=columns).sort_values("date", ascending=False)


def returns_summary(data: pd.DataFrame) -> dict:
    sales, returns = data[~data["is_return"]], data[data["is_return"]]
    gross, refunded = float(sales["revenue"].sum()), float(-returns["revenue"].sum())
    sold, back = float(sales["quantity"].sum()), float(-returns["quantity"].sum())
    top = (returns.groupby("product_name")[["quantity", "revenue"]].sum().abs()
           .sort_values("revenue", ascending=False).head(10).reset_index())
    return {"gross": gross, "refunded": refunded, "net": gross - refunded, "units_returned": back,
            "return_rate": back / sold * 100 if sold else 0.0, "top": top}


def market_basket(data: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """Most frequent product pairs within an order, with confidence and lift."""
    columns = ["product_a", "product_b", "orders_together", "confidence_pct", "lift"]
    sales = data[~data["is_return"]].dropna(subset=["order_id"])
    if sales.empty:
        return pd.DataFrame(columns=columns)
    baskets = sales.groupby(["source", "order_id"])["product_name"].agg(lambda s: sorted(set(s)))
    items, pairs = Counter(), Counter()
    for basket in baskets:
        items.update(basket)
        if 1 < len(basket) <= 40:  # very large invoices are wholesale noise
            pairs.update(combinations(basket, 2))
    n = len(baskets)
    rows = []
    for (a, b), count in pairs.most_common(200):
        if count < 2:
            continue
        if items[b] < items[a]:
            a, b = b, a  # confidence reads "buyers of A also buy B"
        rows.append((a, b, count, round(count / items[a] * 100, 1), round(count * n / (items[a] * items[b]), 2)))
    return pd.DataFrame(rows, columns=columns).head(top)


def simulate_clearance(plan: pd.DataFrame, discount_pct: float, clear_pct: float,
                       horizon_days: int, period_days: int) -> tuple[pd.DataFrame, dict]:
    """Compare 'keep full price' with 'discount and clear' over the same horizon.

    `plan` needs: product_name, price, stock, unit_cost, quantity (units sold in period).
    """
    t = plan.copy()
    stock = t["stock"].clip(lower=0)
    daily = t["quantity"].clip(lower=0) / max(period_days, 1)
    t["baseline_units"] = np.minimum(stock, daily * horizon_days)
    # A promotion never sells fewer units than would have sold anyway.
    t["scenario_units"] = np.maximum(stock * clear_pct / 100, t["baseline_units"])
    t["new_price"] = t["price"] * (1 - discount_pct / 100)
    for case, price in (("baseline", t["price"]), ("scenario", t["new_price"])):
        units = t[f"{case}_units"]
        t[f"{case}_revenue"] = units * price
        t[f"{case}_profit"] = units * (price - t["unit_cost"])
        t[f"{case}_stock_value"] = (stock - units) * t["unit_cost"]
    totals = {col: float(t[col].sum()) for col in t.columns
              if col.startswith(("baseline_", "scenario_"))}
    value_at_new_price = float((t["baseline_units"] * t["new_price"]).sum())
    totals["breakeven_units"] = (totals["baseline_units"] * totals["baseline_revenue"] / value_at_new_price
                                 if value_at_new_price else 0.0)
    return t, totals


def kpis(data: pd.DataFrame, sku: pd.DataFrame) -> dict:
    sales = data[~data["is_return"]]
    revenue = float(data["revenue"].sum())
    orders = sales.dropna(subset=["order_id"])
    if not orders.empty and len(orders) == len(sales):
        n_orders = len(orders[["source", "order_id"]].drop_duplicates())
        aov_label = "Avg order value"
    else:
        n_orders, aov_label = len(sales), "Avg sale value"
    categories = data.groupby("category")["revenue"].sum()
    return {"revenue": revenue, "units": float(data["quantity"].sum()),
            "aov": float(sales["revenue"].sum()) / n_orders if n_orders else 0.0, "aov_label": aov_label,
            "skus": int(len(sku)), "top_category": categories.idxmax() if len(categories) else "—",
            "tiers": {t: int((sku["tier"] == t).sum()) for t in TIERS}}


def monthly_growth(data: pd.DataFrame) -> dict | None:
    """Compare the last two complete calendar months."""
    dated = data.dropna(subset=["date"])
    if dated.empty:
        return None
    monthly = dated.groupby(dated["date"].dt.to_period("M"))["revenue"].sum().sort_index()
    end, start = dated["date"].max(), dated["date"].min()
    # Month-level data is stamped on one day, so it can't be judged partial by day.
    daily = dated["date"].dt.day.nunique() > 3
    if daily and len(monthly) and end.day < end.days_in_month - 2:
        monthly = monthly.iloc[:-1]
    if daily and len(monthly) and start.day > 3 and monthly.index[0] == start.to_period("M"):
        monthly = monthly.iloc[1:]
    if len(monthly) < 2 or (monthly.index[-1] - monthly.index[-2]).n != 1:
        return None
    previous, current = float(monthly.iloc[-2]), float(monthly.iloc[-1])
    if previous <= 0:
        return None
    return {"month": monthly.index[-1].strftime("%B %Y"), "previous": monthly.index[-2].strftime("%B %Y"),
            "change_pct": (current - previous) / previous * 100}


def executive_summary(data: pd.DataFrame, sku: pd.DataFrame, pairs: pd.DataFrame, money) -> list[tuple[str, list[str]]]:
    """Rule-based narrative as [(heading, [sentences])]. `money` formats currency."""
    k = kpis(data, sku)
    overview = [f"Net revenue is {money(k['revenue'])} from {k['units']:,.0f} units across {k['skus']} products."]
    growth = monthly_growth(data)
    if growth:
        direction = "up" if growth["change_pct"] >= 0 else "down"
        overview.append(f"{growth['month']} revenue was {direction} {abs(growth['change_pct']):.1f}% "
                        f"on {growth['previous']}.")
    overview.append(f"The leading category is {k['top_category']}.")

    drivers = []
    top = sku.sort_values("revenue", ascending=False).head(3)
    if len(top):
        names = ", ".join(f"{r.product_name} ({money(r.revenue)})" for r in top.itertuples())
        drivers.append(f"Top revenue drivers: {names}. Together they make {top['revenue_share'].sum():.0f}% of revenue.")
    high = sku[sku["tier"] == "High"]
    drivers.append(f"{len(high)} High-tier products ({len(high) / max(len(sku), 1) * 100:.0f}% of the range) "
                   f"bring in {high['revenue_share'].sum():.0f}% of revenue.")

    warnings = []
    dead = sku[(sku["tier"] == "Low") & (sku["quadrant"] == "Dead Stock Risk")].sort_values("revenue")
    if len(dead):
        warnings.append(f"{len(dead)} products are dead-stock risks, led by "
                        f"{', '.join(dead['product_name'].head(3))}.")
    stalled = sku[sku["days_since_sale"] > 45]
    if len(stalled):
        warnings.append(f"{len(stalled)} products have had no sale in over 45 days.")
    returns = returns_summary(data)
    if returns["refunded"] > 0:
        warnings.append(f"Returns cost {money(returns['refunded'])} "
                        f"({returns['return_rate']:.1f}% of units sold).")
    if not warnings:
        warnings.append("No dead-stock or stalled-product warnings.")

    actions = []
    restock = sku[sku["action"] == "Restock"].head(3)
    if len(restock):
        actions.append(f"Restock: keep {', '.join(restock['product_name'])} well supplied.")
    if len(pairs):
        p = pairs.iloc[0]
        actions.append(f"Bundle: offer {p['product_a']} with {p['product_b']} "
                       f"(bought together in {p['orders_together']} orders).")
    discount = sku[sku["action"] == "Discount"].sort_values("revenue").head(3)
    if len(discount):
        actions.append(f"Discount: run a clearance on {', '.join(discount['product_name'])}.")
    drop = sku[(sku["tier"] == "Low") & (sku["days_since_sale"] > 60)].head(3)
    if len(drop):
        actions.append(f"Discontinue: review {', '.join(drop['product_name'])}, with no sale in 60+ days.")
    if not actions:
        actions.append("Maintain current stocking and review again with more data.")
    return [("Overview", overview), ("Revenue drivers", drivers), ("Warnings", warnings),
            ("Recommendations", actions)]

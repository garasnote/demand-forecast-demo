#!/usr/bin/env python3
"""Monthly product demand forecast with classical tabular ML.

Public data: UCI Online Retail II (transactions Dec 2009 - Dec 2011).
Task: predict next-month revenue for the 100 top-selling products.
Chronological holdout: the last 6 complete months (Jun-Nov 2011).
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
XLSX = DATA_DIR / "online_retail_II.xlsx"
TOP_N = 100
TEST_MONTHS = 6
FEATURES = ["lag_1", "lag_2", "lag_3", "lag_12", "roll_mean_3", "roll_mean_6", "month_num", "t"]
FEATURE_LABELS = {
    "lag_1": "Revenue last month",
    "lag_2": "Revenue 2 months ago",
    "lag_3": "Revenue 3 months ago",
    "lag_12": "Same month last year",
    "roll_mean_3": "3-month average",
    "roll_mean_6": "6-month average",
    "month_num": "Month of year",
    "t": "Months since start",
}
BASELINE_LABELS = {
    "last": "Last month",
    "same_month_last_year": "Same month last year",
    "mean_last_3": "3-month average",
}


def load_raw() -> pd.DataFrame:
    """Download and read the two UCI worksheets."""
    if not XLSX.exists():
        DATA_DIR.mkdir(exist_ok=True)
        print("downloading", URL)
        with urllib.request.urlopen(URL, timeout=180) as response:
            zf = zipfile.ZipFile(io.BytesIO(response.read()))
            zf.extract("online_retail_II.xlsx", DATA_DIR)
    sheets = pd.read_excel(
        XLSX,
        sheet_name=None,
        engine="openpyxl",
        dtype={"Invoice": str, "StockCode": str, "Description": str},
    )
    return pd.concat(sheets.values(), ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates, credit notes, non-positive rows and non-product codes; keep 24 full months."""
    df = df.drop_duplicates()
    df = df[~df["Invoice"].str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
    df = df[df["StockCode"].str.match(r"^\d{5}[A-Za-z]{0,3}$")]
    df["month"] = df["InvoiceDate"].dt.to_period("M")
    df = df[(df["month"] >= "2009-12") & (df["month"] <= "2011-11")]
    df["revenue"] = df["Quantity"] * df["Price"]
    return df


def build_panel(df: pd.DataFrame, top_n: int = TOP_N) -> pd.DataFrame:
    """Build a balanced product-month panel with lag features computed only from the past."""
    top = df.groupby("StockCode")["revenue"].sum().nlargest(top_n)
    months = pd.period_range("2009-12", "2011-11", freq="M")
    grid = pd.MultiIndex.from_product([top.index, months], names=["sku", "month"]).to_frame(index=False)
    rev = (
        df[df["StockCode"].isin(top.index)]
        .groupby(["StockCode", "month"], as_index=False)["revenue"]
        .sum()
        .rename(columns={"StockCode": "sku"})
    )
    panel = grid.merge(rev, on=["sku", "month"], how="left")
    panel["revenue"] = panel["revenue"].fillna(0.0)
    panel = panel.sort_values(["sku", "month"]).reset_index(drop=True)

    by_sku = panel.groupby("sku")["revenue"]
    for lag in (1, 2, 3, 12):
        panel[f"lag_{lag}"] = by_sku.shift(lag)
    previous = by_sku.shift(1)
    for window in (3, 6):
        panel[f"roll_mean_{window}"] = (
            previous.groupby(panel["sku"]).rolling(window).mean().reset_index(level=0, drop=True)
        )
    panel["month_num"] = panel["month"].dt.month
    panel["t"] = panel.groupby("sku").cumcount() + 1
    panel["y"] = panel["revenue"]
    return panel.dropna(subset=["lag_3"]).copy()


def wape(y: np.ndarray, pred: np.ndarray) -> float:
    """Weighted absolute percentage error: total absolute error / total actual revenue."""
    return float(np.abs(y - pred).sum() / y.sum())


def split(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    months = sorted(panel["month"].unique())
    test_months = months[-TEST_MONTHS:]
    train = panel[~panel["month"].isin(test_months)]
    test = panel[panel["month"].isin(test_months)]
    assert train["month"].max() < test["month"].min(), "chronological split violated"
    return train, test


def fit_models(train: pd.DataFrame) -> dict[str, object]:
    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=500, min_samples_leaf=3, max_features=0.7, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=300, learning_rate=0.05,
            max_leaf_nodes=15, min_samples_leaf=10, random_state=42,
        ),
    }
    for name, model in models.items():
        if name == "Random Forest":  # lag_12 is missing for the first 12 months; impute for RF
            model.fit(train[FEATURES].fillna(-1), train["y"])
        else:
            model.fit(train[FEATURES], train["y"])
    return models


def predict(model_name: str, model: object, test: pd.DataFrame) -> np.ndarray:
    X = test[FEATURES].fillna(-1) if model_name == "Random Forest" else test[FEATURES]
    return np.clip(model.predict(X), 0, None)


def main() -> None:
    df = clean(load_raw())
    panel = build_panel(df)
    train, test = split(panel)
    baselines = {
        "last": test["lag_1"].to_numpy(),
        "same_month_last_year": test["lag_12"].to_numpy(),
        "mean_last_3": test["roll_mean_3"].to_numpy(),
    }

    rows = [
        {"model": BASELINE_LABELS[key], "WAPE": wape(test["y"], pred),
         "MAE": float(np.mean(np.abs(test["y"] - pred)))}
        for key, pred in baselines.items()
    ]

    models = fit_models(train)
    predictions: dict[str, np.ndarray] = {}
    for name, model in models.items():
        pred = predict(name, model, test)
        predictions[name] = pred
        rows.append({"model": name, "WAPE": wape(test["y"], pred),
                     "MAE": float(np.mean(np.abs(test["y"] - pred)))})

    results = pd.DataFrame(rows).sort_values("WAPE").reset_index(drop=True)
    best_name = results.loc[0, "model"]

    # Permutation importance in error units (higher = more damage when shuffled)
    importance: dict[str, pd.Series] = {}
    for name, model in models.items():
        X = test[FEATURES].fillna(-1) if name == "Random Forest" else test[FEATURES]
        result = permutation_importance(
            model, X, test["y"], scoring="neg_mean_absolute_error", n_repeats=10, random_state=42
        )
        importance[name] = pd.Series(result.importances_mean, index=FEATURES)

    # Monthly totals: actual vs best model (or baseline) vs 3-month average
    best_pred = predictions.get(best_name, baselines.get(best_name))
    monthly = pd.DataFrame({
        "Actual": test.groupby("month")["y"].sum(),
        best_name: pd.Series(best_pred, index=test.index).groupby(test["month"]).sum(),
        "3-month average": pd.Series(baselines["mean_last_3"], index=test.index)
        .groupby(test["month"]).sum(),
    })
    ax = monthly.plot(kind="bar", figsize=(9, 4.5), color=["#1f2937", "#2563eb", "#9ca3af"])
    ax.set_title(f"Monthly revenue of the top {TOP_N} products: actual vs forecast")
    ax.set_ylabel("Revenue (GBP)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(HERE / "forecast.png", dpi=140)
    plt.close()

    lines = [
        "# Results — monthly product demand forecast",
        "",
        f"Data: UCI Online Retail II, {df['month'].nunique()} complete months (2009-12 to 2011-11), "
        f"{df['StockCode'].nunique()} products. Top {TOP_N} products by revenue. "
        f"Training: {train['month'].min()} to {train['month'].max()} ({len(train)} SKU-month rows). "
        f"Test: {test['month'].min()} to {test['month'].max()} ({len(test)} SKU-month rows).",
        "",
        "| model | WAPE | MAE (GBP) |",
        "|---|---|---|",
    ]
    for _, row in results.iterrows():
        lines.append(f"| {row['model']} | {row['WAPE']:.3f} | {row['MAE']:.0f} |")
    lines += ["", "WAPE = total absolute error / total actual revenue. Lower is better.", ""]
    for name in models:
        top = importance[name].sort_values(ascending=False).head(4)
        lines.append(f"**Feature importance ({name}, permutation):** "
                     + ", ".join(f"{FEATURE_LABELS[k]} {v:.0f}" for k, v in top.items()))
        lines.append("")
    lines += ["![forecast](forecast.png)", ""]
    (HERE / "results.md").write_text("\n".join(lines), encoding="utf-8")

    out = test[["sku", "month", "y"]].copy()
    out["pred_rf"] = predictions["Random Forest"]
    out["pred_hgb"] = predictions["Gradient Boosting"]
    out["baseline_mean3"] = baselines["mean_last_3"]
    out.to_csv(HERE / "test_predictions.csv", index=False)

    print(f"train {train['month'].min()}..{train['month'].max()} ({len(train)} rows) | "
          f"test {test['month'].min()}..{test['month'].max()} ({len(test)} rows)")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()

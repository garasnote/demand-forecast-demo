#!/usr/bin/env python3
"""Zero-shot evaluation of Timestral time-series foundation models on the same task.

Same top 100 products and same 6 test months as `train.py` (Jun-Nov 2011),
rolling one-month-ahead forecasts: for each test month the context is all actual
months before it. No training is performed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from timestral import TimestralForecaster

from train import TEST_MONTHS, TOP_N, clean, load_raw

HERE = Path(__file__).resolve().parent
MODELS = [
    "mistralai/Timestral-5M",
    "mistralai/Timestral-28M",
    "mistralai/Timestral-123M",
    "mistralai/Timestral-209M",
]
COVARIATE_LABELS = {False: "none", True: "month sin/cos, December flag"}


def month_features(month_numbers: np.ndarray) -> np.ndarray:
    angle = 2 * np.pi * month_numbers / 12.0
    return np.stack([np.sin(angle), np.cos(angle), (month_numbers == 12).astype(float)], axis=0)


def panel_matrix(df: pd.DataFrame) -> np.ndarray:
    """Return a (products x 24 months) matrix of monthly revenue."""
    top = df.groupby("StockCode")["revenue"].sum().nlargest(TOP_N).index
    months = pd.period_range("2009-12", "2011-11", freq="M")
    grid = pd.MultiIndex.from_product([top, months], names=["sku", "month"]).to_frame(index=False)
    rev = (
        df[df["StockCode"].isin(top)]
        .groupby(["StockCode", "month"], as_index=False)["revenue"]
        .sum()
        .rename(columns={"StockCode": "sku"})
    )
    panel = grid.merge(rev, on=["sku", "month"], how="left")
    panel["revenue"] = panel["revenue"].fillna(0.0)
    return (
        panel.pivot(index="sku", columns="month", values="revenue")
        .loc[top, months]
        .to_numpy(dtype=np.float32)
    )


def wape(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.abs(y - pred).sum() / y.sum())


def evaluate(model_name: str, matrix: np.ndarray, covariates: bool) -> dict[str, float]:
    forecast = TimestralForecaster.from_pretrained(model_name).forecast
    n_months = matrix.shape[1]
    month_numbers = np.arange(1, n_months + 1)
    actual, median, q10, q90 = [], [], [], []

    for index in range(n_months - TEST_MONTHS, n_months):
        context = np.ascontiguousarray(matrix[:, :index])
        kwargs = {}
        if covariates:
            known = np.concatenate(
                [month_features(month_numbers[:index]), month_features(month_numbers[index:index + 1])],
                axis=1,
            )
            kwargs["known_covariates"] = np.broadcast_to(
                known, (context.shape[0],) + known.shape
            ).astype(np.float32)
        output = forecast(context, prediction_length=1, **kwargs)
        quantiles = output.quantiles[:, 0, 0, :].numpy()
        levels = np.asarray(output.quantile_levels)
        actual.append(matrix[:, index])
        median.append(output.median[:, 0, 0].numpy())
        q10.append(quantiles[:, int(np.argmin(np.abs(levels - 0.1)))])
        q90.append(quantiles[:, int(np.argmin(np.abs(levels - 0.9)))])

    y = np.concatenate(actual)
    pred = np.clip(np.concatenate(median), 0, None)
    return {
        "WAPE": wape(y, pred),
        "MAE": float(np.mean(np.abs(y - pred))),
        "coverage_80": float(np.mean((y >= np.concatenate(q10)) & (y <= np.concatenate(q90)))),
    }


def main() -> None:
    matrix = panel_matrix(clean(load_raw()))
    rows = []
    for model_name in MODELS:
        for covariates in (False, True):
            metrics = evaluate(model_name, matrix, covariates)
            row = {
                "model": model_name.split("/")[-1],
                "covariates": COVARIATE_LABELS[covariates],
                **metrics,
            }
            rows.append(row)
            print(row, flush=True)

    results = pd.DataFrame(rows)
    lines = [
        "# Timestral zero-shot — same task and test months",
        "",
        "One-month-ahead forecasts with an expanding window (context = all actual months before the "
        f"target month). Top {TOP_N} products, test Jun-Nov 2011 (600 forecasts). No training. "
        "Known covariates: sine and cosine of the month and a December flag.",
        "",
        "| model | covariates | WAPE | MAE (GBP) | coverage of 80% interval |",
        "|---|---|---|---|---|",
    ]
    for _, row in results.iterrows():
        lines.append(
            f"| {row['model']} | {row['covariates']} | {row['WAPE']:.3f} | "
            f"{row['MAE']:.0f} | {row['coverage_80']:.2f} |"
        )
    lines += [
        "",
        "Reference (same test, tabular models in `train.py`): Gradient Boosting 0.433, "
        "Random Forest 0.440, 3-month average 0.462, last month 0.487.",
        "",
        "Licences: `timestral` code is Apache-2.0; model weights on Hugging Face use a modified MIT "
        "licence (free for companies below USD 20 million in global consolidated monthly revenue).",
        "",
    ]
    (HERE / "timestral_results.md").write_text("\n".join(lines), encoding="utf-8")
    results.to_csv(HERE / "timestral_results.csv", index=False)


if __name__ == "__main__":
    main()

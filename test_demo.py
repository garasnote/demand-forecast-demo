#!/usr/bin/env python3
"""Small self-check for the demo pipeline: python test_demo.py"""
from __future__ import annotations

import numpy as np
import pandas as pd

from train import build_panel, clean, wape


def test_clean_and_features() -> None:
    months = pd.period_range("2009-12", "2011-11", freq="M")
    rows = []
    for i, month in enumerate(months, start=1):
        rows.append({
            "Invoice": f"A{i}", "StockCode": "12345", "Description": "item",
            "Quantity": 1, "InvoiceDate": month.to_timestamp(), "Price": float(i),
            "Customer ID": 1, "Country": "United Kingdom",
        })
    # rows that must be filtered out
    rows.append({**rows[0], "Invoice": "C1"})                      # credit note
    rows.append({**rows[0], "Invoice": "A0", "Quantity": -5})       # negative quantity
    rows.append({**rows[0], "Invoice": "A0", "Price": 0.0})         # zero price
    rows.append({**rows[0], "Invoice": "A0", "StockCode": "POST"})  # non-product code
    rows.append({**rows[0]})                                        # exact duplicate

    df = clean(pd.DataFrame(rows))
    assert len(df) == 24, len(df)
    panel = build_panel(df, top_n=1)
    row = panel[panel["month"] == pd.Period("2011-01", "M")].iloc[0]
    assert row["lag_1"] == 13, row["lag_1"]     # Dec 2010
    assert row["lag_12"] == 2, row["lag_12"]    # Jan 2010
    assert row["roll_mean_3"] == 12, row["roll_mean_3"]
    assert row["y"] == 14, row["y"]             # Jan 2011
    assert wape(np.array([1.0, 1.0]), np.array([1.0, 0.0])) == 0.5


if __name__ == "__main__":
    test_clean_and_features()
    print("ok")

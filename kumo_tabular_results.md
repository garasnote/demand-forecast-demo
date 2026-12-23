# Kumo-Tabular zero-shot — same task and test months

Kumo-Tabular (NVIDIA) is a tabular foundation model: no training, the labeled training rows are passed as context. Same features, same chronological split (train 1,500 rows, test 600 rows), same 100 products, test Jun-Nov 2011. `num_estimators=8`; the output has 999 quantiles per row, the median is used as the point forecast and the 10th-90th percentiles as the 80% interval.

| model | WAPE | MAE (GBP) | coverage of 80% interval |
|---|---|---|---|
| Kumo-Tabular-small | 0.411 | 1137 | 0.90 |
| Kumo-Tabular-medium | 0.409 | 1132 | 0.90 |
| Kumo-Tabular-large | 0.418 | 1156 | 0.89 |

Reference (same test, `train.py`): Gradient Boosting 0.433, Random Forest 0.440, 3-month average 0.462. The best Kumo-Tabular variant (medium) beats the trained models on this small tabular dataset; the 80% interval is conservative (covers more than 80%).

Licences: `structured-data-models` code is Apache-2.0; Kumo-Tabular weights use the OpenMDW 1.1 licence.

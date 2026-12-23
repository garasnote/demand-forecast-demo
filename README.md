# Product-level monthly demand forecast — classical ML vs time-series foundation model

Español: [README-ES.md](README-ES.md)

Reproducible demo for a tabular predictive-model pilot: forecast next month's revenue per product from sales history alone, and compare the models against the rule a business uses today.

It uses public data only — no client data — and no delivered client project: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii).

## Data

- Online Retail II: transactions from a UK-based online giftware wholesaler, December 2009 to December 2011.
- 24 complete months after cleaning (2009-12 to 2011-11); 4,876 products.
- Cleaning: drop exact duplicates (the two worksheets overlap in December 2010), credit notes, non-positive quantities or prices, non-product codes (postage, fees, adjustments), and the partial final month (December 2011).
- Target series: monthly revenue (GBP) of the top 100 products by total revenue (29% of product revenue). One row = one product-month.

## Method — tabular models

- Features, computed from past months only: lags 1, 2, 3 and 12; 3-month and 6-month rolling averages; month of year; months since start.
- Chronological split: train 2010-03 to 2011-05 (1,500 SKU-month rows); test 2011-06 to 2011-11 (600 rows). The future is never used for training.
- Models: Random Forest (500 trees, `min_samples_leaf=3`, `max_features=0.7`) and HistGradientBoosting (`loss="absolute_error"`, 300 iterations, learning rate 0.05). Hyperparameters were fixed in advance, not tuned on the test set.
- Baselines: last month, same month last year, 3-month average.
- Metric: WAPE = total absolute error / total actual revenue (lower is better).

### Results

| model | WAPE | MAE (GBP) |
|---|---|---|
| Gradient Boosting | 0.433 | 1,196 |
| Random Forest | 0.440 | 1,218 |
| 3-month average | 0.462 | 1,278 |
| Last month | 0.487 | 1,346 |
| Same month last year | 0.579 | 1,602 |

Both models beat the best baseline (43.3% vs 46.2% error), a moderate improvement. The previous month carries most of the signal; the 3-month average and the same month last year add something.

**Feature importance (Random Forest, permutation):** revenue last month 494; 3-month average 43; same month last year 42; revenue 2 months ago 27.
**Feature importance (Gradient Boosting, permutation):** revenue last month 278; same month last year 59; 3-month average 43; month of year 41.

![forecast](forecast.png)

## Contrast — Timestral (zero-shot time-series foundation model)

[Timestral](https://huggingface.co/collections/mistralai/timestral) is Mistral AI's family of time-series foundation models (5M to 209M parameters). It forecasts without training, supports covariates, and outputs 21 quantiles (probabilistic intervals).

Same task, same 600 forecasts (Jun–Nov 2011), evaluated with an expanding window: for each test month, the context is all actual months before it. No training. Known covariates: sine and cosine of the month and a December flag. See `timestral_eval.py` and `timestral_results.md`.

| model | covariates | WAPE | coverage of 80% interval |
|---|---|---|---|
| Timestral-5M | month sin/cos, December flag | 0.433 | 0.82 |
| Timestral-209M | month sin/cos, December flag | 0.441 | 0.79 |
| Timestral-209M | none | 0.452 | 0.78 |
| Timestral-123M | none | 0.452 | 0.79 |
| Timestral-5M | none | 0.458 | 0.77 |
| Timestral-28M | none | 0.469 | 0.76 |

Timestral-5M with the month covariates ties the trained Gradient Boosting model (0.433) and adds calibrated intervals (the 80% interval covers 82% of actuals), without training. Without covariates it is only as good as the 3-month average. Larger Timestral sizes do not help on 18–23 monthly context points.

**Kumo-TS (NVIDIA, Apache-2.0):** not evaluated. It is a MOMENT-based model (~340M parameters) that expects windows of 256–2048 steps and recommends 8–16 GB of RAM and 50 GB of disk; these monthly series have 18–23 points. It belongs in a pilot where the client has daily or hourly history.

## Contrast — Kumo-Tabular (zero-shot tabular foundation model)

[Kumo-Tabular](https://huggingface.co/nvidia/Kumo-Tabular) is NVIDIA's tabular foundation model (small, medium, large). It does not train on the data: the labeled training rows are passed as in-context examples at prediction time, and the output is 999 quantiles per row. Same features, same chronological split and same 600 test rows as `train.py` (unlike Timestral, which used a time-series expanding window). `num_estimators=8`; see `kumo_tabular_eval.py` and `kumo_tabular_results.md`.

| model | WAPE | MAE (GBP) | coverage of 80% interval |
|---|---|---|---|
| Kumo-Tabular-medium | 0.409 | 1,132 | 0.90 |
| Kumo-Tabular-small | 0.411 | 1,137 | 0.90 |
| Kumo-Tabular-large | 0.418 | 1,156 | 0.89 |

Kumo-Tabular beats the trained Gradient Boosting model on this small tabular dataset (0.409 vs 0.433) with no training, and the three sizes are close. Its 80% interval is conservative (covers about 90% of actuals). Inference runs on CPU and takes a few minutes for the three sizes; the model weights use the OpenMDW 1.1 licence and the `structured-data-models` code is Apache-2.0.

## Where it fails

The monthly totals show the model follows normal months (July, August, October) and underpredicts November, the Christmas peak (GBP 324,833 predicted vs 420,481 actual). There is only one year of history with a full December, so the models cannot learn that seasonal peak. A real pilot would use the client's own history (ideally 24 months or more) and say up front whether it is enough.

## Run it

```bash
pip install -r requirements.txt
python test_demo.py
python train.py
```

The first run downloads the data (45 MB) into `data/`. `train.py` takes about 90 seconds on a laptop and writes `results.md`, `forecast.png` and `test_predictions.csv`.

Optional Timestral comparison (CPU is enough; weights are downloaded from Hugging Face):

```bash
pip install -r requirements-timestral.txt
python timestral_eval.py
```

This writes `timestral_results.md` and `timestral_results.csv`.

Optional Kumo-Tabular comparison (CPU is enough; weights are downloaded from Hugging Face):

```bash
pip install -r requirements-kumo.txt
python kumo_tabular_eval.py
```

This writes `kumo_tabular_results.md` and `kumo_tabular_results.csv` and takes a few minutes.

## Repository layout

```
train.py                 clean data, build features, train and evaluate tabular models
timestral_eval.py        zero-shot evaluation of the Timestral family
kumo_tabular_eval.py     zero-shot evaluation of Kumo-Tabular (small, medium, large)
test_demo.py             small self-check for cleaning, features and metric
results.md               tabular results (generated by train.py)
timestral_results.md     foundation-model results (generated by timestral_eval.py)
kumo_tabular_results.md  tabular-foundation-model results (generated by kumo_tabular_eval.py)
forecast.png             actual vs forecast, monthly totals (generated by train.py)
test_predictions.csv     per product-month predictions (generated by train.py)
```

## Licences

- Code in this repository: MIT (see `LICENSE`).
- Data: Online Retail II by Daqing Chen (2012), UCI Machine Learning Repository, Creative Commons Attribution 4.0 International (confirmed on the UCI dataset page, 2026-12-23). The repository does not redistribute the data; `train.py` downloads it.
- `timestral` code: Apache-2.0. Model weights: modified MIT licence, free for companies below USD 20 million in global consolidated monthly revenue.
- `structured-data-models` code: Apache-2.0. Kumo-Tabular weights: OpenMDW 1.1.

## What this demo does not claim

- It does not use client data or a delivered client project.
- It does not promise a level of accuracy: every pilot is measured against the current baseline on the client's own data.
- It does not include integration, real-time inference, maintenance or language models.

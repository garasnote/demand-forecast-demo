# Timestral zero-shot — same task and test months

One-month-ahead forecasts with an expanding window (context = all actual months before the target month). Top 100 products, test Jun-Nov 2011 (600 forecasts). No training. Known covariates: sine and cosine of the month and a December flag.

| model | covariates | WAPE | MAE (GBP) | coverage of 80% interval |
|---|---|---|---|---|
| Timestral-5M | none | 0.458 | 1267 | 0.77 |
| Timestral-5M | month sin/cos, December flag | 0.433 | 1196 | 0.82 |
| Timestral-28M | none | 0.469 | 1298 | 0.76 |
| Timestral-28M | month sin/cos, December flag | 0.449 | 1242 | 0.77 |
| Timestral-123M | none | 0.452 | 1250 | 0.79 |
| Timestral-123M | month sin/cos, December flag | 0.445 | 1230 | 0.77 |
| Timestral-209M | none | 0.452 | 1248 | 0.78 |
| Timestral-209M | month sin/cos, December flag | 0.441 | 1218 | 0.79 |

Reference (same test, tabular models in `train.py`): Gradient Boosting 0.433, Random Forest 0.440, 3-month average 0.462, last month 0.487.

Licences: `timestral` code is Apache-2.0; model weights on Hugging Face use a modified MIT licence (free for companies below USD 20 million in global consolidated monthly revenue).

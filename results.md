# Results — monthly product demand forecast

Data: UCI Online Retail II, 24 complete months (2009-12 to 2011-11), 4876 products. Top 100 products by revenue. Training: 2010-03 to 2011-05 (1500 SKU-month rows). Test: 2011-06 to 2011-11 (600 SKU-month rows).

| model | WAPE | MAE (GBP) |
|---|---|---|
| Gradient Boosting | 0.433 | 1196 |
| Random Forest | 0.440 | 1218 |
| 3-month average | 0.462 | 1278 |
| Last month | 0.487 | 1346 |
| Same month last year | 0.579 | 1602 |

WAPE = total absolute error / total actual revenue. Lower is better.

**Feature importance (Random Forest, permutation):** Revenue last month 494, 3-month average 43, Same month last year 42, Revenue 2 months ago 27

**Feature importance (Gradient Boosting, permutation):** Revenue last month 278, Same month last year 59, 3-month average 43, Month of year 41

![forecast](forecast.png)

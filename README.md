# Flight Fare Predictor

[![CI](https://github.com/MightJason/flight-fare-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/MightJason/flight-fare-predictor/actions/workflows/ci.yml)

Comparing Linear Regression and XGBoost for predicting average airline fares on U.S. domestic routes, using the DOT Consumer Airfare Report.

![Predicted vs actual](reports/figures/predicted_vs_actual.png)

## Data

[DOT Consumer Airfare Report, Table 1a](https://data.transportation.gov/d/tfrh-tu9e) (public domain). Each row is one airport pair in one quarter, with the average fare, distance, passenger count, the largest carrier and its market share, and the lowest-fare carrier and its share. I used 2010 onward, which is 130,635 rows after cleaning.

The data isn't checked in. `scripts/download_data.py` pulls it from the DOT API (about 17 MB).

## Setup

I split by time instead of randomly. A random split puts different quarters of the same route in both train and test, which lets the model memorize routes and makes the scores look better than they are.

- train: 2010-2021 (97,075 rows)
- validation: 2022 (7,803 rows), only used to pick XGBoost's depth and number of trees
- test: 2023-2026 (25,757 rows)

The dataset also has `fare_lg` and `fare_low` (the average fares of the biggest and cheapest carrier on the route). Those are basically the target, so I left them out. There's a test that checks they never end up in the feature list.

Features: log distance, log passengers, both market shares, year, quarter, the two carriers, both airports, and a flag for whether a low-cost airline is on the route. Both models get the same preprocessing and both predict log(fare), since fares are skewed.

## Results

On the 2023-2026 test set:

| Model | MAE | MAPE | R^2 |
|---|---|---|---|
| Median baseline | $60.88 | 24.5% | -0.12 |
| Linear Regression (Ridge) | $45.28 | 16.4% | 0.35 |
| XGBoost | $36.39 | 13.8% | 0.54 |

XGBoost's MAE is about 20% lower than linear regression's. Full numbers are in `reports/metrics.json`.

## Observations

Distance matters by far the most. Shuffling it in the test set raises XGBoost's MAE by about $30. After that come whether a low-cost carrier competes on the route and passenger volume.

![Feature importance](reports/figures/feature_importance.png)

Both models underpredict the test years. Average fares went from $241 in 2019 to $193 in 2020, then back up to $255 for 2023 onward. Linear regression fits one trend over 2010-2022, so the COVID drop pulls it down: it's off by -$39 on average. XGBoost is off by -$11.

![Residuals](reports/figures/residuals.png)

"Year" has zero importance for XGBoost. Trees can't extrapolate, so for 2024 they just behave like it's the last year they saw. That happens to work okay here, but it means the model would need regular retraining.

Both models do worst on expensive routes ($400+), which probably depend on things this dataset doesn't have, like business travel demand.

## Things I'd try next

- add each route's fare from the previous year as a feature
- adjust fares for inflation
- quantile regression to get a range instead of a single number

## Running it

```bash
pip install -e ".[dev]"
python scripts/download_data.py
python -m fare_predictor.train     # writes reports/metrics.json and reports/figures/
pytest                             # uses synthetic data, no download needed
```

Code is in `fare_predictor/`: `data.py` (cleaning, features, split), `models.py`, `train.py`, `plots.py`.

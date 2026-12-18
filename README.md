# ✈️ Flight Fare Predictor

**Can you predict what a U.S. airline route will cost next year? A comparison of Linear Regression and XGBoost on 130,000 real route-quarters of government airfare data.**

[![CI](https://github.com/MightJason/flight-fare-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/MightJason/flight-fare-predictor/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![Predicted vs actual fares](reports/figures/predicted_vs_actual.png)

## Results

Models were trained on 2010–2022 and tested on **2023–2026: quarters they had never seen**.

| Model | MAE | MAPE | R² | Train time |
|---|---|---|---|---|
| Baseline (always predict the median fare) | $60.88 | 24.5% | −0.12 | — |
| Linear Regression (Ridge) | $45.28 | 16.4% | 0.35 | 0.5 s |
| **XGBoost** | **$36.39** | **13.8%** | **0.54** | 13 s |

XGBoost's average error is **20% lower** than Linear Regression's, and **40% lower** than the baseline's. (Numbers from [`reports/metrics.json`](reports/metrics.json).)

## The data

The [U.S. DOT Consumer Airfare Report, Table 1a](https://data.transportation.gov/d/tfrh-tu9e): public domain, updated every quarter. Each row is one airport pair in one quarter:

- the **average fare** paid on that route (the target)
- distance, passenger volume
- the biggest carrier and its market share
- the lowest-fare carrier and its market share

This project uses 2010 onward: **130,635 rows after cleaning**, 190 airports, 27 carriers.

## Approach

**1. Split by time, not at random.** A random split would put Q1 and Q3 of the same route in both training and test data, so the model could just memorize each route's price. Training on the past and testing on the future asks the real question: can it predict fares it hasn't seen yet?

| Set | Years | Rows | Used for |
|---|---|---|---|
| Train | 2010–2021 | 97,075 | fitting |
| Validation | 2022 | 7,803 | choosing XGBoost settings |
| Test | 2023–2026 | 25,757 | final numbers, used once |

**2. Avoid target leakage.** The dataset includes `fare_lg` and `fare_low`: the average fares of the biggest and the cheapest airline on the route. They're nearly the answer, so including them would give great-looking scores that mean nothing. They're excluded, and a test guards against them coming back.

**3. Engineer features.**
- `log(distance)`: fares grow with distance, but less than linearly
- `log(passengers)`: route volume is heavily skewed
- `low_cost_present`: does Southwest, JetBlue, Spirit, Frontier, etc. compete on this route?
- carriers, airports, and quarter as categories. Rare ones are grouped as "other" so the model doesn't learn from a handful of rows.

**4. Make the comparison fair.** Both models get the exact same preprocessing pipeline and both predict `log(fare)`, because fares are right-skewed. The only difference is the algorithm.

## What I found

![What drives fares](reports/figures/feature_importance.png)

**Distance dominates.** Shuffling the distance column adds about $30 to XGBoost's error, about 4× more than anything else. Next come **whether a low-cost airline competes on the route** and **passenger volume**. Competition matters more than which airport you fly from.

![Residuals](reports/figures/residuals.png)

**Both models guess too low on the test years, and that tells us something about the period.** Average fares dropped from $241 (2019) to $193 (2020) during COVID, then climbed to $255 in 2023+. Linear Regression fit one straight-line price trend across 2010–2022, so the COVID dip pulled its estimate down, and it underpredicts by **$39 on average**. XGBoost underpredicts by **$11**.

**Tree models can't extrapolate in time.** "Year" scored zero importance for XGBoost. A decision tree can only predict values it has seen, so for 2024 it reuses whatever it learned for the latest training year. On this problem that's actually an advantage, because the price level stays close to recent reality. It does mean the model needs regular retraining.

![Error by distance](reports/figures/error_by_distance.png)

**Where it struggles:** expensive, low-competition routes. In the top-right of the first chart, both models predict too low for routes that cost $400+. Those prices come from things not in this dataset, like business-travel demand and airport slot limits.

## What I'd try next

- **Use each route's own price history as a feature** (e.g., last year's fare on the same route). It's the strongest signal this data doesn't use yet, and fine to use when forecasting one quarter ahead.
- Inflation-adjust fares (CPI) so the model learns real price changes, not the dollar's value.
- Train XGBoost to predict quantiles, so it can say "between $180 and $260", not just a single number.

## Run it yourself

```bash
git clone https://github.com/MightJason/flight-fare-predictor
cd flight-fare-predictor
pip install -e ".[dev]"

python scripts/download_data.py      # ~17 MB from data.transportation.gov
python -m fare_predictor.train       # trains, evaluates, writes reports/
pytest                               # tests run on synthetic data, no download needed
```

## Project layout

```
fare_predictor/
  data.py      loading, cleaning, feature engineering, time-based split
  models.py    baseline, Linear Regression and XGBoost pipelines
  train.py     tuning, training, evaluation, permutation importance
  plots.py     the charts in this README
scripts/download_data.py
tests/test_pipeline.py
reports/       metrics.json + figures (generated)
```

## License

MIT. Data: U.S. Department of Transportation, public domain.

"""Train both models, evaluate them, and write the metrics and figures.

    python -m fare_predictor.train                # uses data/airfares.csv
    python -m fare_predictor.train --data path.csv --out reports

Protocol:
  1. Tune XGBoost on a small grid, scored on the 2022 validation year.
  2. Refit every model on 2010-2022.
  3. Report final numbers once, on 2023-2026 (never touched before this step).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score

from . import models, plots
from .data import FEATURES, TARGET, prepare

XGB_GRID = [
    {"n_estimators": 400, "max_depth": 6},
    {"n_estimators": 800, "max_depth": 8},
    {"n_estimators": 1200, "max_depth": 10},
]


def score(y_true, y_pred) -> dict:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "mape": round(float(mean_absolute_percentage_error(y_true, y_pred)) * 100, 2),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def tune_xgboost(train: pd.DataFrame, valid: pd.DataFrame) -> dict:
    best, best_mae = None, float("inf")
    for params in XGB_GRID:
        model = models.xgboost(**params).fit(train[FEATURES], train[TARGET])
        mae = mean_absolute_error(valid[TARGET], model.predict(valid[FEATURES]))
        print(f"  xgboost {params}: validation MAE ${mae:.2f}")
        if mae < best_mae:
            best, best_mae = params, mae
    return best


def run(data_path: Path, out_dir: Path) -> dict:
    train, valid, test = prepare(data_path)
    print(f"train {len(train):,} rows (2010-2021) | valid {len(valid):,} (2022) | test {len(test):,} (2023+)")

    print("Tuning XGBoost on the 2022 validation year...")
    best_params = tune_xgboost(train, valid)

    full_train = pd.concat([train, valid])
    X, y = full_train[FEATURES], full_train[TARGET]
    candidates = {
        "Baseline (median fare)": models.baseline(),
        "Linear Regression": models.linear_regression(),
        "XGBoost": models.xgboost(**best_params),
    }

    results, predictions = {}, {}
    for name, model in candidates.items():
        start = time.perf_counter()
        model.fit(X, y)
        seconds = time.perf_counter() - start
        predictions[name] = model.predict(test[FEATURES])
        results[name] = {**score(test[TARGET], predictions[name]), "train_seconds": round(seconds, 1)}
        print(f"  {name:<24} MAE ${results[name]['mae']:>6.2f}   R^2 {results[name]['r2']:.3f}")

    # Which inputs matter? Shuffle one column at a time and see how much worse XGBoost gets.
    sample = test.sample(min(len(test), 8000), random_state=0)
    importance = permutation_importance(
        candidates["XGBoost"], sample[FEATURES], sample[TARGET],
        scoring="neg_mean_absolute_error", n_repeats=3, random_state=0, n_jobs=-1,
    )
    importances = pd.Series(importance.importances_mean, index=FEATURES).sort_values(ascending=False)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    plots.predicted_vs_actual(test[TARGET], predictions, fig_dir / "predicted_vs_actual.png")
    plots.residuals(test[TARGET], predictions, fig_dir / "residuals.png")
    plots.error_by_distance(test, predictions, fig_dir / "error_by_distance.png")
    plots.feature_importance(importances, fig_dir / "feature_importance.png")

    summary = {
        "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
        "xgboost_params": best_params,
        "test_metrics": results,
        "xgboost_permutation_importance_mae": {k: round(float(v), 2) for k, v in importances.items()},
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_dir / 'metrics.json'} and figures in {fig_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare fare models.")
    parser.add_argument("--data", type=Path, default=Path("data/airfares.csv"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()
    np.random.seed(42)
    run(args.data, args.out)


if __name__ == "__main__":
    main()

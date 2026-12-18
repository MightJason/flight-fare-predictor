"""Tests run on a small synthetic dataset, so they're fast and need no download."""

import json

import numpy as np
import pandas as pd
import pytest

from fare_predictor import models, train
from fare_predictor.data import FEATURES, LEAKY_COLUMNS, add_features, clean, time_split

AIRPORTS = ["JFK", "LAX", "ORD", "ATL", "DFW", "SEA", "BOS", "MIA"]
CARRIERS = ["AA", "DL", "UA", "WN", "B6", "NK"]


@pytest.fixture
def raw() -> pd.DataFrame:
    """Fake DOT-shaped data where fare really does depend on distance and competition."""
    rng = np.random.default_rng(0)
    n = 3000
    miles = rng.uniform(150, 2700, n)
    lf_ms = rng.uniform(0.05, 1, n)
    df = pd.DataFrame({
        "year": rng.integers(2010, 2027, n),
        "quarter": rng.integers(1, 5, n),
        "city1": "A", "city2": "B",
        "airport_1": rng.choice(AIRPORTS, n),
        "airport_2": rng.choice(AIRPORTS, n),
        "nsmiles": miles,
        "passengers": rng.uniform(1, 2000, n),
        "carrier_lg": rng.choice(CARRIERS, n),
        "large_ms": rng.uniform(0.2, 1, n),
        "carrier_low": rng.choice(CARRIERS, n),
        "lf_ms": lf_ms,
    })
    df["fare"] = 60 + 8 * np.sqrt(miles) - 40 * lf_ms + rng.normal(0, 15, n)
    df["fare_lg"] = df["fare"] * 1.05
    df["fare_low"] = df["fare"] * 0.9
    return df


def test_clean_drops_bad_rows(raw):
    bad = raw.head(4).copy()
    bad.loc[bad.index[0], "fare"] = -5
    bad.loc[bad.index[1], "carrier_lg"] = None
    bad.loc[bad.index[2], "quarter"] = 7
    bad.loc[bad.index[3], "lf_ms"] = 1.5
    assert clean(bad).empty


def test_clean_removes_duplicate_route_quarters(raw):
    doubled = pd.concat([raw.head(10), raw.head(10)])
    assert len(clean(doubled)) == len(clean(raw.head(10)))


def test_features_never_include_leaky_columns():
    assert not set(LEAKY_COLUMNS) & set(FEATURES)
    assert "fare" not in FEATURES


def test_add_features(raw):
    df = add_features(clean(raw))
    assert set(FEATURES) <= set(df.columns)
    row = df.iloc[0]
    assert row["log_miles"] == pytest.approx(np.log(row["nsmiles"]))
    nk = df[df["carrier_low"] == "NK"]
    assert (nk["low_cost_present"] == "yes").all()


def test_time_split_has_no_overlap(raw):
    train_df, valid, test = time_split(add_features(clean(raw)))
    assert train_df["year"].max() < 2022
    assert set(valid["year"]) == {2022}
    assert test["year"].min() >= 2023


@pytest.mark.parametrize("factory", [models.linear_regression, lambda: models.xgboost(n_estimators=50)])
def test_models_learn_something(raw, factory):
    df = add_features(clean(raw))
    train_df, _, test = time_split(df)
    model = factory().fit(train_df[FEATURES], train_df["fare"])
    pred = model.predict(test[FEATURES])
    baseline = models.baseline().fit(train_df[FEATURES], train_df["fare"]).predict(test[FEATURES])
    assert (pred > 0).all()
    assert np.abs(pred - test["fare"]).mean() < 0.7 * np.abs(baseline - test["fare"]).mean()


def test_model_handles_unseen_airport(raw):
    df = add_features(clean(raw))
    model = models.linear_regression().fit(df[FEATURES], df["fare"])
    new = df[FEATURES].head(1).copy()
    new["airport_1"] = "XYZ"
    assert np.isfinite(model.predict(new)).all()


def test_full_training_run(raw, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "XGB_GRID", [{"n_estimators": 30, "max_depth": 4}])
    data = tmp_path / "fares.csv"
    raw.to_csv(data, index=False)
    summary = train.run(data, tmp_path / "reports")

    metrics = json.loads((tmp_path / "reports" / "metrics.json").read_text())
    assert set(metrics["test_metrics"]) == {"Baseline (median fare)", "Linear Regression", "XGBoost"}
    assert summary["test_metrics"]["XGBoost"]["mae"] < summary["test_metrics"]["Baseline (median fare)"]["mae"]
    for name in ["predicted_vs_actual", "residuals", "error_by_distance", "feature_importance"]:
        assert (tmp_path / "reports" / "figures" / f"{name}.png").exists()

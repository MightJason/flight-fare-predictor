"""Loading, cleaning, feature engineering and splitting.

Each row of the DOT data is one airport pair in one quarter: the average fare
paid on that route, how far it is, how many people flew it, and which airlines
dominate it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "fare"

# fare_lg and fare_low are the average fares of the biggest and the cheapest
# carrier on the route. They're basically the answer, so they never go into the
# model (target leakage).
LEAKY_COLUMNS = ["fare_lg", "fare_low"]

NUMERIC_FEATURES = [
    "log_miles",
    "log_passengers",
    "large_ms",
    "lf_ms",
    "years_since_2010",
]
CATEGORICAL_FEATURES = [
    "quarter",
    "carrier_lg",
    "carrier_low",
    "low_cost_present",
    "airport_1",
    "airport_2",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Carriers commonly treated as low-cost / ultra-low-cost in U.S. domestic markets
LOW_COST_CARRIERS = {"WN", "B6", "NK", "F9", "G4", "SY", "VX", "FL", "XP", "MX"}


def load_raw(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that can't be used and obvious data-entry problems."""
    df = df.dropna(subset=["fare", "nsmiles", "passengers", "carrier_lg", "carrier_low", "large_ms", "lf_ms"])
    df = df[(df["fare"] > 0) & (df["nsmiles"] > 0) & (df["passengers"] > 0)]
    df = df[df["quarter"].between(1, 4)]
    df = df[df["large_ms"].between(0, 1) & df["lf_ms"].between(0, 1)]
    df = df.drop_duplicates(subset=["year", "quarter", "airport_1", "airport_2"])
    return df.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Fares grow with distance, but less than linearly: logs make that a straight line
    df["log_miles"] = np.log(df["nsmiles"])
    df["log_passengers"] = np.log1p(df["passengers"])
    df["years_since_2010"] = df["year"] - 2010
    df["quarter"] = df["quarter"].astype(int).astype(str)
    df["low_cost_present"] = (
        df["carrier_lg"].isin(LOW_COST_CARRIERS) | df["carrier_low"].isin(LOW_COST_CARRIERS)
    ).map({True: "yes", False: "no"})
    return df


def time_split(df: pd.DataFrame, valid_year: int = 2022, test_from: int = 2023):
    """Split by time, not at random.

    A random split would put Q1 and Q3 of the same route in both train and test,
    so the model could "memorize" a route's price. Splitting by year asks the
    real question: can it predict fares for quarters it has never seen?
    """
    train = df[df["year"] < valid_year]
    valid = df[df["year"] == valid_year]
    test = df[df["year"] >= test_from]
    return train, valid, test


def prepare(path: str | Path):
    df = add_features(clean(load_raw(path)))
    return time_split(df)

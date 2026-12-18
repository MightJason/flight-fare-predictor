"""Figures for the README. One consistent style, colorblind-safe colors."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed; works on servers and in CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"Linear Regression": "#4C72B0", "XGBoost": "#DD8452", "Baseline (median fare)": "#8C8C8C"}
MODELS = ["Linear Regression", "XGBoost"]

plt.rcParams.update({
    "figure.dpi": 130,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
    "axes.titleweight": "bold",
})


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def predicted_vs_actual(y_true, predictions: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    hi = float(np.percentile(y_true, 99.5))
    for ax, name in zip(axes, MODELS):
        ax.hexbin(y_true, predictions[name], gridsize=60, extent=(0, hi, 0, hi), mincnt=1, bins="log", cmap="viridis")
        ax.plot([0, hi], [0, hi], color="crimson", lw=1, ls="--", label="perfect prediction")
        ax.set_title(name)
        ax.set_xlabel("Actual average fare ($)")
        ax.legend(loc="upper left", frameon=False)
    axes[0].set_ylabel("Predicted fare ($)")
    fig.suptitle("Predicted vs. actual fares, 2023-2026 test set", fontweight="bold")
    _save(fig, path)


def residuals(y_true, predictions: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bins = np.linspace(-200, 200, 81)
    for name in MODELS:
        err = np.asarray(predictions[name]) - np.asarray(y_true)
        ax.hist(err, bins=bins, alpha=0.55, color=COLORS[name],
                label=f"{name} (median abs. error ${np.median(np.abs(err)):.0f})")
    ax.axvline(0, color="black", lw=1)
    ax.set_xlabel("Prediction error ($): predicted minus actual")
    ax.set_ylabel("Routes")
    ax.set_title("Residual distribution on the 2023-2026 test set")
    ax.legend(frameon=False)
    _save(fig, path)


def error_by_distance(test: pd.DataFrame, predictions: dict, path: Path) -> None:
    buckets = pd.cut(test["nsmiles"], [0, 500, 1000, 1500, 2000, 3000],
                     labels=["<500", "500-1k", "1k-1.5k", "1.5k-2k", "2k+"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.38
    x = np.arange(len(buckets.cat.categories))
    for i, name in enumerate(MODELS):
        mae = (pd.Series(np.abs(predictions[name] - test["fare"].to_numpy()), index=test.index)
               .groupby(buckets, observed=False).mean())
        ax.bar(x + (i - 0.5) * width, mae.values, width, color=COLORS[name], label=name)
    ax.set_xticks(x, buckets.cat.categories)
    ax.set_xlabel("Route distance (miles)")
    ax.set_ylabel("Mean absolute error ($)")
    ax.set_title("Error by route distance")
    ax.legend(frameon=False)
    _save(fig, path)


LABELS = {
    "log_miles": "Distance",
    "log_passengers": "Passenger volume",
    "large_ms": "Top carrier's market share",
    "lf_ms": "Low-fare carrier's share",
    "years_since_2010": "Year",
    "quarter": "Quarter (season)",
    "carrier_lg": "Top carrier",
    "carrier_low": "Low-fare carrier",
    "low_cost_present": "Low-cost airline present",
    "airport_1": "Origin airport",
    "airport_2": "Destination airport",
}


def feature_importance(importances: pd.Series, path: Path) -> None:
    s = importances.sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh([LABELS.get(k, k) for k in s.index], s.values, color=COLORS["XGBoost"])
    ax.set_xlabel("Increase in MAE ($) when this feature is shuffled")
    ax.set_title("What drives the XGBoost model's fare predictions")
    _save(fig, path)

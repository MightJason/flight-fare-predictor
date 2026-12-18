"""The two models being compared, plus a baseline.

Both real models use the same preprocessing, so the comparison is fair: the
only difference is the learning algorithm. Both are trained on log(fare)
because fares are right-skewed (lots of $150 routes, a few $900 ones), and
predictions are converted back to dollars for evaluation.
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from .data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            # Rare airports/carriers get grouped together so the model doesn't
            # learn noise from a handful of rows.
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30), CATEGORICAL_FEATURES),
        ]
    )


def _log_target(model) -> TransformedTargetRegressor:
    return TransformedTargetRegressor(regressor=model, func=np.log, inverse_func=np.exp)


def baseline() -> DummyRegressor:
    """Always predicts the median training fare. Anything useful must beat this."""
    return DummyRegressor(strategy="median")


def linear_regression() -> TransformedTargetRegressor:
    # Ridge = linear regression with a small penalty, which keeps the ~400
    # one-hot columns from producing wild coefficients.
    return _log_target(Pipeline([("prep", preprocessor()), ("model", Ridge(alpha=1.0))]))


def xgboost(**overrides) -> TransformedTargetRegressor:
    params = {
        "n_estimators": 800,
        "learning_rate": 0.05,
        "max_depth": 8,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "reg_lambda": 1.0,
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": 42,
    }
    model = XGBRegressor(**{**params, **overrides})
    return _log_target(Pipeline([("prep", preprocessor()), ("model", model)]))

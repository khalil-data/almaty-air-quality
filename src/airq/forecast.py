"""Next-day mean PM2.5: two baselines, two models, rolling-origin validation."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from airq.features import FEATURES, LAG_FEATURES, TARGET

# Next-day forecasts are judged against the EPA line where air turns unhealthy for
# sensitive groups: the level at which a school or a clinic would act.
ALERT_LEVEL = 35.5

Model = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


def persistence(_train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    return test["pm_today"].to_numpy()


def seasonal_naive(_train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    return test["pm_same_weekday"].to_numpy()


def _fit_log(estimator, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    # PM2.5 is right-skewed: a log target stops a few smog days from dominating the fit.
    estimator.fit(train[FEATURES], np.log1p(train[TARGET]))
    return np.expm1(estimator.predict(test[FEATURES])).clip(min=0)


def ridge(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    # The target is in logs, so past PM2.5 goes in as logs too: a linear model then
    # reads "tomorrow is a share of today", which is how smog persists.
    logs = ColumnTransformer(
        [("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), LAG_FEATURES)],
        remainder="passthrough",
    )
    model = make_pipeline(
        logs,
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        Ridge(alpha=10.0),
    )
    return _fit_log(model, train, test)


def gradient_boosting(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    model = HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_iter=300,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=0,
    )
    return _fit_log(model, train, test)


MODELS: dict[str, Model] = {
    "persistence": persistence,
    "seasonal_naive": seasonal_naive,
    "ridge": ridge,
    "gradient_boosting": gradient_boosting,
}


def rolling_origin_splits(
    n_rows: int, n_folds: int = 6, min_train_frac: float = 0.5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding window: each fold trains on everything before it and tests on the next block.

    A random split would let the model learn from days after the ones it predicts.
    """
    first_test = int(n_rows * min_train_frac)
    edges = np.linspace(first_test, n_rows, n_folds + 1).astype(int)
    return [
        (np.arange(0, edges[i]), np.arange(edges[i], edges[i + 1]))
        for i in range(n_folds)
        if edges[i + 1] > edges[i]
    ]


def backtest(
    rows: pd.DataFrame, models: dict[str, Model] = MODELS, n_folds: int = 6
) -> pd.DataFrame:
    rows = rows.sort_index()
    out = []
    for fold, (tr, te) in enumerate(rolling_origin_splits(len(rows), n_folds)):
        train, test = rows.iloc[tr], rows.iloc[te]
        pred = pd.DataFrame({"actual": test[TARGET].to_numpy()}, index=test.index)
        pred.insert(0, "fold", fold + 1)
        for name, fn in models.items():
            pred[name] = fn(train, test)
        out.append(pred)
    result = pd.concat(out)
    # Row t forecasts day t + 1; label each forecast with the day it is about.
    result.index = result.index + pd.Timedelta(days=1)
    result.index.name = "date"
    return result


def mae(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - pred)))


def rmse(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - pred) ** 2)))


def alert_scores(
    actual: np.ndarray, pred: np.ndarray, level: float = ALERT_LEVEL
) -> tuple[float, float]:
    """Precision and recall of 'tomorrow will reach the alert level'."""
    hit, warn = actual >= level, pred >= level
    precision = float((hit & warn).sum() / warn.sum()) if warn.sum() else float("nan")
    recall = float((hit & warn).sum() / hit.sum()) if hit.sum() else float("nan")
    return precision, recall


def score(predictions: pd.DataFrame, models: list[str] | None = None) -> pd.DataFrame:
    names = models or [c for c in predictions.columns if c not in ("fold", "actual")]
    actual = predictions["actual"].to_numpy()
    base = mae(actual, predictions["persistence"].to_numpy())
    rows = []
    for name in names:
        p = predictions[name].to_numpy()
        precision, recall = alert_scores(actual, p)
        rows.append(
            {
                "model": name,
                "mae": round(mae(actual, p), 2),
                "rmse": round(rmse(actual, p), 2),
                "mae_vs_persistence_pct": round(100 * (base - mae(actual, p)) / base, 1),
                "alert_precision": round(precision, 2),
                "alert_recall": round(recall, 2),
            }
        )
    return pd.DataFrame(rows)


def score_by_fold(predictions: pd.DataFrame) -> pd.DataFrame:
    """MAE gain over persistence in each fold, to show whether the win is stable."""
    rows = []
    for fold, grp in predictions.groupby("fold"):
        actual = grp["actual"].to_numpy()
        base = mae(actual, grp["persistence"].to_numpy())
        row = {
            "fold": int(fold),
            "start": grp.index.min().date(),
            "end": grp.index.max().date(),
            "days": len(grp),
            "persistence_mae": round(base, 2),
        }
        for name in ("ridge", "gradient_boosting"):
            row[f"{name}_gain_pct"] = round(
                100 * (base - mae(actual, grp[name].to_numpy())) / base, 1
            )
        rows.append(row)
    return pd.DataFrame(rows)

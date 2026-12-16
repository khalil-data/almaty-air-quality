import numpy as np
import pandas as pd

from airq import features, forecast


def test_splits_expand_and_never_overlap():
    splits = forecast.rolling_origin_splits(100, n_folds=5)
    assert len(splits) == 5
    for train, test in splits:
        assert train.max() < test.min()
        assert train.min() == 0
    tests = np.concatenate([t for _, t in splits])
    assert len(tests) == len(set(tests)) == 50


def test_metrics():
    a = np.array([10.0, 20.0, 30.0])
    p = np.array([12.0, 18.0, 33.0])
    assert forecast.mae(a, p) == 7 / 3
    assert np.isclose(forecast.rmse(a, p), np.sqrt((4 + 4 + 9) / 3))


def test_alert_scores():
    precision, recall = forecast.alert_scores(
        np.array([10, 40, 50, 20.0]), np.array([40, 40, 10, 20.0])
    )
    assert precision == 0.5
    assert recall == 0.5


def _synthetic(n: int = 500) -> pd.DataFrame:
    """A persistent, weather-driven series that a model should predict better than persistence."""
    rng = np.random.default_rng(1)
    days = pd.date_range("2022-01-01", periods=n, freq="D")
    temp = 10 * np.sin(2 * np.pi * np.arange(n) / 365) + rng.normal(0, 2, n)
    wind = rng.uniform(0, 3, n)
    log_pm = np.zeros(n)
    for t in range(1, n):
        log_pm[t] = (
            0.6 * log_pm[t - 1]
            + 0.4 * (3 - 0.05 * temp[t - 1] - 0.3 * wind[t - 1])
            + rng.normal(0, 0.15)
        )
    return pd.DataFrame(
        {
            "pm25": np.exp(log_pm),
            "temp_c": temp,
            "temp_min_c": temp - 5,
            "rh_pct": 60.0,
            "wind_ms": wind,
            "pressure_hpa": 1015.0,
        },
        index=days,
    )


def test_backtest_scores_every_model_on_the_same_days():
    rows = features.model_rows(features.build_features(_synthetic()))
    pred = forecast.backtest(rows, n_folds=4)
    assert set(forecast.MODELS) <= set(pred.columns)
    assert pred[list(forecast.MODELS)].notna().all().all()
    # Forecasts are labelled with the day they predict.
    assert pred.index.min() > rows.index[len(rows) // 2 - 1]


def test_models_beat_persistence_on_learnable_data():
    rows = features.model_rows(features.build_features(_synthetic()))
    scores = forecast.score(forecast.backtest(rows, n_folds=4)).set_index("model")
    assert scores.loc["ridge", "mae_vs_persistence_pct"] > 0
    assert scores.loc["persistence", "mae_vs_persistence_pct"] == 0

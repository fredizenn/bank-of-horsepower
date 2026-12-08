"""Rolling one-season-ahead evaluation and the naive revenue baseline (BOH-3).

For each test season ``s``, a model is fitted on every target season before
``s`` and predicts season ``s``. No random splits: a model never sees a season
later than the one it is tested on.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from boh.features import REVENUE_TARGET

# Scored test seasons. The first test season leaves four target seasons
# (2011-2014, 36 team-seasons) to train on. 2026 is excluded from scoring:
# its finances are projections, not outcomes (NOTES.md, Q4); it is predicted
# and reported separately.
TEST_SEASONS = list(range(2015, 2026))
PROJECTION_SEASON = 2026

# fit_predict(train, test) -> predictions for test, aligned with test's index.
FitPredict = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray | pd.Series]


def naive_revenue(train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    """This season's revenue = last season's revenue."""
    return test["revenue_lag1"]


def rolling_predictions(
    features: pd.DataFrame, fit_predict: FitPredict, test_seasons: list[int] = TEST_SEASONS
) -> pd.DataFrame:
    """Predictions for every team in every test season, from expanding-window fits."""
    parts = []
    for season in test_seasons:
        train = features[features["season"] < season]
        test = features[features["season"] == season]
        if train.empty or test.empty:
            raise ValueError(f"No training or test rows for season {season}")
        predicted = np.asarray(fit_predict(train, test), dtype=float)
        parts.append(
            test[["season", "team_name", REVENUE_TARGET]].assign(predicted=predicted)
        )
    out = pd.concat(parts, ignore_index=True)
    out["error"] = out["predicted"] - out[REVENUE_TARGET]
    return out


def revenue_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """MAE and RMSE in $M for each test season, plus an overall row."""

    def summarise(errors: pd.Series) -> pd.Series:
        return pd.Series({"mae": errors.abs().mean(), "rmse": np.sqrt((errors**2).mean()), "n": len(errors)})

    per_season = predictions.groupby("season")["error"].apply(summarise).unstack()
    per_season.loc["overall"] = summarise(predictions["error"])
    per_season["n"] = per_season["n"].astype(int)
    return per_season


def compare_models(
    features: pd.DataFrame, models: dict[str, FitPredict], test_seasons: list[int] = TEST_SEASONS
) -> pd.DataFrame:
    """Rolling predictions of every model, stacked, with a ``model`` column."""
    return pd.concat(
        [rolling_predictions(features, fp, test_seasons).assign(model=name) for name, fp in models.items()],
        ignore_index=True,
    )


def summarise_models(predictions: pd.DataFrame, baseline: str) -> pd.DataFrame:
    """One row per model: overall MAE/RMSE, change in MAE against ``baseline``,
    seasons in which it beats the baseline, and a season-bootstrap 90% interval
    for the MAE difference (negative = better than the baseline)."""
    season_mae = predictions.assign(abs_error=predictions["error"].abs()).pivot_table(
        index="season", columns="model", values="abs_error", aggfunc="mean"
    )
    baseline_mae = predictions.loc[predictions["model"] == baseline, "error"].abs().mean()
    rows = {}
    for model, group in predictions.groupby("model", sort=False):
        metrics = revenue_metrics(group).loc["overall"]
        low, high = season_bootstrap(season_mae[model] - season_mae[baseline])
        rows[model] = {
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "mae_vs_baseline_pct": 100 * (metrics["mae"] / baseline_mae - 1),
            "seasons_beating_baseline": int((season_mae[model] < season_mae[baseline]).sum()),
            "mae_diff_90ci_low": low,
            "mae_diff_90ci_high": high,
        }
    return pd.DataFrame(rows).T.astype({"seasons_beating_baseline": int})


def season_bootstrap(
    season_differences: pd.Series, n_resamples: int = 10_000, level: float = 0.9, seed: int = 0
) -> tuple[float, float]:
    """Percentile interval for the mean of per-season differences, resampling
    whole seasons. Seasons, not team-seasons, are the resampling unit because
    errors within a season are correlated (one shock hits every team)."""
    values = season_differences.to_numpy()
    if np.all(values == values[0]):
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_resamples, len(values)), replace=True).mean(axis=1)
    tail = (1 - level) / 2
    return float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))

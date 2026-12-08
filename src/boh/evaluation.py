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

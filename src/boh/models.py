"""Revenue models (BOH-4).

Every model predicts **growth**, ``log(revenue_s / revenue_{s-1})``, not the
revenue level, and the forecast is ``revenue_{s-1} * exp(predicted growth)``.
Reasons:

* The naive baseline is "growth = 0", so a growth model starts from the
  baseline and has to earn every dollar it moves away from it.
* Revenue levels in the test seasons are often above anything in the training
  seasons; tree models cannot predict outside the range they were trained on.
* Growth is comparable between a $60M team and a $500M team.

Hyperparameters are tuned with time-based inner splits (``season_splits``) on
the training seasons only: the test season is never used to choose them.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from boh.evaluation import FitPredict, naive_revenue

# Revenue enters as its two parts (sponsorship + prize money), never also as
# the total: the three are exactly collinear.
REVENUE_FEATURES = [
    "sponsorship_lag1",
    "prize_money_lag1",
    "budget_lag1",
    "champion_lag1",
    "f1_revenue_lag1",
    "budget_to_revenue_lag1",
    "revenue_share_lag1",
    "in_cost_cap_era",
]
GROWTH_TARGET = "log_growth"
INNER_VALIDATION_SEASONS = 3
RIDGE_ALPHAS = np.logspace(-2, 4, 25)
LASSO_ALPHAS = np.logspace(-5, -1, 25)
RANDOM_STATE = 0


def season_splits(train: pd.DataFrame, n_seasons: int = INNER_VALIDATION_SEASONS) -> list[tuple[np.ndarray, np.ndarray]]:
    """Inner CV folds for hyperparameter tuning: validate on each of the last
    ``n_seasons`` training seasons, fitting only on the seasons before it."""
    seasons = np.asarray(train["season"])
    validation = sorted(set(seasons))[-n_seasons:]
    return [(np.flatnonzero(seasons < s), np.flatnonzero(seasons == s)) for s in validation]


def ridge(train: pd.DataFrame) -> Pipeline:
    return make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS, cv=season_splits(train)))


def lasso(train: pd.DataFrame) -> Pipeline:
    return make_pipeline(
        StandardScaler(), LassoCV(alphas=LASSO_ALPHAS, cv=season_splits(train), max_iter=50_000)
    )


def random_forest(train: pd.DataFrame) -> RandomForestRegressor:
    # Small leaves would memorise 36-144 rows; 5 per leaf keeps it smooth.
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1)


def growth_model(make_estimator: Callable[[pd.DataFrame], RegressorMixin]) -> FitPredict:
    """Wrap an estimator so it learns growth and returns revenue in $M."""

    def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
        estimator = make_estimator(train).fit(train[REVENUE_FEATURES], train[GROWTH_TARGET])
        return test["revenue_lag1"] * np.exp(estimator.predict(test[REVENUE_FEATURES]))

    fit_predict.make_estimator = make_estimator
    return fit_predict


def mean_growth(train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    """A second, stronger baseline: every team grows at the average historical rate."""
    return test["revenue_lag1"] * np.exp(train[GROWTH_TARGET].mean())


def revenue_models() -> dict[str, FitPredict]:
    """Every revenue forecaster that is compared, baselines first."""
    return {
        "Naive (same as last year)": naive_revenue,
        "Mean growth": mean_growth,
        "Ridge": growth_model(ridge),
        "Lasso": growth_model(lasso),
        "Random forest": growth_model(random_forest),
    }


def fit_final(make_estimator: Callable[[pd.DataFrame], RegressorMixin], features: pd.DataFrame) -> RegressorMixin:
    """Fit on every scored season, e.g. to inspect coefficients or forecast 2026."""
    return make_estimator(features).fit(features[REVENUE_FEATURES], features[GROWTH_TARGET])

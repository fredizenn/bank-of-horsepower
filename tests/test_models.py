import numpy as np
import pandas as pd
import pytest

from boh.data import build_team_seasons
from boh.evaluation import (
    TEST_SEASONS,
    compare_models,
    naive_revenue,
    rolling_predictions,
    season_bootstrap,
    summarise_models,
)
from boh.features import build_features
from boh.models import (
    REVENUE_FEATURES,
    growth_model,
    mean_growth,
    random_forest,
    revenue_models,
    ridge,
    season_splits,
)

features = build_features(build_team_seasons())


def test_revenue_features_avoid_exact_collinearity():
    # Total revenue = sponsorship + prize money: never all three.
    assert "revenue_lag1" not in REVENUE_FEATURES
    assert {"sponsorship_lag1", "prize_money_lag1"} <= set(REVENUE_FEATURES)


def test_inner_splits_validate_on_later_seasons_only():
    train = features[features["season"] < 2019].reset_index(drop=True)
    splits = season_splits(train)
    assert len(splits) == 3
    for fit_idx, val_idx in splits:
        val_season = train.loc[val_idx, "season"].unique()
        assert len(val_season) == 1
        assert train.loc[fit_idx, "season"].max() < val_season[0]


def test_inner_splits_follow_row_positions_not_labels():
    shuffled = features[features["season"] < 2019].sample(frac=1, random_state=1)
    for fit_idx, val_idx in season_splits(shuffled):
        seasons = shuffled["season"].to_numpy()
        assert seasons[fit_idx].max() < seasons[val_idx].min()


def test_zero_growth_model_reproduces_naive_baseline():
    class Zero:
        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.zeros(len(X))

    zero = rolling_predictions(features, growth_model(lambda train: Zero()))
    naive = rolling_predictions(features, naive_revenue)
    np.testing.assert_allclose(zero["predicted"], naive["predicted"])


def test_mean_growth_uses_training_rows_only():
    train = features[features["season"] < 2015]
    test = features[features["season"] == 2015]
    expected = test["revenue_lag1"] * np.exp(train["log_growth"].mean())
    pd.testing.assert_series_equal(mean_growth(train, test), expected)


@pytest.mark.parametrize("make", [ridge, random_forest])
def test_models_give_finite_positive_forecasts(make):
    predictions = rolling_predictions(features, growth_model(make), [2016, 2025])
    assert np.isfinite(predictions["predicted"]).all()
    assert (predictions["predicted"] > 0).all()


def test_random_forest_is_reproducible():
    first = rolling_predictions(features, growth_model(random_forest), [2020])
    second = rolling_predictions(features, growth_model(random_forest), [2020])
    pd.testing.assert_frame_equal(first, second)


def test_summary_baseline_row_is_neutral():
    predictions = compare_models(features, {"naive": naive_revenue, "mean": mean_growth})
    summary = summarise_models(predictions, baseline="naive")
    assert summary.loc["naive", "mae_vs_baseline_pct"] == pytest.approx(0)
    assert summary.loc["naive", "seasons_beating_baseline"] == 0
    assert summary.loc["mean", "seasons_beating_baseline"] <= len(TEST_SEASONS)


def test_season_bootstrap_interval_contains_mean():
    diffs = pd.Series([-3.0, -1.0, 0.5, -2.0, 1.0])
    low, high = season_bootstrap(diffs)
    assert low <= diffs.mean() <= high


def test_every_model_name_is_unique_and_baselines_first():
    names = list(revenue_models())
    assert names[0].startswith("Naive")
    assert len(names) == len(set(names))

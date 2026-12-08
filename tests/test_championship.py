import numpy as np
import pytest

from boh.championship import (
    FINANCE_FEATURES,
    PREDICTION_SEASON,
    TEST_SEASONS,
    add_champion_features,
    champion_metrics,
    champion_scorers,
    logistic,
    predict_season,
    reigning_champion,
    rolling_scores,
    season_picks,
)
from boh.data import build_team_seasons
from boh.features import build_features

features = add_champion_features(build_features(build_team_seasons()))


def test_prediction_season_never_scored():
    assert PREDICTION_SEASON not in TEST_SEASONS


def test_shares_sum_to_one_per_season():
    for column in ["budget_share_lag1", "revenue_share_of_grid_lag1", "prize_money_share_lag1"]:
        np.testing.assert_allclose(features.groupby("season")[column].sum(), 1.0)


def test_growth_lag1_is_previous_seasons_growth():
    row = features[(features["team_name"] == "McLaren") & (features["season"] == 2024)].iloc[0]
    prev = features[(features["team_name"] == "McLaren") & (features["season"] == 2023)].iloc[0]
    assert row["growth_lag1"] == pytest.approx(prev["log_growth"])


def test_champion_features_complete():
    assert features[FINANCE_FEATURES + ["champion_lag1"]].notna().all().all()


def test_finance_only_model_never_sees_champion_flag():
    assert "champion_lag1" not in FINANCE_FEATURES


def test_one_pick_per_season():
    scores = rolling_scores(features, reigning_champion)
    assert (scores[scores["rank"] == 1].groupby("season").size() == 1).all()
    assert sorted(scores["season"].unique()) == TEST_SEASONS


def test_rolling_trains_only_on_earlier_labelled_seasons():
    seen = []

    def spy(train, test):
        seen.append((train["season"].max(), test["season"].iloc[0], train["is_constructors_champion"].isna().any()))
        return np.zeros(len(test))

    rolling_scores(features, spy)
    assert all(max_train < season and not has_unlabelled for max_train, season, has_unlabelled in seen)


def test_reigning_champion_baseline_misses_title_changes():
    picks = season_picks(rolling_scores(features, reigning_champion))
    assert picks.index[~picks["correct"]].tolist() == [2014, 2022, 2024]


def test_metrics_shape():
    metrics = champion_metrics(rolling_scores(features, reigning_champion))
    assert metrics["seasons"] == len(TEST_SEASONS)
    assert 0 <= metrics["roc_auc"] <= 1


def test_prediction_never_trains_on_unlabelled_season():
    seen = {}

    def spy(train, test):
        seen["train"] = set(train["season"])
        return np.ones(len(test))

    predict_season(features, spy)
    assert PREDICTION_SEASON not in seen["train"]


def test_prediction_ranks_all_2026_teams():
    ranking = predict_season(features, logistic(FINANCE_FEATURES))
    assert len(ranking) == 10
    assert ranking["title_chance"].sum() == pytest.approx(1)


def test_scorers_listed_with_baseline_first():
    assert next(iter(champion_scorers())).startswith("Reigning champion")

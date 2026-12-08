import numpy as np
import pandas as pd
import pytest

from boh.data import build_team_seasons
from boh.evaluation import (
    PROJECTION_SEASON,
    TEST_SEASONS,
    naive_revenue,
    revenue_metrics,
    rolling_predictions,
)
from boh.features import FEATURE_TIMING, FEATURES, build_features

team_seasons = build_team_seasons()
features = build_features(team_seasons)


def test_one_row_per_team_with_history():
    # 164 team-seasons minus each team's first season (10 teams).
    assert len(features) == 164 - 10
    assert not features.duplicated(["season", "team_name"]).any()
    assert features["season"].min() == 2011
    assert features.loc[features["team_name"] == "Haas", "season"].min() == 2017


def test_lags_come_from_previous_season():
    row = features[(features["team_name"] == "Ferrari") & (features["season"] == 2015)].iloc[0]
    source = team_seasons[(team_seasons["team_name"] == "Ferrari") & (team_seasons["season"] == 2014)].iloc[0]
    assert row["revenue_lag1"] == source["total_revenue_usd_m"]
    assert row["budget_lag1"] == source["operating_budget_usd_m"]
    assert row["f1_revenue_lag1"] == source["f1_total_revenue_usd_m"]


def test_season_s_finances_do_not_leak_into_season_s_features():
    """Changing a season's finances must not change that season's features."""
    tampered = team_seasons.copy()
    in_2018 = tampered["season"] == 2018
    finance_columns = [
        "total_revenue_usd_m", "sponsorship_revenue_usd_m", "prize_money_usd_m",
        "operating_budget_usd_m", "f1_total_revenue_usd_m", "is_constructors_champion",
    ]
    tampered.loc[in_2018, finance_columns] = tampered.loc[in_2018, finance_columns] * 10 + 1

    original = features[features["season"] == 2018][FEATURES].reset_index(drop=True)
    after = build_features(tampered)
    after = after[after["season"] == 2018][FEATURES].reset_index(drop=True)
    pd.testing.assert_frame_equal(original, after)


def test_every_feature_has_a_timing_entry():
    assert FEATURE_TIMING["feature"].is_unique
    assert set(FEATURE_TIMING["source_season"]) <= {"s-1", "s"}
    # Only regulations may come from season s itself.
    assert FEATURE_TIMING.loc[FEATURE_TIMING["source_season"] == "s", "feature"].tolist() == ["in_cost_cap_era"]


def test_cost_cap_limit_is_not_a_feature():
    assert "cost_cap_limit_usd_m" not in features.columns


def test_features_have_no_missing_values():
    assert features[FEATURES].notna().all().all()


def test_revenue_target_never_a_feature():
    assert not {"total_revenue_usd_m", "sponsorship_revenue_usd_m", "prize_money_usd_m"} & set(FEATURES)


def test_log_growth_matches_levels():
    np.testing.assert_allclose(
        features["revenue_lag1"] * np.exp(features["log_growth"]), features["total_revenue_usd_m"]
    )


# --- rolling evaluation -----------------------------------------------------

def test_projection_season_not_scored():
    assert PROJECTION_SEASON not in TEST_SEASONS


def test_rolling_never_trains_on_test_or_later_seasons():
    seen = []

    def spy(train, test):
        seen.append((train["season"].max(), test["season"].unique().tolist()))
        return test["revenue_lag1"]

    rolling_predictions(features, spy)
    assert all(max_train < test[0] and len(test) == 1 for max_train, test in seen)


def test_naive_baseline_errors_equal_revenue_change():
    predictions = rolling_predictions(features, naive_revenue)
    scored = features[features["season"].isin(TEST_SEASONS)]
    expected = (scored["revenue_lag1"] - scored["total_revenue_usd_m"]).abs().mean()
    assert revenue_metrics(predictions).loc["overall", "mae"] == pytest.approx(expected)


def test_metrics_have_a_row_per_test_season():
    metrics = revenue_metrics(rolling_predictions(features, naive_revenue))
    assert list(metrics.index) == TEST_SEASONS + ["overall"]
    assert (metrics["rmse"] >= metrics["mae"]).all()

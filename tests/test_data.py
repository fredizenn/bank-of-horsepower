import pandas as pd
import pytest

from boh.data import CHAMPIONS, apply_champion_labels, load_raw


constructor_df = load_raw()["constructor_finances"]
labelled = apply_champion_labels(constructor_df)


def test_one_champion_per_known_season():
    known = labelled[labelled["season"] <= 2025]
    assert (known.groupby("season")["is_constructors_champion"].sum() == 1).all()


def test_wrong_seasons_are_fixed():
    champion_2012 = labelled.loc[(labelled["season"] == 2012) & (labelled["is_constructors_champion"] == 1), "team_name"]
    assert champion_2012.tolist() == ["Red Bull Racing"]


def test_unfinished_season_is_unknown():
    assert labelled.loc[labelled["season"] == 2026, "is_constructors_champion"].isna().all()


def test_input_is_not_changed():
    before = constructor_df.copy()
    apply_champion_labels(constructor_df)
    pd.testing.assert_frame_equal(constructor_df, before)
    
def test_unknown_team_in_champions_raises():
    cf = load_raw()["constructor_finances"]
    broken = {**CHAMPIONS, 2010: "Red Bull"}
    
    with pytest.raises(ValueError, match="Red Bull"):
        apply_champion_labels(cf, broken)
 
def test_cost_cap_present_from_2021():
    cf = load_raw()["constructor_finances"]
    cap_era = cf[cf["season"] >= 2021]
    assert cap_era["cost_cap_limit_usd_m"].notna().all()  
    
def test_cost_cap_missing_before_2021():
    cf = load_raw()["constructor_finances"]
    pre_cap = cf[cf["season"] < 2021]
    assert pre_cap["cost_cap_limit_usd_m"].isna().all()
    


# --- f1_business cleaning -------------------------------------------------

from boh.data import (  # noqa: E402
    EXPECTED_ROWS,
    build_team_seasons,
    clean_f1_business,
    load_team_seasons,
    save_team_seasons,
)

business_df = load_raw()["f1_business"]
clean_business = clean_f1_business(business_df)


def test_business_trimmed_to_two_columns():
    assert list(clean_business.columns) == ["season", "f1_total_revenue_usd_m"]


def test_2020_revenue_uses_component_sum():
    value = clean_business.loc[clean_business["season"] == 2020, "f1_total_revenue_usd_m"].item()
    assert value == pytest.approx(1179.0)


def test_other_seasons_revenue_unchanged():
    merged = clean_business.merge(business_df, on="season")
    others = merged[merged["season"] != 2020]
    assert (others["f1_total_revenue_usd_m"] == others["total_revenue_usd_m"]).all()


def test_business_input_is_not_changed():
    before = business_df.copy()
    clean_f1_business(business_df)
    pd.testing.assert_frame_equal(business_df, before)


# --- merged team-season table ---------------------------------------------

team_seasons = build_team_seasons()


def test_team_seasons_row_count():
    assert len(team_seasons) == EXPECTED_ROWS == 164


def test_team_seasons_unique():
    assert not team_seasons.duplicated(["team_name", "season"]).any()


def test_every_row_has_f1_revenue():
    assert team_seasons["f1_total_revenue_usd_m"].notna().all()


def test_merged_table_keeps_corrected_labels():
    assert team_seasons.loc[team_seasons["season"] == 2026, "is_constructors_champion"].isna().all()
    decided = team_seasons[team_seasons["season"] <= 2025]
    assert (decided.groupby("season")["is_constructors_champion"].sum() == 1).all()


def test_duplicate_business_season_is_rejected():
    raw = load_raw()
    raw["f1_business"] = pd.concat([raw["f1_business"], raw["f1_business"].head(1)])
    with pytest.raises(pd.errors.MergeError):
        build_team_seasons(raw)


def test_save_and_reload_round_trip(tmp_path):
    path = save_team_seasons(team_seasons, tmp_path / "team_seasons.csv")
    reloaded = load_team_seasons(path)
    pd.testing.assert_frame_equal(reloaded, team_seasons, check_dtype=False)

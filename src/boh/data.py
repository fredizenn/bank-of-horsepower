"""Loading, label fixes, cleaning and merging: everything that produces the
clean team-season table (BOH-2).

Every function returns a new frame and leaves its input untouched.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
TEAM_SEASONS_PATH = PROCESSED_DIR / "team_seasons.csv"

EXPECTED_ROWS = 164  # 9 teams x 6 seasons (2010-2015) + 10 teams x 11 seasons (2016-2026)

# Constructors' champions by season, from the historical record.
# Source: https://en.wikipedia.org/wiki/List_of_Formula_One_World_Constructors%27_Champions
# The Kaggle source never flags Red Bull Racing (champions 2010-2013, 2022-2023).
# 2026 is deliberately absent: the season is not decided yet.
CHAMPIONS: dict[int, str] = {
    **{season: "Red Bull Racing" for season in range(2010, 2014)},
    **{season: "Mercedes" for season in range(2014, 2022)},
    2022: "Red Bull Racing",
    2023: "Red Bull Racing",
    2024: "McLaren",
    2025: "McLaren",
}

# Components of F1's total revenue in `f1_business`. They are a fixed split of
# the total (see NOTES.md, Q4), so they are only used to repair 2020.
F1_REVENUE_COMPONENTS = [
    "race_promotion_fees_usd_m",
    "broadcast_media_usd_m",
    "sponsorship_usd_m",
    "other_revenue_usd_m",
]
COVID_SEASON = 2020


def load_raw() -> dict[str, pd.DataFrame]:
    """The two source tables this project uses, exactly as downloaded."""
    return {
        "constructor_finances": pd.read_csv(RAW_DIR / "constructor_finances.csv"),
        "f1_business": pd.read_csv(RAW_DIR / "f1_business.csv"),
    }


def apply_champion_labels(df: pd.DataFrame, champions: dict[int, str] = CHAMPIONS) -> pd.DataFrame:
    """Replace the source labels with the historical record.

    Seasons missing from ``champions`` get NaN, meaning "not known yet", so they
    can never be used as training examples by mistake.
    """
    unknown_teams = set(champions.values()) - set(df["team_name"])
    if unknown_teams:
        raise ValueError(f"Unknown team(s) in champions: {sorted(unknown_teams)}")
    out = df.copy()
    known = out["season"].isin(champions)
    out["is_constructors_champion"] = np.where(
        known, (out["team_name"] == out["season"].map(champions)).astype(float), np.nan
    )
    return out


def clean_f1_business(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce `f1_business` to ``season`` + ``f1_total_revenue_usd_m``.

    The 2020 reported total (766) disagrees with its own components (1,179),
    while every other season matches within rounding, so 2020 uses the
    component sum. The components and viewer columns are then dropped: the
    components are a fixed split of the total and the viewer figures are
    placeholders or interpolations.
    """
    out = df.copy()
    is_2020 = out["season"] == COVID_SEASON
    out.loc[is_2020, "total_revenue_usd_m"] = out.loc[is_2020, F1_REVENUE_COMPONENTS].sum(axis=1)
    out = out.rename(columns={"total_revenue_usd_m": "f1_total_revenue_usd_m"})
    return out[["season", "f1_total_revenue_usd_m"]]


def build_team_seasons(raw: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """The validated team-season table every model starts from."""
    raw = load_raw() if raw is None else raw
    teams = apply_champion_labels(raw["constructor_finances"])
    business = clean_f1_business(raw["f1_business"])

    table = teams.merge(business, on="season", how="left", validate="many_to_one")
    validate_team_seasons(table)
    return table.sort_values(["season", "team_name"]).reset_index(drop=True)


def validate_team_seasons(table: pd.DataFrame) -> None:
    """Fail loudly if the table breaks any data decision."""
    if len(table) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} team-seasons, got {len(table)}")
    if table.duplicated(["team_name", "season"]).any():
        raise ValueError("Duplicate (team_name, season) rows")
    if table["f1_total_revenue_usd_m"].isna().any():
        raise ValueError("Seasons without F1 revenue after the merge")


def save_team_seasons(table: pd.DataFrame, path: Path = TEAM_SEASONS_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return path


def load_team_seasons(path: Path = TEAM_SEASONS_PATH) -> pd.DataFrame:
    """The processed table; built and saved first if it does not exist yet."""
    if not path.exists():
        save_team_seasons(build_team_seasons(), path)
    return pd.read_csv(path)

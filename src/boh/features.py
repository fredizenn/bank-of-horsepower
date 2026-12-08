"""Lagged features per team-season (BOH-3).

Each row of the feature table is a *target season* ``s`` for one team. Every
feature comes from season ``s - 1`` (or is a regulation known before ``s``
starts), so it is available at the prediction moment: March of season ``s``,
after F1's full-year revenue for ``s - 1`` is published and before racing starts.

The same table serves both questions:

* Revenue (A): target ``total_revenue_usd_m`` of season ``s``.
* Champion (B): target ``is_constructors_champion`` of season ``s``. Season
  ``s - 1`` finances are lagged relative to ``s``, which is what the leakage
  rules require.
"""

import numpy as np
import pandas as pd

KEYS = ["season", "team_name"]
REVENUE_TARGET = "total_revenue_usd_m"
CHAMPION_TARGET = "is_constructors_champion"

# Season s-1 columns copied forward to season s, with their new names.
LAGGED = {
    "total_revenue_usd_m": "revenue_lag1",
    "sponsorship_revenue_usd_m": "sponsorship_lag1",
    "prize_money_usd_m": "prize_money_lag1",
    "operating_budget_usd_m": "budget_lag1",
    "is_constructors_champion": "champion_lag1",
    "f1_total_revenue_usd_m": "f1_revenue_lag1",
}

# Every feature with the season it comes from and why it is known in time.
# `test_features.py` checks this table against the code, so it cannot drift.
FEATURE_TIMING = pd.DataFrame(
    [
        ("revenue_lag1", "s-1", "Team accounts for s-1, assumed known by March of s (stated simplification)."),
        ("sponsorship_lag1", "s-1", "Same as revenue_lag1."),
        ("prize_money_lag1", "s-1", "Same as revenue_lag1."),
        ("budget_lag1", "s-1", "Same as revenue_lag1."),
        ("champion_lag1", "s-1", "Decided at the end of s-1."),
        ("f1_revenue_lag1", "s-1", "F1's full-year total is reported in February of s."),
        ("budget_to_revenue_lag1", "s-1", "Ratio of two s-1 values."),
        ("revenue_share_lag1", "s-1", "Team s-1 revenue / F1 s-1 revenue."),
        ("in_cost_cap_era", "s", "Regulation, fixed years in advance (the cap was agreed in 2019 for 2021)."),
    ],
    columns=["feature", "source_season", "known_before_season_s_because"],
)
FEATURES = FEATURE_TIMING["feature"].tolist()

# Dropped on purpose (see NOTES.md, BOH-3):
# - cost_cap_limit_usd_m: identical for every team in a season, so it cannot explain
#   differences between teams; NaN before 2021; the 2026 value looks wrong.
# - season-s finances: parts of the revenue target, or reported after season s.


def build_features(team_seasons: pd.DataFrame) -> pd.DataFrame:
    """One row per team per target season that has a previous season.

    Lags join on ``season - 1`` explicitly rather than shifting rows, so a gap
    in a team's history yields no row instead of a silently wrong lag. A team's
    first season (all of 2010, Haas 2016) has no history and is left out.
    """
    previous = team_seasons[KEYS + list(LAGGED)].rename(columns=LAGGED)
    previous = previous.assign(season=previous["season"] + 1)

    current = team_seasons[KEYS + ["in_cost_cap_era", REVENUE_TARGET, CHAMPION_TARGET]]
    out = current.merge(previous, on=KEYS, how="inner", validate="one_to_one")

    out["budget_to_revenue_lag1"] = out["budget_lag1"] / out["revenue_lag1"]
    out["revenue_share_lag1"] = out["revenue_lag1"] / out["f1_revenue_lag1"]
    out["log_growth"] = np.log(out[REVENUE_TARGET] / out["revenue_lag1"])

    columns = KEYS + FEATURES + [REVENUE_TARGET, "log_growth", CHAMPION_TARGET]
    return out[columns].sort_values(KEYS).reset_index(drop=True)

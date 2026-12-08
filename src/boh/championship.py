"""Constructors' championship prediction as a ranking problem (BOH-5).

Before season ``s`` starts, every team gets a score from season ``s - 1``
information; the top-scored team is the pick. Exactly one pick per season.

Scored on labelled seasons 2014-2025 with rolling one-season-ahead fits. The
first fit has 2011-2013 (3 champions). 2026 is undecided (label NaN): it is
ranked as a prediction, never trained or scored on.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from boh.features import CHAMPION_TARGET, KEYS

TEST_SEASONS = list(range(2014, 2026))
PREDICTION_SEASON = 2026

# Within-season shares: what matters for a title is a team's money relative to
# its rivals that year, not the absolute amount (which drifts upwards).
SHARED = ["budget_lag1", "revenue_lag1", "prize_money_lag1", "sponsorship_lag1"]
FINANCE_FEATURES = [
    "budget_share_lag1",
    "revenue_share_of_grid_lag1",
    "prize_money_share_lag1",
    "sponsorship_share_lag1",
    "growth_lag1",
]
FINANCE_PLUS_CHAMPION = ["champion_lag1"] + FINANCE_FEATURES

# Fixed, not tuned: the first training window has three positive examples,
# too few for inner cross-validation. C=1 is sklearn's default.
LOGISTIC_C = 1.0

# score(train, test) -> one score per test row; higher = more likely champion.
Scorer = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


def add_champion_features(features: pd.DataFrame) -> pd.DataFrame:
    """Add within-season shares and last season's revenue growth.

    ``growth_lag1`` is log(revenue_{s-1} / revenue_{s-2}), the momentum a team
    carried into season s. A team with no s-2 season (all of 2011, Haas 2017)
    gets 0: no evidence of momentum either way.
    """
    out = features.copy()
    for column in SHARED:
        share = column.replace("_lag1", "_share_lag1")
        if column == "revenue_lag1":
            share = "revenue_share_of_grid_lag1"  # revenue_share_lag1 is already share of F1 revenue
        out[share] = out[column] / out.groupby("season")[column].transform("sum")

    momentum = features[KEYS + ["log_growth"]].assign(season=features["season"] + 1)
    out = out.merge(momentum.rename(columns={"log_growth": "growth_lag1"}), on=KEYS, how="left", validate="one_to_one")
    out["growth_lag1"] = out["growth_lag1"].fillna(0.0)
    return out


def labelled(features: pd.DataFrame) -> pd.DataFrame:
    return features[features[CHAMPION_TARGET].notna()]


# --- scorers ------------------------------------------------------------------

def reigning_champion(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Baseline: last season's champion wins again. Other teams are ordered by
    their share of grid revenue, so the champion's rank is always defined."""
    return test["champion_lag1"].to_numpy() + test["revenue_share_of_grid_lag1"].to_numpy()


def biggest_budget(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """A finance-only rule of thumb: the biggest spender last season wins."""
    return test["budget_lag1"].to_numpy()


def logistic(columns: list[str], C: float = LOGISTIC_C) -> Scorer:
    def score(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
        model.fit(train[columns], train[CHAMPION_TARGET].astype(int))
        return model.predict_proba(test[columns])[:, 1]

    score.columns = columns
    return score


def champion_scorers() -> dict[str, Scorer]:
    return {
        "Reigning champion (baseline)": reigning_champion,
        "Biggest budget": biggest_budget,
        "Logistic: finances only": logistic(FINANCE_FEATURES),
        "Logistic: finances + reigning champion": logistic(FINANCE_PLUS_CHAMPION),
    }


# --- rolling evaluation -------------------------------------------------------

def rolling_scores(features: pd.DataFrame, scorer: Scorer, test_seasons: list[int] = TEST_SEASONS) -> pd.DataFrame:
    """Score every team in each test season, training on labelled seasons before it."""
    known = labelled(features)
    parts = []
    for season in test_seasons:
        train = known[known["season"] < season]
        test = features[features["season"] == season]
        if train[CHAMPION_TARGET].sum() == 0 or test.empty:
            raise ValueError(f"Season {season}: no champions to train on or no teams to rank")
        parts.append(test[KEYS + [CHAMPION_TARGET]].assign(score=np.asarray(scorer(train, test), dtype=float)))
    out = pd.concat(parts, ignore_index=True)
    out["rank"] = out.groupby("season")["score"].rank(ascending=False, method="first").astype(int)
    return out


def season_picks(scores: pd.DataFrame) -> pd.DataFrame:
    """One row per season: the pick, the actual champion, and where the champion was ranked."""
    pick = scores[scores["rank"] == 1].set_index("season")["team_name"].rename("pick")
    champion_rows = scores[scores[CHAMPION_TARGET] == 1].set_index("season")
    out = pd.concat(
        [pick, champion_rows["team_name"].rename("champion"), champion_rows["rank"].rename("champion_rank")], axis=1
    )
    out["correct"] = out["pick"] == out["champion"]
    return out


def champion_metrics(scores: pd.DataFrame) -> pd.Series:
    picks = season_picks(scores)
    y, s = scores[CHAMPION_TARGET].astype(int), scores["score"]
    return pd.Series(
        {
            "seasons_correct": int(picks["correct"].sum()),
            "seasons": len(picks),
            "champion_in_top_3": int((picks["champion_rank"] <= 3).sum()),
            "mean_champion_rank": picks["champion_rank"].mean(),
            "roc_auc": roc_auc_score(y, s),
            "pr_auc": average_precision_score(y, s),
        }
    )


def predict_season(features: pd.DataFrame, scorer: Scorer, season: int = PREDICTION_SEASON) -> pd.DataFrame:
    """Rank one (unscored) season using every labelled season before it.

    ``title_chance`` rescales the scores to sum to 1 within the season; it is a
    relative ranking aid, not a calibrated probability.
    """
    train = labelled(features)
    train = train[train["season"] < season]
    test = features[features["season"] == season]
    scores = np.asarray(scorer(train, test), dtype=float)
    out = test[["team_name"]].assign(score=scores, title_chance=scores / scores.sum())
    return out.sort_values("score", ascending=False).reset_index(drop=True)

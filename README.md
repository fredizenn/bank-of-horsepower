# The Bank of Horsepower

**Forecasting Formula One team revenue and championships from team finances.**

Can a Formula One team's finances tell us what it will earn next season, or whether it will win the Constructors' Championship? This project answers both questions with time-aware machine learning, honest baselines, and a dataset that has been checked against the real world before it was trusted.

It started as a five-person MSc group project at SRH University Heidelberg. I'm rebuilding it on my own from the raw data, so that every decision in it is mine and can be defended.

> **Status:** in progress. BOH-1 to BOH-5 complete: data audit, clean pipeline, features and baseline, revenue models, championship prediction. Final write-up (BOH-6) next. See [Project plan](#project-plan).

---

## Contents

- [The questions](#the-questions)
- [Data](#data)
- [What the audit found](#what-the-audit-found)
- [Approach](#approach)
- [Project plan](#project-plan)
- [Repository layout](#repository-layout)
- [Getting started](#getting-started)
- [Decisions log](#decisions-log)
- [Limitations](#limitations)

---

## The questions

**A. Revenue forecasting (regression).** Before season *t+1* starts, how well can we predict each team's revenue for that season (sponsorship + prize money)?

**B. Championship prediction (classification / ranking).** Before season *t* starts, can financial data pick the Constructors' Champion better than the simplest possible rule: *the reigning champion wins again*?

Both questions are judged against a naive baseline. A model that cannot beat "same as last year" has not learned anything useful, however good its metrics look on their own.

---

## Data

**Source:** [Formula 1 Racing Industry Dataset 2010–2026](https://www.kaggle.com/datasets/sergionefedov/formula-1-racing-industry-2010-2026) (Kaggle). The raw CSVs are committed under `data/raw/`, so every result can be reproduced offline from the exact same files.

**Unit of analysis:** one row per **team per season** (team-season). 164 rows: 9 teams per season in 2010–2015, 10 in 2016–2026 (Haas joins in 2016).

### Tables used

| Table | Grain | Used for |
| --- | --- | --- |
| `constructor_finances` | one row per team per season | budgets, sponsorship, prize money, revenue, cost cap, champion label |
| `f1_business` | one row per season | F1-wide revenue, as season-level context |

### Tables excluded, and why

| Table | Grain | Why excluded |
| --- | --- | --- |
| `race_results` | one row per race | Names drivers only; nothing maps drivers to teams, so there is no join path to team-seasons. Also contains impossible entries (see audit). |
| `driver_standings` | one row per driver per season (top 6–8 only) | Same problem: no team column. |
| `circuit_economics` | one row per Grand Prix per season | Describes circuits, not teams. Joins only to `race_results`. |

`f1_business` joins to `constructor_finances` on `season` as a validated **many-to-one** merge (`season` is unique in `f1_business`).

---

## What the audit found

The full audit is in [`NOTES.md`](notebooks/NOTES.md) and `notebooks/01_data_audit.ipynb`. In short:

### 1. The champion labels are wrong

The source flags no champion in 7 of 17 seasons. In six of them the real champion, **Red Bull Racing** (2010–2013, 2022–2023), is in the dataset but labelled **0, "did not win"**. These aren't missing values; they're false labels that would teach a model that the champion lost. The seventh, **2026**, is simply undecided.

**Fix:** labels are rebuilt from the historical record ([source](https://en.wikipedia.org/wiki/List_of_Formula_One_World_Constructors%27_Champions)). 2026 is stored as **NaN (unknown)**, not 0, so it can never be used as a training example.

### 2. Survivorship bias

The real grid had 10–12 teams per season; the dataset has 9–10. The teams that are missing (HRT, Virgin/Marussia/Manor, Lotus Racing/Caterham) are the low-budget teams that went out of business. Any money-versus-success relationship in this project is therefore measured **among survivors only**.

### 3. Team names are backdated

Every season uses today's team names: "Aston Martin" in 2010 was Force India. The names are consistent within each team's lineage, so this does not affect modelling, but they are not the names those teams raced under.

### 4. Much of the data is estimated or generated

- `f1_business` splits revenue into four components at a fixed 36 / 34 / 16 / 14 % in every season. Real shares vary.
- Average global viewership rises by exactly 1.5 million every year; US viewership is a constant 0.55 placeholder for most seasons.
- `race_results` lists Oscar Piastri on a 2010 podium; he debuted in 2023.
- The 2020 F1 revenue total (766) disagrees with its own components (1,179), while every other season matches within rounding.
- Full 2026 financials exist although the season had not finished when the data was built.

**Conclusion:** the dataset is at least partly generated. Results from this project demonstrate a **method**; they are not findings about real F1 finances.

---

## Approach

### Prediction moment

Every feature must be known **before season *t+1* starts**. Season-*t* finances are assumed to be available by then. (In reality, team accounts are published later; this is a stated simplification.) Regulations for season *t+1*, such as the cost cap, are known in advance and may be used.

### Leakage rules

- **Revenue target:** nothing from season *t+1* may be a feature. Sponsorship and prize money for *t+1* are parts of the target itself.
- **Champion target:** season-*t* finances are reported after season *t* and partly reflect its results, so the model uses **lagged** (season *t−1*) values and last season's champion.
- `total_revenue_usd_m` = sponsorship + prize money (verified to within rounding on every row). Use the total or its parts, never all three.

### Evaluation

- **Time-based splits only.** Models train on earlier seasons and are tested on later ones. Random splits would let a model see the future.
- **Rolling one-season-ahead evaluation:** for each test season, train on everything before it.
- **Naive baselines first:**
  - Revenue: *this season's revenue = last season's revenue.*
  - Champion: *the reigning champion wins again.*
- **Metrics:**
  - Revenue: MAE and RMSE in $M, compared directly with the baseline.
  - Champion: seasons where the top-ranked team was the actual champion; ROC-AUC and PR-AUC as supporting measures.
- **Error analysis:** every miss gets examined. A model is only as interesting as the cases it gets wrong.

### Engineering rules

- Logic lives in `src/boh/`; notebooks only call it and show results.
- Every data decision has a test in `tests/` that fails loudly if the decision is undone.
- Notebooks must run top to bottom on a fresh kernel.
- Decisions and their reasons are written down in `NOTES.md`.

---

## Project plan

Each ticket ends with a concrete, reviewable result. When behind schedule, scope is cut; the plan is not stretched.

### ✅ BOH-1 — Data audit

Profile every table, establish the grain and join keys, check the data against the real world, classify columns as measured, estimated or derived, and identify leakage risks.

**Result:** `notebooks/01_data_audit.ipynb` and `NOTES.md`.

### ✅ BOH-2 — Clean team-season table

Build one validated table that every model starts from.

| Task | Status |
| --- | --- |
| Rebuild champion labels from a cited source; 2026 as NaN; guard against team-name typos | ✅ done, tested |
| Cost cap: NaN before 2021 (no cap existed; 0 would claim a value) | ✅ done, tested |
| Trim `f1_business` to `season` + `f1_total_revenue_usd_m`; fix 2020 with the component sum | ✅ done, tested |
| Merge with `validate="many_to_one"`; assert 164 rows and unique team-seasons | ✅ done, tested |
| Save to `data/processed/team_seasons.csv` | ✅ done |

**Done when:** `pytest` passes, `notebooks/02_build_table.ipynb` runs cleanly, and decisions are recorded in `NOTES.md`.

### ✅ BOH-3 — Features and revenue baselines

- Build lagged features per team: last season's revenue, budget, sponsorship and champion flag; last season's F1 revenue.
- Decide whether 2020 (COVID season) stays in training, and how the pre-2021 cost cap NaN is handled per model type.
- Decide whether to keep the cost cap at all: it is identical for every team in a season, so it cannot explain differences between teams.
- Implement the naive revenue baseline and evaluate it on the rolling scheme.

**Done when:** the baseline's MAE/RMSE per test season is recorded, and every feature has a documented "known before the season?" check.

**Result:** `notebooks/03_features_baseline.ipynb`. 154 feature rows (each team's first season has no history). 2020 stays in (team revenue grew a normal +4.6% that year). The cost cap is dropped as a feature (identical for every team in a season). **Naive baseline: MAE $21.2M, RMSE $28.8M** over 2015–2025; 2026 is predicted but not scored, because its actuals are projections.

### ✅ BOH-4 — Revenue models

- Compare scaled linear models (Ridge, Lasso) and a tree model against the baseline.
- Standardise features inside a pipeline so regularisation treats every feature equally.
- Error analysis: which teams and seasons are forecast worst, and why.

**Done when:** a results table compares each model with the baseline, and the README states whether any model beats it.

**Result:** `notebooks/04_revenue_models.ipynb`. Models predict revenue *growth*, so zero growth is the naive baseline.

| Model | MAE ($M) | vs naive | Seasons won (of 11) |
| --- | --- | --- | --- |
| Naive (same as last year) | 21.2 | — | — |
| Mean growth | 21.3 | +0.3% | 4 |
| **Ridge** | **18.8** | **−11.5%** | **8** |
| Lasso | 19.7 | −7.0% | 7 |
| Random forest | 19.5 | −8.3% | 7 |

**Does any model beat the baseline? Yes, modestly.** Ridge cuts MAE by about 11% and wins 8 of 11 seasons. A season-bootstrap 90% interval for the gain ([−5.1, +0.5] $M) just crosses zero, so the improvement is likely but not proven. Its largest misses are turning points (McLaren's and Aston Martin's rises, Red Bull's 2015 drop) that no lagged feature can anticipate.

### ✅ BOH-5 — Championship prediction

- Frame it as ranking: one pick per season.
- Train only on labelled seasons; rank teams for 2026 as a prediction, not a test.
- Compare against the reigning-champion baseline; examine every season the model gets wrong.

**Done when:** seasons correct are reported for the model and the baseline, alongside an analysis of the misses.

**Result:** `notebooks/05_championship.ipynb`. Test seasons 2014–2025 (12 titles).

| Model | Seasons correct | Champion in top 3 |
| --- | --- | --- |
| **Reigning champion (baseline)** | **9 / 12** | 11 |
| Biggest budget | 6 / 12 | 11 |
| Logistic: finances only | 6 / 12 | **12** |
| Logistic: finances + reigning champion | 9 / 12 (same picks as baseline) | 11 |

**Does financial data beat the baseline? No.** Every model misses the three title changes (2014, 2022, 2024), two of which came with major regulation changes that the data doesn't describe. Money still carries a signal: the finance-only model ranks the eventual champion in its top three every season. It identifies contenders, not winners.

### BOH-6 — Write-up

- Final README with results, figures and limitations.
- A one-page summary of what worked, what didn't, and what I'd do with better data.

---

## Repository layout

```
bank-of-horsepower/
├── data/
│   ├── raw/                  # Kaggle source tables, unchanged
│   └── processed/            # team_seasons.csv, built by the pipeline
├── notebooks/
│   ├── 01_data_audit.ipynb   # BOH-1
│   ├── 02_build_table.ipynb  # BOH-2
│   ├── 03_features_baseline.ipynb  # BOH-3
│   ├── 04_revenue_models.ipynb     # BOH-4
│   ├── 05_championship.ipynb       # BOH-5
│   └── NOTES.md              # audit findings and decision log
├── src/boh/
│   ├── __init__.py
│   ├── data.py               # loading, label fixes, cleaning, merging
│   ├── features.py           # lagged features + timing table
│   ├── evaluation.py         # rolling evaluation, baselines, metrics
│   ├── models.py             # revenue growth models (Ridge, Lasso, forest)
│   ├── championship.py       # title ranking: features, scorers, evaluation
│   └── plots.py              # shared figure style
├── reports/figures/          # figures used in the write-up
├── tests/
│   ├── test_data.py          # data decisions as tests
│   ├── test_features.py      # leakage and evaluation guards
│   ├── test_models.py        # model wrappers and tuning splits
│   └── test_championship.py  # ranking, leakage and label guards
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Getting started

Requires Python 3.10+.

**Windows (PowerShell)**

```powershell
git clone <repo-url>
cd bank-of-horsepower
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

**macOS / Linux**

```bash
git clone <repo-url>
cd bank-of-horsepower
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

**Run the tests**

```bash
pytest -v
```

**Open the notebooks**

```bash
jupyter notebook
```

Select the `.venv` kernel. The notebooks import from the `boh` package, so `pip install -e .` must have run first.

---

## Decisions log

Every significant choice and its reasoning lives in [`NOTES.md`](notebooks/NOTES.md). Key ones so far:

| Decision | Choice | Reason |
| --- | --- | --- |
| Champion labels | Rebuilt from historical record | Source mislabels Red Bull's six titles as losses |
| 2026 label | NaN | Season undecided; 0 would mean "lost" |
| Pre-2021 cost cap | NaN in stored data; dropped as a feature | No cap existed; 0 would claim a value. Identical for all teams in a season, so it can't explain differences between them |
| 2020 season | Kept in training and testing | Team revenue grew a normal +4.6%; only F1-wide revenue dipped |
| 2026 | Predicted, not scored | Its finances are projections, not outcomes |
| Revenue target for models | Log growth, converted back to $M | Zero growth = naive baseline; trees can't extrapolate levels |
| Hyperparameter tuning | Inner splits on the last 3 training seasons | The test season never influences model choice |
| Championship features | Within-season shares of money + momentum | Titles depend on money relative to rivals; absolute amounts drift upwards |
| Logistic `C` for titles | Fixed at 1, not tuned | Three champions in the first training window; tuning on test seasons would be cheating |
| 2020 F1 revenue | Component sum (1,179) instead of reported total (766) | Total disagrees with its components by 413 while every other season matches; 1,179 matches F1's reported ~$1.15bn |
| Revenue components and viewer columns | Dropped | Fixed split / placeholders; no extra information |
| Race-level tables | Excluded | No path from drivers to teams |

---

## Limitations

- **Partly generated data.** Results demonstrate a method, not facts about real F1 finances.
- **Survivorship bias.** Teams that went out of business are absent.
- **Small sample.** 17 seasons, 10 teams, and 16 decided championships: few enough that one unusual season can move every metric.
- **Regime changes.** Major rule changes (2014, 2022, 2026) can reset the competitive order overnight; nothing in this dataset describes them.
- **Simplified timing.** Season-*t* finances are treated as known before season *t+1*, although real team accounts are published later.

---

## Author

Frederick Boafo, MSc Applied Data Science & AI, SRH University Heidelberg.

The original group project was built with Suryawanshi Sahil Chandrakant, Wadile Hrithik Ramesh, Myakal Akshay Pramod and Kenkere Sridhar Shashank. This repository is a solo rebuild from the raw data.
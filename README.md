# ATP Tennis Match Outcome Prediction

Machine learning pipeline that predicts the winner of ATP tennis matches from ten years
of historical match data, built as a capstone project for the *Objavovanie znalostí*
(Knowledge Discovery / OZNAL) course at FIIT STU.

## Overview

The project takes raw ATP match records and turns them into a supervised learning problem:
given two players and the context of a match, predict who wins. The focus was less on a
single model and more on doing the fundamentals right — leak-free feature engineering,
a proper temporal train/test split, and comparing models fairly on the same folds.

## Data

- **Source:** [Jeff Sackmann's `tennis_atp` dataset](https://github.com/JeffSackmann/tennis_atp)
- **Range:** ATP main-tour matches from 2015–2024 (`atp_matches_2015.csv` … `atp_matches_2024.csv`)

## Methodology

- **Feature engineering** (`preprocessing.Rmd`): matches are reshaped into a long,
  player-match format so that rolling statistics can be computed per player over time —
  recent form, fatigue (matches/days played recently), surface-specific win rate,
  head-to-head record, and tiebreak win rate, among others.
- **No future leakage** (`no_future.R`): every rolling feature is computed strictly from
  matches *before* the one being predicted, and the train/test split is chronological
  rather than random, so the model is never evaluated on information it could not have
  had at prediction time.
- **Two feature spaces**, explored in parallel (`modelling.Rmd` / `modelling2.Rmd`):
  - a LASSO-selected subset of the engineered features
  - a PCA-reduced representation of the same feature set

## Models & results

Three models were trained and compared on the same chronological test split:

| Model                                              | Test AUC  | Test accuracy |
|----------------------------------------------------|:---------:|:-------------:|
| Better-ranked player wins (baseline)               | –         | 63.9 %        |
| Logistic Regression (`glmnet`, 10 LASSO features)  | 0.685     | 62.2 %        |
| Random Forest (all 61 features)                    | 0.717     | 65.6 %        |
| XGBoost (all 61 features)                          | **0.719** | 65.4 %        |

XGBoost and Random Forest are practically tied. The final logistic regression loses to the
baseline because the LASSO selection drops all ranking features.

> **Earlier versions reported an XGBoost AUC of 0.846, which was future leakage.** All rounds
> of a tournament share one `tourney_date`, and some source files list the final first, so
> early rounds saw later results. `preprocessing.Rmd` and `no_future.R` now sort by date,
> round and match number, and `modelling2.Rmd`, the saved models and the apps use the fixed
> data. `modelling.Rmd` (older notebook), `models/best*`, `models/all_features/` and
> `models/lasso_pca/` still hold the old results. `modelling2.html` has the new tables and
> plots but still the old commentary; the current text is in `modelling2.Rmd`.

## Betting backtest (`betting/`)

Question: would betting on the models' predictions have been profitable? **No.**

- **Data:** closing margin-free probabilities from [Bet Better](https://betbetter.world/studies/tennis-atp-favourites-2024-2026)
  (CC BY 4.0, average of about 14 bookmakers, Grand Slams / Masters / ATP 500 only) and
  2025–2026 results from [TML](https://stats.tennismylife.org/tennis-match-database) (non-commercial use).
  Real prices are approximated by adding the average measured margin of 4.61 %.
- **Protocol:** betting rules chosen on 2024 odds, then locked and tested on 2025–2026.
  Do not tune anything on 2025–2026 again; new ideas need matches played after 2026-10-28.
- **Final test (1136 matches):** market AUC 0.764, XGBoost 0.747. The model adds no
  significant information to the price (p = 0.28). ROI of "bet when XGBoost sees value":
  −6.5 % (95 % CI −16.0 % to +3.5 %). All six locked rules lost money at the average margin.

```
Rscript betting/fetch_data.R         # download odds and results into betting/data/ (not in git)
Rscript betting/backtest.R           # leakage comparison + development on 2024
Rscript betting/backtest.R --final   # locked test on 2025-2026
```

## Interactive app

Two Shiny apps (`app.R`, `app2.R`) let you explore the data and try the trained models
interactively rather than only reading static reports.

## Project structure

```
preprocessing.Rmd / .html   data cleaning + rolling feature engineering
no_future.R                  temporal-leakage guard / chronological split logic
modelling2.Rmd / .html       final modelling notebook (all, LASSO and PCA features, tuning)
modelling.Rmd                older version of the modelling notebook
project.R                    main pipeline entry point
app.R, app2.R                Shiny apps
betting/                     betting backtest with leakage-free features, results_*.txt
models/                      saved trained models
processed/                   processed/engineered datasets
atp_matches_YYYY.csv         raw source data (2015–2024)
2_summary.pdf, OZNAL-onepager.pdf   project write-ups
zadanie.docx                 original assignment brief
```

## Getting started

1. Open `Capstone_Project.Rproj` in RStudio (keeps all paths relative to the project root).
2. Install the required packages, e.g.:
   ```r
   install.packages(c("tidyverse", "glmnet", "randomForest", "xgboost", "shiny", "caret"))
   ```
3. Run `preprocessing.Rmd` to regenerate the processed dataset (or use the pre-built files
   in `processed/`).
4. Run `modelling2.Rmd` to train/evaluate the models (about 75 minutes). This is needed
   before using the apps: the `.rds` models and the knitr cache are not in git.
5. Launch an app locally:
   ```r
   shiny::runApp("app.R")
   ```

## Acknowledgements

Match data courtesy of [Jeff Sackmann / tennis_atp](https://github.com/JeffSackmann/tennis_atp),
made available for research and educational use.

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

| Model                          | Test AUC |
|---------------------------------|:--------:|
| Logistic Regression (`glmnet`)  | 0.788    |
| Random Forest                   | 0.829    |
| XGBoost                         | **0.846** |

## Interactive app

Two Shiny apps (`app.R`, `app2.R`) let you explore the data and try the trained models
interactively rather than only reading static reports.

## Project structure

```
preprocessing.Rmd / .html   data cleaning + rolling feature engineering
no_future.R                  temporal-leakage guard / chronological split logic
modelling.Rmd                modelling on the LASSO-selected feature set
modelling2.Rmd / .html       modelling on the PCA-reduced feature set
project.R                    main pipeline entry point
app.R, app2.R                Shiny apps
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
4. Run `modelling.Rmd` or `modelling2.Rmd` to train/evaluate the models.
5. Launch an app locally:
   ```r
   shiny::runApp("app.R")
   ```

## Acknowledgements

Match data courtesy of [Jeff Sackmann / tennis_atp](https://github.com/JeffSackmann/tennis_atp),
made available for research and educational use.

# Can the project's models make money against bookmaker closing prices?
#   Rscript betting/backtest.R           development: models up to 2023, odds of 2024 only
#   Rscript betting/backtest.R --final   locked rules on 2025-2026 (meant to be run once)
source("betting/features.R")
suppressPackageStartupMessages({ library(xgboost); library(glmnet); library(randomForest); library(pROC) })
options(width = 170)
FINAL <- "--final" %in% commandArgs(trailingOnly = TRUE)
MARGIN <- 0.0461  # average bookmaker margin measured by the odds source

# ---- data ----
files <- sprintf("atp_matches_%d.csv", 2015:2024)
if (FINAL) files <- c(files, "betting/data/tml_2025.csv", "betting/data/tml_2026.csv")
matches <- read_matches(files)
feats <- add_elo(build_features(matches))
elo_cols <- setdiff(names(feats), id_cols)
project_cols <- setdiff(elo_cols, c("elo_diff", "surface_elo_diff"))

odds <- read_csv("betting/data/odds.csv", show_col_types = FALSE) |>
  filter(if (FINAL) year(date) >= 2025 else year(date) == 2024) |>
  transmute(odds_id = row_number(), odds_date = date, tournament,
            level = coalesce(level, "ATP500"),  # source leaves Vienna and Basel 2026 empty
            key = player_key(favourite), opp_key = player_key(underdog), p_market = fav_chance, fav_won)

# ---- models ----
xy <- function(d, cols) list(x = as.matrix(d[cols]), y = d$did_win)
xgb_params <- function(depth, mcw) list(objective = "binary:logistic", eval_metric = "logloss", eta = 0.05,
  max_depth = depth, min_child_weight = mcw, subsample = 0.8, colsample_bytree = 0.8, nthread = 4)

tune_xgb <- function(d, cols) {
  tr <- xy(filter(d, year <= 2022), cols); va <- xy(filter(d, year == 2023), cols)
  dtr <- xgb.DMatrix(tr$x, label = tr$y); dva <- xgb.DMatrix(va$x, label = va$y)
  expand_grid(depth = c(2, 3, 5, 7), mcw = c(10, 50)) |> pmap_dfr(\(depth, mcw) {
    set.seed(12)
    b <- xgb.train(xgb_params(depth, mcw), dtr, 1500, evals = list(val = dva), early_stopping_rounds = 30, verbose = 0)
    log <- attributes(b)$evaluation_log$val_logloss
    tibble(depth, mcw, rounds = which.min(log), logloss = min(log))
  }) |> slice_min(logloss, n = 1, with_ties = FALSE)
}
impute <- function(x, med) { for (j in colnames(x)) x[is.na(x[, j]), j] <- med[[j]]; x }

# both rows describe one match, so make the two probabilities add up to 1
symmetric <- function(d, p) {
  other <- tibble(match_id = d$match_id, opp_key = d$key, p_o = p)
  left_join(tibble(match_id = d$match_id, opp_key = d$opp_key, p), other, by = c("match_id", "opp_key")) |>
    transmute((p + 1 - p_o) / 2) |> pull()
}
# Trains on all years before yr and predicts every player row of yr
predict_year <- function(d, yr, best, best_elo) {
  te_d <- filter(d, year == yr); tr_d <- filter(d, year < yr)
  fit_xgb <- function(cols, b) {
    tr <- xy(tr_d, cols); set.seed(12)
    m <- xgb.train(xgb_params(b$depth, b$mcw), xgb.DMatrix(tr$x, label = tr$y), b$rounds, verbose = 0)
    symmetric(te_d, predict(m, xy(te_d, cols)$x))
  }
  tr <- xy(tr_d, project_cols); med <- apply(tr$x, 2, median, na.rm = TRUE)
  xi <- impute(tr$x, med); ti <- impute(xy(te_d, project_cols)$x, med)
  set.seed(12)
  lr <- cv.glmnet(xi, tr$y, family = "binomial", alpha = 0)
  rf <- randomForest(xi, factor(tr$y), ntree = 300, nodesize = 20)
  te_d |> select(all_of(id_cols)) |> mutate(
    xgb = fit_xgb(project_cols, best),
    lr = symmetric(te_d, predict(lr, ti, s = "lambda.min", type = "response")[, 1]),
    rf = symmetric(te_d, predict(rf, ti, type = "prob")[, "1"]),
    xgb_elo = fit_xgb(elo_cols, best_elo))
}

join_odds <- function(odds, preds) {
  j <- inner_join(odds, preds, by = c("key", "opp_key"), relationship = "many-to-many") |>
    mutate(gap = as.numeric(odds_date - date)) |> filter(gap >= -3, gap <= 21) |>
    slice_min(abs(gap), n = 1, with_ties = FALSE, by = odds_id)
  stopifnot(mean(j$fav_won == j$did_win) > 0.99)  # two independent sources must agree on results
  filter(j, fav_won == did_win)
}

# ---- betting ----
# One row per possible bet (both players). Price = fair market price shortened by the margin.
to_bets <- function(j, model, margin = MARGIN) {
  b <- bind_rows(transmute(j, odds_id, odds_date, level, p = .data[[model]], q = p_market, won = fav_won),
                 transmute(j, odds_id, odds_date, level, p = 1 - .data[[model]], q = 1 - p_market, won = 1 - fav_won))
  mutate(b, price = pmax(1 / (q * (1 + margin)), 1.01), ev = p * price - 1, profit = won * price - 1)
}
roi <- function(b, n_boot = 4000) {
  if (nrow(b) < 2) return(tibble(bets = nrow(b), avg_price = NA, roi = NA, lo = NA, hi = NA))
  set.seed(1); s <- replicate(n_boot, mean(sample(b$profit, replace = TRUE)))
  tibble(bets = nrow(b), avg_price = mean(b$price), roi = mean(b$profit), lo = quantile(s, .025), hi = quantile(s, .975))
}
logloss <- function(p, y) -mean(y * log(p) + (1 - y) * log(1 - p))
models <- c("xgb", "lr", "rf", "xgb_elo")
quality <- function(j, cols = c("p_market", models))
  map_dfr(cols, \(m) tibble(model = m, n = nrow(j), accuracy = mean((j[[m]] > .5) == j$fav_won),
    auc = as.numeric(auc(roc(c(j$fav_won, 1 - j$fav_won), c(j[[m]], 1 - j[[m]]), quiet = TRUE, direction = "<"))),
    logloss = logloss(j[[m]], j$fav_won)))
show <- function(title, x) { cat("\n##", title, "\n"); print(as.data.frame(x), digits = 3, row.names = FALSE) }

# Self-check: a fair coin at fair odds less margin must lose exactly the margin share
local({
  j <- tibble(odds_id = 1:2, odds_date = as.Date("2024-01-01"), level = "x", xgb = .6, p_market = .5, fav_won = 0:1)
  stopifnot(abs(mean(to_bets(j, "xgb")$profit) - (1 / (1 + MARGIN) - 1)) < 1e-12)
})

# Rules locked on 2024 odds before any 2025-2026 result was looked at.
# p = model probability, q = market probability, ev = expected profit according to the model
rules <- list(
  "A  XGB, ev > 0"                            = list("xgb", \(b) b$ev > 0),
  "B  XGB, ev > 5 %"                          = list("xgb", \(b) b$ev > .05),
  "C  XGB, ev > 0, Masters 1000, price <= 3"  = list("xgb", \(b) b$ev > 0 & b$level == "Masters 1000" & b$price <= 3),
  "D  XGB + Elo, ev > 5 %, price <= 2"        = list("xgb_elo", \(b) b$ev > .05 & b$price <= 2),
  "E  favourite q >= 70 %, XGB p >= 60 %"     = list("xgb", \(b) b$q >= .7 & b$p >= .6),
  "F  favourite q >= 70 %, no model"          = list("xgb", \(b) b$q >= .7))

evaluate <- function(j, name) {
  show(paste(name, "- prediction quality on matches with odds"), quality(j))
  # does the model know anything the price does not? (coefficient of the model's log-odds)
  show(paste(name, "- information added to the market price"), map_dfr(models, \(m) {
    p <- pmin(pmax(j[[m]], .01), .99)
    s <- summary(glm(j$fav_won ~ qlogis(j$p_market) + qlogis(p), family = binomial))$coefficients[3, ]
    tibble(model = m, coef = s[1], se = s[2], p_value = s[4])
  }))
  # 4.61 % = average bookmaker, 2 % = sharp bookmaker, 0 % = best price over all bookmakers (optimistic)
  for (margin in c(MARGIN, .02, 0))
    show(sprintf("%s - ROI per flat bet, margin %.2f %%", name, 100 * margin),
         imap_dfr(rules, \(r, n) { b <- to_bets(j, r[[1]], margin); roi(b[r[[2]](b), ]) |> mutate(rule = n, .before = 1) }))
}

best <- tune_xgb(feats, project_cols); best_elo <- tune_xgb(feats, elo_cols)
show("XGBoost settings chosen on 2023", bind_rows(project = best, with_elo = best_elo, .id = "features"))

if (FINAL) {
  j <- map_dfr(2025:2026, \(y) join_odds(filter(odds, year(odds_date) == y), predict_year(feats, y, best, best_elo)))
  cat("\nOdds matched:", nrow(j), "of", nrow(odds), "\n")
  write_csv(j, "betting/data/final_predictions.csv")
  evaluate(j, "FINAL TEST 2025-2026")
  for (y in 2025:2026) show(paste("XGB ev > 0,", y), roi(filter(to_bets(j, "xgb"), ev > 0, year(odds_date) == y)))
} else {
  auc_all <- function(p) as.numeric(auc(roc(p$did_win, p$xgb, quiet = TRUE, direction = "<")))
  leaky_d <- add_elo(build_features(matches, leaky = TRUE))
  leaky <- predict_year(leaky_d, 2024, tune_xgb(leaky_d, project_cols), best_elo); fixed <- predict_year(feats, 2024, best, best_elo)
  cat("\nXGB AUC on all 2024 matches: original order", round(auc_all(leaky), 3), "| fixed order", round(auc_all(fixed), 3), "\n")
  show("Original leaky features, XGB ev > 0 (profit not real)", roi(filter(to_bets(join_odds(odds, leaky), "xgb"), ev > 0)))
  j <- join_odds(odds, fixed)
  cat("\nOdds matched:", nrow(j), "of", nrow(odds), "\n")
  evaluate(j, "DEVELOPMENT 2024")
}

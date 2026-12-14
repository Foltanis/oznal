# Same features as preprocessing.Rmd, with one fix: matches inside a tournament are
# put in playing order first. All rounds share one tourney_date, and in the 2019, 2020
# and 2022-2024 files the final is listed first, so the original lag()-based features
# of an early round contain the results of later rounds.
suppressPackageStartupMessages({ library(tidyverse); library(zoo) })

# Sackmann, TML and the odds file spell a few players differently
aliases <- c("Aleksandr Shevchenko" = "Alexander Shevchenko", "Albert Ramos-Vinolas" = "Albert Ramos",
             "Daniel Merida Aguilar" = "Daniel Merida", "Dominic Stephan Stricker" = "Dominic Stricker")

# "Yunchaokete Bu" and "Bu Yunchaokete" must give the same key, so name parts are sorted
player_key <- function(x) {
  x <- coalesce(unname(aliases[x]), x)
  iconv(x, to = "ASCII//TRANSLIT") |> tolower() |> str_replace_all("[^a-z ]", " ") |>
    str_split(" +") |> map_chr(\(p) paste(sort(p[p != ""]), collapse = " "))
}

read_matches <- function(files) {
  map_dfr(files, \(f) read_csv(f, show_col_types = FALSE, col_types = cols(.default = "c"))) |>
    select(-any_of("indoor")) |>
    type_convert(col_types = cols(
      .default = col_double(), tourney_id = "c", tourney_name = "c", surface = "c", tourney_level = "c",
      winner_id = "c", loser_id = "c", winner_seed = "c", loser_seed = "c", winner_entry = "c", loser_entry = "c",
      winner_name = "c", loser_name = "c", winner_hand = "c", loser_hand = "c",
      winner_ioc = "c", loser_ioc = "c", score = "c", round = "c")) |>
    mutate(winner_key = player_key(winner_name), loser_key = player_key(loser_name),
           tourney_level = if_else(tourney_level %in% c("250", "500"), "A", tourney_level),
           date = ymd(tourney_date)) |>
    # TML 2026 has real match dates, every other file the tournament start
    group_by(tourney_id) |> mutate(date = min(date)) |> ungroup()
}

region <- function(x) case_when(
  x %in% c("USA", "CAN") ~ "north_america",
  x %in% c("ARG", "BRA", "CHI", "COL", "ECU", "BOL", "PER", "URU", "VEN") ~ "south_america",
  x %in% c("MEX", "JAM", "BAR", "DOM", "CRC", "ESA", "GUA") ~ "central_america",
  x %in% c("ESP", "FRA", "ITA", "GER", "GBR", "AUT", "BEL", "CRO", "CZE", "DEN", "FIN", "GRE", "HUN", "IRL",
           "LTU", "LUX", "MDA", "MON", "NED", "NOR", "POL", "POR", "ROU", "SLO", "SVK", "SUI", "SWE", "UKR",
           "BLR", "BUL", "BIH", "SRB", "CYP", "EST", "LAT", "GEO") ~ "europe",
  x %in% c("RUS", "KAZ", "UZB") ~ "russia_centralasia",
  x %in% c("AUS", "NZL") ~ "oceania",
  x %in% c("JPN", "KOR", "CHN", "TPE", "HKG", "IND", "INA", "THA", "VIE") ~ "asia",
  x %in% c("RSA", "ZIM", "EGY", "MAR", "ALG", "TUN", "TOG") ~ "africa",
  x %in% c("ISR", "JOR", "LBN", "LIB", "IRI") ~ "middleeast",
  TRUE ~ "other")
regions <- c("north_america", "south_america", "central_america", "europe", "russia_centralasia",
             "oceania", "asia", "africa", "middleeast")

prev_mean <- function(x, k) lag(rollmeanr(x, k = k, fill = NA), 1)
prev_rate <- function(hit, n = rep(1, length(hit)))
  lag(cumsum(hit), 1, default = 0) / pmax(lag(cumsum(n), 1, default = 0), 1)

# One row per player and match. leaky = TRUE reproduces the original file order.
build_features <- function(m, leaky = FALSE) {
  optional <- c("winner_seed", "loser_seed", "winner_entry", "loser_entry", "minutes")
  derived <- c("date", "winner_key", "loser_key")
  m <- m |>
    filter(rowSums(is.na(pick(-all_of(c(optional, derived))))) < 10) |>
    mutate(across(c(winner_ht, loser_ht), \(h) case_when(h == 15 ~ 193, h == 71 ~ 178, TRUE ~ h)))

  heights <- bind_rows(select(m, key = winner_key, ht = winner_ht), select(m, key = loser_key, ht = loser_ht)) |>
    filter(!is.na(ht)) |> distinct(key, .keep_all = TRUE) |> deframe()
  m <- m |>
    mutate(winner_ht = coalesce(winner_ht, heights[winner_key]), loser_ht = coalesce(loser_ht, heights[loser_key])) |>
    drop_na(winner_ht, loser_ht, winner_age, loser_age, winner_rank, loser_rank, winner_rank_points, loser_rank_points) |>
    mutate(playing_order = match(round, c("R128", "R64", "R32", "R16", "RR", "QF", "SF", "BR", "F")))
  m <- if (leaky) arrange(m, date) else arrange(m, date, playing_order, match_num)
  m <- m |> mutate(
    match_id = row_number(),
    tourney_level_ord = coalesce(c(G = 5, F = 4, M = 3, O = 3, A = 2, D = 1)[tourney_level], 1),
    round_ord = coalesce(c(F = 8, SF = 7, QF = 6, R16 = 5, R32 = 4, R64 = 3, R128 = 2, RR = 4, BR = 1)[round], 1),
    had_tb = as.numeric(str_detect(score, "\\(\\d+\\)")))

  side <- function(me, opp, s, won) m |> transmute(
    match_id, date, surface, tourney_level_ord, round_ord, won = won, had_tb,
    key = .data[[paste0(me, "_key")]], opp_key = .data[[paste0(opp, "_key")]],
    rank = .data[[paste0(me, "_rank")]], points = .data[[paste0(me, "_rank_points")]],
    age = .data[[paste0(me, "_age")]], ht = .data[[paste0(me, "_ht")]], reg = region(.data[[paste0(me, "_ioc")]]),
    aces = replace_na(.data[[paste0(s, "_ace")]], 0),
    first_pct = if_else(.data[[paste0(s, "_svpt")]] > 0, .data[[paste0(s, "_1stIn")]] / .data[[paste0(s, "_svpt")]], NA),
    sv = .data[[paste0(s, "_SvGms")]],
    hold = if_else(sv > 0, (sv - (.data[[paste0(s, "_bpFaced")]] - .data[[paste0(s, "_bpSaved")]])) / sv, NA))

  p <- bind_rows(side("winner", "loser", "w", 1), side("loser", "winner", "l", 0)) |>
    arrange(date, match_id) |>
    group_by(key) |> mutate(
      form_last5 = prev_mean(won, 5), form_last10 = prev_mean(won, 10),
      avg_aces = prev_mean(aces, 20), first_serve = prev_mean(first_pct, 20), hold_pct = prev_mean(hold, 20),
      tiebreak_wr = prev_rate(won * had_tb, had_tb),
      fatigue = map_dbl(seq_along(date), \(i) sum(date[i] - date[seq_len(i - 1)] <= 30))) |>
    group_by(key, surface) |> mutate(surface_wr = prev_rate(won)) |>
    group_by(key, opp_key) |> mutate(h2h_wr = prev_rate(won)) |> ungroup()

  stats <- c("rank", "points", "age", "ht", "reg", "form_last5", "form_last10", "avg_aces", "first_serve",
             "hold_pct", "tiebreak_wr", "fatigue", "surface_wr", "h2h_wr")
  d <- inner_join(p, select(p, match_id, opp_key = key, all_of(stats)), by = c("match_id", "opp_key"),
                  suffix = c("", "_o"))
  out <- d |> transmute(
    match_id, date, key, opp_key, did_win = won,
    year = year(date), month = month(date),
    surface_hard = +(surface == "Hard"), surface_clay = +(surface == "Clay"), surface_grass = +(surface == "Grass"),
    tourney_level_ord, round_ord,
    player_rank = rank, opponent_rank = rank_o, player_rank_points = points, opponent_rank_points = points_o,
    player_age = age, opponent_age = age_o, player_ht = ht, opponent_ht = ht_o,
    rank_diff = rank_o - rank, rank_ratio = rank / rank_o, age_diff = age - age_o, ht_diff = ht - ht_o,
    rank_points_diff = points - points_o,
    player_form_last5 = form_last5, opponent_form_last5 = form_last5_o,
    diff_form_last5 = form_last5 - form_last5_o, diff_form_last10 = form_last10 - form_last10_o,
    player_surface_win_rate = surface_wr, opponent_surface_win_rate = surface_wr_o,
    diff_surface_win_rate = surface_wr - surface_wr_o,
    player_avg_aces = avg_aces, opponent_avg_aces = avg_aces_o, diff_avg_aces = avg_aces - avg_aces_o,
    player_hold_pct = hold_pct, opponent_hold_pct = hold_pct_o, diff_hold_pct = hold_pct - hold_pct_o,
    player_1stserve_pct = first_serve, diff_1stserve_pct = first_serve - first_serve_o,
    player_tiebreak_wr = tiebreak_wr, opponent_tiebreak_wr = tiebreak_wr_o,
    diff_tiebreak_win_rate = tiebreak_wr - tiebreak_wr_o,
    player_fatigue = fatigue, opponent_fatigue = fatigue_o, diff_matches_last_30d = fatigue - fatigue_o,
    player_h2h_win_rate = h2h_wr, diff_h2h_win_rate = h2h_wr - h2h_wr_o)
  for (r in regions) {
    out[[paste0("player_", r)]] <- +(d$reg == r)
    out[[paste0("opponent_", r)]] <- +(d$reg_o == r)
  }
  out
}

id_cols <- c("match_id", "date", "key", "opp_key", "did_win")

# Extra feature that was not in the project: Elo before the match, overall and per surface.
# d = output of build_features() without leakage; match_id is the playing order.
add_elo <- function(d) {
  w <- d |> filter(did_win == 1) |> arrange(match_id)
  surf <- with(w, case_when(surface_clay == 1 ~ "clay", surface_grass == 1 ~ "grass", TRUE ~ "hard"))
  elo <- function(a, b) {
    r <- new.env(); n <- new.env(); out <- matrix(0, length(a), 2)
    for (i in seq_along(a)) {
      ra <- get0(a[i], r, ifnotfound = 1500); rb <- get0(b[i], r, ifnotfound = 1500)
      na <- get0(a[i], n, ifnotfound = 0); nb <- get0(b[i], n, ifnotfound = 0)
      out[i, ] <- c(ra, rb)
      miss <- 1 - 1 / (1 + 10^((rb - ra) / 400))
      # K = 250 / (n + 5)^0.4 is the usual tennis setting: new players move faster
      assign(a[i], ra + 250 / (na + 5)^0.4 * miss, r); assign(b[i], rb - 250 / (nb + 5)^0.4 * miss, r)
      assign(a[i], na + 1, n); assign(b[i], nb + 1, n)
    }
    out
  }
  all <- elo(w$key, w$opp_key); s <- elo(paste(w$key, surf), paste(w$opp_key, surf))
  e <- tibble(match_id = w$match_id, d_all = all[, 1] - all[, 2], d_surf = s[, 1] - s[, 2])
  d |> left_join(e, by = "match_id") |>
    mutate(elo_diff = if_else(did_win == 1, d_all, -d_all), surface_elo_diff = if_else(did_win == 1, d_surf, -d_surf)) |>
    select(-d_all, -d_surf)
}

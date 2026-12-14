library(tidyverse)
library(magrittr)
library(Amelia)
library(purrr)
library(lubridate)
library(correlation)
library(corrplot)
library(rcompanion)
library(stringr)
library(dplyr)

set.seed(12)

# Read data matches from 2015 to 2024
matches <- list()
for (year in 2015:2024) { 
  file_name <- paste0("atp_matches_", year, ".csv")
  matches[[as.character(year)]] <- read_csv(file_name)
}

# sanity check for missing columns across all data frames
all_columns <- unique(unlist(lapply(matches, colnames)))

missing_columns <- lapply(names(matches), function(year) {
  setdiff(all_columns, colnames(matches[[year]]))
})

names(missing_columns) <- names(matches)
missing_columns

# Combine all data frames into one
matches <- bind_rows(matches)

# Missing map 
missmap(matches, main = "Missing values in ATP Matches dataset", col = c("red", "green"), legend = TRUE)

# Check for duplicates
duplicates <- matches %>% group_by(tourney_id, match_num) %>% 
  filter(n() > 1)
duplicates

# Percentage of missing values in each column where 
missing_percentage <- (colSums(is.na(matches)) / nrow(matches) * 100)
# exclude 0 missing values
missing_percentage <- missing_percentage[missing_percentage > 0]
missing_percentage

# Delete columns with more than 50% missing values
matches %<>% select(-all_of(names(missing_percentage[missing_percentage > 50])))
missing_percentage <- missing_percentage[missing_percentage <= 50]
missing_percentage

# minutes are post-match information so we will drop it
matches %<>% select(-c(minutes))

# drop rows where 10 or more columns are missing because it is too much missing values and it can cause bias in the model and also we have enough data to drop these rows
matches %<>% filter(rowSums(is.na(.)) < 10)

# find players with missing height and for each player with missing height try to find his height from other matches
missing_height_players <- matches %>%
  filter(is.na(winner_ht)) %>%
  select(player = winner_id) %>%
  bind_rows(
    matches %>%
      filter(is.na(loser_ht)) %>%
      select(player = loser_id)
  ) %>%
  distinct()

# number of players with missing height
nrow(missing_height_players)

# for each player with missing height try to find his height from other matches
missing_counter <- 0
found_counter <- 0
for (player in missing_height_players$player) { 
  player_height <- matches %>%
    filter(winner_id == player & !is.na(winner_ht)) %>%
    pull(winner_ht) %>%
    first()
  
  if (is.na(player_height)) {
    player_height <- matches %>%
      filter(loser_id == player & !is.na(loser_ht)) %>%
      pull(loser_ht) %>%
      first()
  }
  
  if (!is.na(player_height)) {
    matches <- matches %>%
      mutate(
        winner_ht = if_else(winner_id == player & is.na(winner_ht), player_height, winner_ht),
        loser_ht  = if_else(loser_id == player & is.na(loser_ht), player_height, loser_ht)
      )
    found_counter <- found_counter + 1
    }
    else {
      missing_counter <- missing_counter + 1
  }
}
found_counter
missing_counter

# drop all row where hight or age or rank or rank points is missing
matches %<>% filter(!is.na(winner_ht) & !is.na(loser_ht) &
                      !is.na(winner_age) & !is.na(loser_age) &
                      !is.na(winner_rank) & !is.na(loser_rank) &
                      !is.na(winner_rank_points) & !is.na(loser_rank_points))


# turney_id and name can be droped because we have turney_level
matches %<>% select(-c(tourney_id, tourney_name))


# columns types
matches %>% summarise_all(class) %>% pivot_longer(everything(), names_to = "column", values_to = "type") %>% print(n = Inf) 

# tpes of surface 
matches %>% group_by(surface) %>% summarise(count = n())

matches %<>%
  mutate(
    # Surface: one-hot encode
    surface_hard  = as.integer(surface == "Hard"),
    surface_clay  = as.integer(surface == "Clay"),
    surface_grass = as.integer(surface == "Grass"))
    # Carpet is the reference level (all zeros = carpet)

# round of the match
matches %>% group_by(round) %>% summarise(count = n())

# types of tourney level
matches %>% group_by(tourney_level) %>% summarise(count = n())

matches %<>%
  mutate(
    tourney_level_ord = case_when(
      tourney_level == "G" ~ 5,  # Grand Slam - highest
      tourney_level == "F" ~ 4,  # Tour Finals / season-ending
      tourney_level == "M" ~ 3,  # Masters 1000
      tourney_level == "A" ~ 2,  # ATP 500/250
      tourney_level == "D" ~ 1,  # Davis Cup
      tourney_level == "O" ~ 3,  # Olympics / other we have no notation but its just 58 rows
    ),
    
    # Round: ordinal encoding (higher = later round)
    round_ord = case_when(
      round == "F"    ~ 8,  # Final
      round == "SF"   ~ 7,  # Semi-final
      round == "QF"   ~ 6,  # Quarter-final
      round == "R16"  ~ 5,  # Round of 16
      round == "R32"  ~ 4,  # Round of 32
      round == "R64"  ~ 3,  # Round of 64
      round == "R128" ~ 2,  # Round of 128
      round == "RR"   ~ 4,  # Round robin ~ similar difficulty to R16/R32
      round == "BR"   ~ 1,  # Bronze medal match (Olympics) - rare, 3 rows
      )
  )
matches %<>% select(-c(tourney_level, round))

# date from numeric format
matches %<>% mutate(tourney_date = ymd(tourney_date))

# sort by playing order: all rounds share one tourney_date and some files list the final first
# the bronze medal match (round_ord 1) is played after the semi-finals (7)
matches %<>% arrange(tourney_date, if_else(round_ord == 1, 7.5, round_ord), match_num)

# match number have no meaning for the model
matches %<>% select(-match_num)

# number of numeric columns
matches %>% select(where(is.numeric)) %>% ncol()
# distibution of numeric columns
matches %>%
  select(where(is.numeric)) %>%
  summary()

# all numeric values seems right but loser_ht min cant be 15cm
# id 134087 has 2 matches and height 15cm -> real height 193cm (from web)
# id 209907 has 1 match and height 71cm -> real height 178cm (from web)
matches %<>%
  mutate(
    loser_ht = case_when(
      loser_id == 134087 ~ 193,
      loser_id == 209907 ~ 178,
      TRUE ~ loser_ht
    )
  )

# Plots
# Distributions of key numeric features
matches %>%
  select(winner_rank, loser_rank, winner_age, loser_age, winner_rank_points, loser_rank_points,
         winner_ht, loser_ht) %>%
  pivot_longer(everything()) %>%
  ggplot(aes(x = value)) +
  geom_histogram(bins = 40, fill = "steelblue", color = "white") +
  facet_wrap(~ name, scales = "free") +
  theme_minimal() +
  labs(title = "Distribution of key numeric features")
# rank and points are right skewed because there are more players with low rank and points than players with high rank and points but age and height are more normally distributed

# Winner vs loser comparison 
matches %>%
  select(winner_rank, loser_rank,
         winner_age, loser_age,
         winner_rank_points, loser_rank_points,
         winner_ht, loser_ht) %>%
  pivot_longer(everything(),
               names_to = "variable", values_to = "value") %>%
  mutate(
    player = if_else(str_detect(variable, "winner"), "Winner", "Loser"),
    
    feature = case_when(
      str_detect(variable, "age")         ~ "Age",
      str_detect(variable, "rank_points") ~ "Rank Points",
      str_detect(variable, "rank$")       ~ "Rank",
      str_detect(variable, "ht")          ~ "Height"
    ),
    
    # log transform len pre rank a rank_points
    value = case_when(
      feature %in% c("Rank", "Rank Points") ~ log1p(value),
      TRUE ~ value
    )
  ) %>%
  ggplot(aes(x = player, y = value, fill = player)) +
  geom_boxplot() +
  facet_wrap(~ feature, scales = "free_y") +
  theme_minimal() +
  labs(title = "Winner vs Loser comparison (log for Rank & Rank Points)",
       x = "", y = "Value", fill = "")
#ages of winner and loser are almost the same, rank is lower (better) for winner than loser and rank points is higher for winner than loser which is expected because better players win more matches and get more points and have better rank
# height seems to be higher for winner than loser can be an interesting feature for the model to learn from it because height can be an advantage in tennis because it can help players to serve better and to reach the ball better
# all outlier are real values because there are players with very high rank points and very low rank and also there are players with very high age and very low age so we will not drop any outliers because they are real values and they can be important for the model to learn from them 

# hand types 
matches %>%
  select(winner_hand, loser_hand) %>%
  pivot_longer(everything(), names_to = "variable", values_to = "hand") %>%
  group_by(variable, hand) %>%
  summarise(count = n()) %>%
  ggplot(aes(x = hand, y = count, fill = variable)) +
  geom_bar(stat = "identity", position = "dodge") +
  theme_minimal() +
  labs(title = "Distribution of Hand Types for Winners and Losers",
       x = "Hand Type", y = "Count", fill = "")
# right hand is more common than left hand but winrate is almost same

# countries values
matches %>% 
  select(winner_ioc, loser_ioc) %>%
  pivot_longer(everything(), values_to = "ioc") %>%
  group_by(ioc) %>%
  summarise(count = n(), .groups = "drop") %>%
  arrange(desc(count))
# 81 countries is too much so we will group countries into regions
matches <- matches %>%
  mutate(across(c(winner_ioc, loser_ioc), ~ case_when(
    . %in% c("USA", "CAN")                        ~ "NorthAmerica",
    . %in% c("ARG", "BRA", "CHI", "COL", "ECU",
             "BOL", "PER", "URU", "VEN")          ~ "SouthAmerica",
    . %in% c("MEX", "JAM", "BAR", "DOM", "CRC",
             "ESA", "GUA")                        ~ "CentralAmerica_Caribbean",
    . %in% c("ESP", "FRA", "ITA", "GER", "GBR", "AUT",
             "BEL", "CRO", "CZE", "DEN", "FIN", "GRE",
             "HUN", "IRL", "LTU", "LUX", "MDA", "MON",
             "NED", "NOR", "POL", "POR", "ROU", "SLO",
             "SVK", "SUI", "SWE", "UKR", "BLR", "BUL",
             "BIH", "SRB", "CYP", "EST", "LAT", "GEO") ~ "Europe",
    . %in% c("RUS", "KAZ", "UZB")                      ~ "Russia_CentralAsia",
    . %in% c("AUS", "NZL")                              ~ "Oceania",
    . %in% c("JPN", "KOR", "CHN", "TPE", "HKG",
             "IND", "INA", "THA", "VIE")                ~ "Asia",
    . %in% c("RSA", "ZIM", "EGY", "MAR", "ALG",
             "TUN", "TOG")                              ~ "Africa",
    . %in% c("ISR", "JOR", "LBN", "LIB", "IRI")        ~ "MiddleEast",
    TRUE ~ "OTHER"
  ))) %>%
  # One-hot encode both
  mutate(
    winner_north_america      = as.integer(winner_ioc == "NorthAmerica"),
    winner_south_america      = as.integer(winner_ioc == "SouthAmerica"),
    winner_central_america    = as.integer(winner_ioc == "CentralAmerica_Caribbean"),
    winner_europe            = as.integer(winner_ioc == "Europe"),
    winner_russia_centralasia= as.integer(winner_ioc == "Russia_CentralAsia"),
    winner_oceania           = as.integer(winner_ioc == "Oceania"),
    winner_asia              = as.integer(winner_ioc == "Asia"),
    winner_africa            = as.integer(winner_ioc == "Africa"),
    winner_middleeast        = as.integer(winner_ioc == "MiddleEast"),
    # OTHER is the reference level — all zeros means OTHER
    
    loser_north_america       = as.integer(loser_ioc == "NorthAmerica"),
    loser_south_america       = as.integer(loser_ioc == "SouthAmerica"),
    loser_central_america     = as.integer(loser_ioc == "CentralAmerica_Caribbean"),
    loser_europe             = as.integer(loser_ioc == "Europe"),
    loser_russia_centralasia = as.integer(loser_ioc == "Russia_CentralAsia"),
    loser_oceania            = as.integer(loser_ioc == "Oceania"),
    loser_asia               = as.integer(loser_ioc == "Asia"),
    loser_africa             = as.integer(loser_ioc == "Africa"),
    loser_middleeast         = as.integer(loser_ioc == "MiddleEast"),
  ) %>%
  # Drop the text region columns, keep only the dummies
  select(-c(winner_ioc, loser_ioc))

# names of players are not needed we have ids
matches %<>% select(-c(winner_name, loser_name))

# rename turney_date to match_date for better understanding
matches %<>% rename(match_date = tourney_date)

# reshape data to long format to make rolling stats
# Winner rows
winner_long <- matches %>%
  transmute(
    match_id    = row_number(),
    match_date,
    surface,                    # kept as text for surface-specific win rate grouping
    player_id   = winner_id,
    opponent_id = loser_id,
    won         = 1L,
    rank        = winner_rank,
    aces        = w_ace,
    df          = w_df,
    svpt        = w_svpt,
    first_in    = w_1stIn,
    first_won   = w_1stWon,
    second_won  = w_2ndWon,
    sv_gms      = w_SvGms,
    bp_saved    = w_bpSaved,
    bp_faced    = w_bpFaced,
    # Player-specific encoded columns
    hand        = winner_hand,
    age         = winner_age,
    ht          = winner_ht,
    north_america     = winner_north_america,
    south_america     = winner_south_america,
    central_america   = winner_central_america,
    europe            = winner_europe,
    russia_centralasia= winner_russia_centralasia,
    oceania           = winner_oceania,
    asia              = winner_asia,
    africa            = winner_africa,
    middleeast        = winner_middleeast
  )

# Loser rows
loser_long <- matches %>%
  transmute(
    match_id    = row_number(),
    match_date,
    surface,
    player_id   = loser_id,
    opponent_id = winner_id,
    won         = 0L,
    rank        = loser_rank,
    aces        = l_ace,
    df          = l_df,
    svpt        = l_svpt,
    first_in    = l_1stIn,
    first_won   = l_1stWon,
    second_won  = l_2ndWon,
    sv_gms      = l_SvGms,
    bp_saved    = l_bpSaved,
    bp_faced    = l_bpFaced,
    # Player-specific encoded columns
    hand        = loser_hand,
    age         = loser_age,
    ht          = loser_ht,
    north_america     = loser_north_america,
    south_america     = loser_south_america,
    central_america   = loser_central_america,
    europe            = loser_europe,
    russia_centralasia= loser_russia_centralasia,
    oceania           = loser_oceania,
    asia              = loser_asia,
    africa            = loser_africa,
    middleeast        = loser_middleeast
  )

long_data <- bind_rows(winner_long, loser_long) %>%
  arrange(match_date, match_id)

# For each player, for each match, compute stats from ALL prior matches.
compute_player_rolling_stats <- function(df) {
  df %>%
    group_by(player_id) %>%
    arrange(match_date, match_id) %>%
    mutate(
      match_num_career = row_number(),  # career match number for this player
      
      # --- Form features ---
      # Win rate in last 5 and last 10 matches (excluding current)
      form_last5  = lag(zoo::rollmeanr(won, k = 5,  fill = NA, align = "right"), 1),
      form_last10 = lag(zoo::rollmeanr(won, k = 10, fill = NA, align = "right"), 1),
      
      # Cumulative win rate overall (up to but not including this match)
      cum_wins    = lag(cumsum(won), 1, default = 0),
      cum_matches = lag(row_number(), 1, default = 0),  # will be row_number()-1 effectively
      form_career = cum_wins / pmax(cum_matches, 1),
      
      # --- Serve features (rolling averages of PAST matches) ---
      avg_aces_per_match = lag(
        zoo::rollmeanr(replace_na(aces, 0), k = 20, fill = NA, align = "right"), 1
      ),
      avg_df_per_match = lag(
        zoo::rollmeanr(replace_na(df, 0), k = 20, fill = NA, align = "right"), 1
      ),
      avg_1stserve_pct = lag(
        zoo::rollmeanr(
          if_else(!is.na(first_in) & !is.na(svpt) & svpt > 0,
                  first_in / svpt, NA_real_),
          k = 20, fill = NA, align = "right"
        ), 1
      ),
      avg_hold_pct = lag(
        zoo::rollmeanr(
          if_else(!is.na(bp_saved) & !is.na(bp_faced) & !is.na(sv_gms) & sv_gms > 0,
                  (sv_gms - (bp_faced - bp_saved)) / sv_gms, NA_real_),
          k = 20, fill = NA, align = "right"
        ), 1
      )
    ) %>%
    ungroup()
}

long_stats <- compute_player_rolling_stats(long_data)

# --- 5c. Surface-specific win rate ---
long_stats <- long_stats %>%
  group_by(player_id, surface) %>%
  arrange(match_date, match_id) %>%
  mutate(
    surface_cum_wins    = lag(cumsum(won), 1, default = 0),
    surface_cum_matches = lag(row_number(), 1, default = 1),
    surface_win_rate    = surface_cum_wins / pmax(surface_cum_matches, 1)
  ) %>%
  ungroup()


# --- 5d. Ace rate on current surface ---
long_stats <- long_stats %>%
  group_by(player_id, surface) %>%
  arrange(match_date, match_id) %>%
  mutate(
    ace_rate_on_surface = lag(
      zoo::rollmeanr(replace_na(aces, 0), k = 20, fill = NA, align = "right"), 1
    )
  ) %>%
  ungroup()


# --- 5e. Fatigue: matches played in last 30 days ---
# Custom function since rollmean doesn't work with time windows
compute_fatigue <- function(dates) {
  map_int(seq_along(dates), function(i) {
    if (i == 1) return(0L)
    past <- dates[1:(i-1)]
    sum(as.integer(dates[i] - past) <= 30)
  })
}

long_stats <- long_stats %>%
  group_by(player_id) %>%
  arrange(match_date) %>%
  mutate(
    matches_last_30d = compute_fatigue(match_date)
  ) %>%
  ungroup()

# Join tiebreak win rate into long_stats before anything else
long_stats <- long_stats %>%
  left_join(tb_long, by = c("match_id", "player_id"))

# =============================================================================
# 6. TIEBREAK WIN RATE
# =============================================================================
# Parse score column to detect tiebreaks and who won them

tiebreak_data <- matches %>%
  mutate(match_id = row_number()) %>%
  select(match_id, match_date, winner_id, loser_id, score) %>%
  mutate(
    # Count tiebreak sets: sets where score contains "(X)"
    n_tiebreaks = str_count(score, "\\(\\d+\\)"),
    has_tiebreak = n_tiebreaks > 0,
    # In Sackmann data, winner always wins the match.
    # We can only determine who won each tiebreak from the set scores.
    # Simplified approach: if match went to tiebreak, winner won the match tiebreak
    # More accurate parsing would require set-by-set analysis.
    # Here we record the match outcome in tiebreak matches.
    winner_won_tiebreak_match = has_tiebreak  # TRUE = winner of match won at least one TB
  )

# Winner tiebreak stats
winner_tb <- tiebreak_data %>%
  transmute(match_id, match_date,
            player_id = winner_id,
            tb_win = as.integer(winner_won_tiebreak_match),
            had_tb  = as.integer(has_tiebreak))

# Loser tiebreak stats
loser_tb <- tiebreak_data %>%
  transmute(match_id, match_date,
            player_id = loser_id,
            tb_win = 0L,  # loser lost the match when it went to tiebreak
            had_tb  = as.integer(has_tiebreak))

tb_long <- bind_rows(winner_tb, loser_tb) %>%
  arrange(match_date, match_id)

# Rolling tiebreak win rate
tb_long <- tb_long %>%
  group_by(player_id) %>%
  arrange(match_date, match_id) %>%
  mutate(
    tb_matches_cum = lag(cumsum(had_tb), 1, default = 0),
    tb_wins_cum    = lag(cumsum(tb_win * had_tb), 1, default = 0),
    tiebreak_win_rate = tb_wins_cum / pmax(tb_matches_cum, 1)
  ) %>%
  ungroup() %>%
  select(match_id, player_id, tiebreak_win_rate)

# =============================================================================
# 7. HEAD-TO-HEAD WIN RATE
# =============================================================================

compute_h2h <- function(df) {
  # For each match, compute player_A's win rate vs player_B in all PRIOR matches
  matches <- df %>%
    select(match_id, match_date, winner_id, loser_id) %>%
    arrange(match_date, match_id)
  
  # Build lookup: for each (player, opponent) pair, cumulative wins before this match
  h2h_winner <- matches %>%
    transmute(match_id, match_date,
              player_id = winner_id, opponent_id = loser_id, won = 1L)
  h2h_loser <- matches %>%
    transmute(match_id, match_date,
              player_id = loser_id, opponent_id = winner_id, won = 0L)
  
  h2h_long <- bind_rows(h2h_winner, h2h_loser) %>%
    arrange(match_date, match_id) %>%
    group_by(player_id, opponent_id) %>%
    mutate(
      h2h_wins_before    = lag(cumsum(won), 1, default = 0),
      h2h_matches_before = lag(row_number(), 1, default = 0),
      h2h_win_rate       = h2h_wins_before / pmax(h2h_matches_before, 1)
    ) %>%
    ungroup() %>%
    select(match_id, player_id, opponent_id, h2h_win_rate, h2h_matches_before)
  
  h2h_long
}

cat("Computing H2H features...\n")
h2h_stats <- compute_h2h(matches %>% mutate(match_id = row_number()))
cat("Done.\n")



# =============================================================================
# 8. JOIN ALL FEATURES BACK TO WIDE FORMAT
# =============================================================================
# Select only the columns we need from long_stats

player_stats_clean <- long_stats %>%
  select(
    match_id, player_id,
    form_last5, form_last10, form_career,
    avg_aces_per_match, avg_df_per_match,
    avg_1stserve_pct, avg_hold_pct,
    surface_win_rate, ace_rate_on_surface,
    matches_last_30d
  )

# Join tiebreak stats
player_stats_clean <- player_stats_clean %>%
  left_join(tb_long, by = c("match_id", "player_id"))

# Separate winner and loser stats
winner_stats <- long_stats %>%
  filter(won == 1L) %>%
  select(match_id, player_id,
         form_last5, form_last10, form_career,
         avg_aces_per_match, avg_df_per_match,
         avg_1stserve_pct, avg_hold_pct,
         surface_win_rate, ace_rate_on_surface,
         matches_last_30d, tiebreak_win_rate) %>%
  rename_with(~ paste0("w_", .), -match_id)

loser_stats <- long_stats %>%
  filter(won == 0L) %>%
  select(match_id, player_id,
         form_last5, form_last10, form_career,
         avg_aces_per_match, avg_df_per_match,
         avg_1stserve_pct, avg_hold_pct,
         surface_win_rate, ace_rate_on_surface,
         matches_last_30d, tiebreak_win_rate) %>%
  rename_with(~ paste0("l_", .), -match_id)

# H2H: split into winner perspective and loser perspective
h2h_winner_perspective <- h2h_stats %>%
  semi_join(matches %>% mutate(match_id = row_number()),
            by = c("match_id", "player_id" = "winner_id")) %>%
  select(match_id, w_h2h_win_rate = h2h_win_rate,
         w_h2h_matches = h2h_matches_before) %>%
  rename(winner_id = match_id)  # placeholder, fix below

# Cleaner H2H join approach
raw_with_id <- matches %>% mutate(match_id = row_number())

h2h_w <- h2h_stats %>%
  inner_join(raw_with_id %>% select(match_id, winner_id),
             by = c("match_id", "player_id" = "winner_id")) %>%
  select(match_id, w_h2h_win_rate = h2h_win_rate,
         w_h2h_matches = h2h_matches_before)

h2h_l <- h2h_stats %>%
  inner_join(raw_with_id %>% select(match_id, loser_id),
             by = c("match_id", "player_id" = "loser_id")) %>%
  select(match_id, l_h2h_win_rate = h2h_win_rate,
         l_h2h_matches = h2h_matches_before)


# =============================================================================
# 9. BUILD FINAL WIDE DATASET
# =============================================================================

model_data_wide <- raw_with_id %>%
  select(
    match_id, match_date,
    surface, surface_hard, surface_clay, surface_grass,
    tourney_level_ord, round_ord,
    winner_id, loser_id,
    winner_rank, loser_rank,
    winner_rank_points, loser_rank_points,
    winner_age, loser_age,
    winner_ht, loser_ht,
    starts_with("winner_north"), starts_with("winner_south"),
    starts_with("winner_central"), winner_europe,
    winner_russia_centralasia, winner_oceania,
    winner_asia, winner_africa, winner_middleeast,
    starts_with("loser_north"), starts_with("loser_south"),
    starts_with("loser_central"), loser_europe,
    loser_russia_centralasia, loser_oceania,
    loser_asia, loser_africa, loser_middleeast
  ) %>%
  mutate(
    year             = as.integer(format(match_date, "%Y")),
    rank_diff        = loser_rank        - winner_rank,
    rank_ratio       = winner_rank       / loser_rank,
    age_diff         = winner_age        - loser_age,
    ht_diff          = winner_ht         - loser_ht,
    rank_points_diff = winner_rank_points - loser_rank_points
  ) %>%
  left_join(winner_stats, by = "match_id") %>%
  left_join(loser_stats,  by = "match_id") %>%
  left_join(h2h_w,        by = "match_id") %>%
  left_join(h2h_l,        by = "match_id") %>%
  mutate(
    diff_form_last5        = w_form_last5         - l_form_last5,
    diff_form_last10       = w_form_last10        - l_form_last10,
    diff_surface_win_rate  = w_surface_win_rate   - l_surface_win_rate,
    diff_avg_aces          = w_avg_aces_per_match - l_avg_aces_per_match,
    diff_avg_df            = w_avg_df_per_match   - l_avg_df_per_match,
    diff_1stserve_pct      = w_avg_1stserve_pct   - l_avg_1stserve_pct,
    diff_hold_pct          = w_avg_hold_pct       - l_avg_hold_pct,
    diff_tiebreak_win_rate = w_tiebreak_win_rate  - l_tiebreak_win_rate,
    diff_matches_last_30d  = w_matches_last_30d   - l_matches_last_30d,
    diff_h2h_win_rate      = w_h2h_win_rate       - l_h2h_win_rate
  )

# =============================================================================
# 10. RESHAPE TO PLAYER-PERSPECTIVE (one row per player per match)
# =============================================================================
# This is critical: each match becomes TWO rows.
# The model sees "player_A vs player_B" and predicts did_A_win.
# This balances the classes (50% wins, 50% losses).

player_perspective <- bind_rows(
  # Winner's perspective
  model_data_wide %>%
    transmute(
      match_id, match_date, year, surface,
      surface_hard, surface_clay, surface_grass,
      tourney_level_ord, round_ord,
      # Player A = winner
      player_rank         = winner_rank,
      opponent_rank       = loser_rank,
      player_rank_points  = winner_rank_points,
      opponent_rank_points= loser_rank_points,
      player_age          = winner_age,
      opponent_age        = loser_age,
      player_ht           = winner_ht,
      opponent_ht         = loser_ht,
      rank_diff           = rank_diff,        # positive = player is better ranked
      rank_ratio          = rank_ratio,
      age_diff            = age_diff,
      ht_diff             = ht_diff,
      rank_points_diff    = rank_points_diff,
      player_form_last5   = w_form_last5,
      opponent_form_last5 = l_form_last5,
      diff_form_last5, diff_form_last10,
      player_surface_win_rate   = w_surface_win_rate,
      opponent_surface_win_rate = l_surface_win_rate,
      diff_surface_win_rate,
      player_avg_aces     = w_avg_aces_per_match,
      opponent_avg_aces   = l_avg_aces_per_match,
      diff_avg_aces,
      player_hold_pct     = w_avg_hold_pct,
      opponent_hold_pct   = l_avg_hold_pct,
      diff_hold_pct,
      player_1stserve_pct = w_avg_1stserve_pct,
      diff_1stserve_pct,
      player_tiebreak_wr  = w_tiebreak_win_rate,
      opponent_tiebreak_wr= l_tiebreak_win_rate,
      diff_tiebreak_win_rate,
      player_fatigue      = w_matches_last_30d,
      opponent_fatigue    = l_matches_last_30d,
      diff_matches_last_30d,
      player_h2h_win_rate = w_h2h_win_rate,
      diff_h2h_win_rate,
      did_win = 1L
    ),
  
  # Loser's perspective (flip all signs)
  model_data_wide %>%
    transmute(
      match_id, match_date, year, surface,
      surface_hard, surface_clay, surface_grass,
      tourney_level_ord, round_ord,
      player_rank         = loser_rank,
      opponent_rank       = winner_rank,
      player_rank_points  = loser_rank_points,
      opponent_rank_points= winner_rank_points,
      player_age          = loser_age,
      opponent_age        = winner_age,
      player_ht           = loser_ht,
      opponent_ht         = winner_ht,
      rank_diff           = -rank_diff,
      rank_ratio          = 1 / rank_ratio,
      age_diff            = -age_diff,
      ht_diff             = -ht_diff,
      rank_points_diff    = -rank_points_diff,
      player_form_last5   = l_form_last5,
      opponent_form_last5 = w_form_last5,
      diff_form_last5     = -diff_form_last5,
      diff_form_last10    = -diff_form_last10,
      player_surface_win_rate   = l_surface_win_rate,
      opponent_surface_win_rate = w_surface_win_rate,
      diff_surface_win_rate     = -diff_surface_win_rate,
      player_avg_aces     = l_avg_aces_per_match,
      opponent_avg_aces   = w_avg_aces_per_match,
      diff_avg_aces       = -diff_avg_aces,
      player_hold_pct     = l_avg_hold_pct,
      opponent_hold_pct   = w_avg_hold_pct,
      diff_hold_pct       = -diff_hold_pct,
      player_1stserve_pct = l_avg_1stserve_pct,
      diff_1stserve_pct   = -diff_1stserve_pct,
      player_tiebreak_wr  = l_tiebreak_win_rate,
      opponent_tiebreak_wr= w_tiebreak_win_rate,
      diff_tiebreak_win_rate = -diff_tiebreak_win_rate,
      player_fatigue      = l_matches_last_30d,
      opponent_fatigue    = w_matches_last_30d,
      diff_matches_last_30d = -diff_matches_last_30d,
      player_h2h_win_rate = l_h2h_win_rate,
      diff_h2h_win_rate   = -diff_h2h_win_rate,
      did_win = 0L
    )
) %>%
  arrange(match_date, match_id) %>%
  mutate(did_win = factor(did_win, levels = c(0, 1), labels = c("loss", "win")))

player_perspective <- player_perspective %>%
  mutate(month = as.integer(format(match_date, "%m"))) %>%
  select(-any_of(c("surface", "tourney_level", "round", "score", "match_id", "match_date",
                   "winner_id", "loser_id")))

# =============================================================================
# 11. HANDLE MISSING VALUES
# =============================================================================
# New players early in dataset will have NA rolling stats.
# Strategy: impute with the median for that surface/year group.

cat("Missing values before imputation:\n")
player_perspective %>%
  summarise(across(everything(), ~ sum(is.na(.)))) %>%
  pivot_longer(everything()) %>%
  filter(value > 0) %>%
  print()

# Simple median imputation per year (preserves temporal validity)
player_perspective <- player_perspective %>%
  group_by(year) %>%
  mutate(across(
    where(is.numeric),
    ~ if_else(is.na(.), median(., na.rm = TRUE), .)
  )) %>%
  ungroup()

cat("Missing values after imputation:", sum(is.na(player_perspective)), "\n")


# =============================================================================
# 12. TRAIN / VALIDATION / TEST SPLIT
# =============================================================================

train_data <- player_perspective %>% filter(year <= 2021)
val_data   <- player_perspective %>% filter(year == 2022)
test_data  <- player_perspective %>% filter(year == 2023)

cat("\nSplit summary:\n")
cat("Train:", nrow(train_data), "rows (", nrow(train_data)/2, "matches)\n")
cat("Val:  ", nrow(val_data),   "rows (", nrow(val_data)/2,   "matches)\n")
cat("Test: ", nrow(test_data),  "rows (", nrow(test_data)/2,  "matches)\n")


# =============================================================================
# 13. DEFINE FEATURE SETS FOR SCENARIO 1 (two partitions)
# =============================================================================

# Partition 1: Context features (rank, form, H2H, surface, fatigue)
context_features <- c(
  "rank_diff", "rank_ratio", "rank_points_diff",
  "age_diff", "ht_diff",
  "diff_form_last5", "diff_form_last10",
  "diff_surface_win_rate",
  "diff_h2h_win_rate",
  "diff_matches_last_30d",
  "diff_tiebreak_win_rate",
  "surface_hard", "surface_clay", "surface_grass",
  "tourney_level_ord", "round_ord"
)

# Partition 2: Serve-style features (historical serve stats)
serve_features <- c(
  "rank_diff",           # keep rank as baseline even in serve partition
  "diff_avg_aces",
  "diff_hold_pct",
  "diff_1stserve_pct",
  "player_avg_aces", "opponent_avg_aces",
  "player_hold_pct",  "opponent_hold_pct",
  "player_1stserve_pct",
  "ace_rate_on_surface",  # if available after join
  "surface_hard", "surface_clay", "surface_grass"
)

# All features combined
all_features <- union(context_features, serve_features)

target <- "did_win"


# =============================================================================
# 14. SAVE PROCESSED DATA
# =============================================================================

write_csv(train_data, "data/processed/train_data.csv")
write_csv(val_data,   "data/processed/val_data.csv")
write_csv(test_data,  "data/processed/test_data.csv")
write_csv(player_perspective, "data/processed/full_model_data.csv")

# Save feature lists for use in modelling script
saveRDS(list(
  context  = context_features,
  serve    = serve_features,
  all      = all_features,
  target   = target
), "data/processed/feature_lists.rds")

cat("\nAll data saved to data/processed/\n")
cat("Total engineered features:", length(all_features), "\n")
cat("Feature engineering complete.\n")

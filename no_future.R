library(tidyverse)
library(magrittr)
library(Amelia)
library(purrr)
library(lubridate)
library(correlation)
library(corrplot)
library(rcompanion)

set.seed(12)

# Read data matches from 2020 to 2024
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

matches2 <- matches

matches <- matches2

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





# cturney level different values
matches %>% group_by(tourney_level) %>% summarise(count = n())

# Score tells us the result of the game and its post game information so we will not drop it
matches %<>% select(-c(score))

# Names are not important because we have ids so we will drop them
matches %<>% select(-c(winner_name, loser_name, tourney_name))

# math_num is the id of the match wich is useless information and tourney_id we dont want to use because models can learn to predict the winner based on the tournament it should rather predict from turnament features as surface, draw_size and so on
matches %<>% select(-c(match_num, tourney_id))

# best of unique values
matches %>% group_by(best_of) %>% summarise(count = n())
# we will drop best of because it has only one value which is 3
matches %<>% select(-best_of)

# players ids are not important because we have the features of the players and model cant learn from them (big overfitting risk) so we will drop them
matches %<>% select(-c(winner_id, loser_id))

# columns types
matches %>% summarise_all(class) %>% pivot_longer(everything(), names_to = "column", values_to = "type")

# mutate columns types to right format
matches %<>%  mutate(
  surface       = as.factor(surface),
  tourney_level = as.factor(tourney_level),
  round         = as.factor(round),
  winner_hand   = as.factor(winner_hand),
  loser_hand    = as.factor(loser_hand),
  winner_ioc    = as.factor(winner_ioc),
  loser_ioc     = as.factor(loser_ioc)
)

# divide date into year and month to make it easier for the model to learn from it and also to drop the day because it is small change for the model to learn from it and it can cause overfitting and also we will drop the original date column
matches %<>%
  mutate(
    tourney_date = ymd(tourney_date),
    year  = year(tourney_date),
    month = month(tourney_date)
  ) %>%
  select(-tourney_date)

# looser and winner rank is most valuable information for the model so we will drop rows with missing values in these columns because imputing them is not a good idea and it can cause bias in the model
matches %<>% filter(!is.na(winner_rank) & !is.na(loser_rank))

# looser and winner age is also important information for the model so we will drop rows with missing values also missing percentage is very low ~0.15%
matches %<>% filter(!is.na(winner_age) & !is.na(loser_age))
# we have big amount of data (by connecting last 5 years) so we can afford to drop rows with missing values in important columns and we will not lose much information and also it will make our model better because it will not have to deal with missing values and it will learn from the real data

# distibution of numeric columns
matches %>%
  select(winner_rank, loser_rank, winner_age, loser_age, winner_rank_points, loser_rank_points) %>%
  summary()

# plot distribution of numeric columns
matches %>% 
  select(winner_rank, loser_rank, winner_age, loser_age, winner_rank_points, loser_rank_points) %>%
  pivot_longer(everything(), names_to = "column", values_to = "value") %>%
  ggplot(aes(x = value)) +
  geom_histogram(bins = 30, fill = "blue", color = "black") +
  facet_wrap(~ column, scales = "free_x") +
  theme_minimal() +
  labs(title = "Distribution of Numeric Columns", x = "Value", y = "Frequency")

# boxplots for numeric columns loser and winner in one plot to compare them 
matches %>% 
  select(winner_age, loser_age,
         winner_rank, loser_rank,
         winner_rank_points, loser_rank_points) %>%
  
  pivot_longer(cols = everything(),
               names_to = "variable",
               values_to = "value") %>%
  
  mutate(
    type = ifelse(str_detect(variable, "winner"), "Winner", "Loser"),
    feature = case_when(
      str_detect(variable, "age") ~ "Age",
      str_detect(variable, "rank_points") ~ "Rank Points",
      str_detect(variable, "rank$") ~ "Rank"
    )
  ) %>%
  
  ggplot(aes(x = type, y = value, fill = type)) +
  geom_boxplot() +
  facet_wrap(~ feature, scales = "free_y") +
  theme_minimal() +
  labs(
    title = "Winner vs Loser Comparison by Feature",
    x = "",
    y = "Value",
    fill = "Player"
  )

# ages of winner and loser are almost the same, rank is lower (better) for winner than loser and rank points is higher for winner than loser which is expected because better players win more matches and get more points and have better rank
# all outlier are real values because there are players with very high rank points and very low rank and also there are players with very high age and very low age so we will not drop any outliers because they are real values and they can be important for the model to learn from them 

# Randomly assign winner/loser to p1/p2 so model cant cheat
n <- nrow(matches)
flip <- sample(c(TRUE, FALSE), n, replace = TRUE)

matches %<>%
  mutate(
    # Numeric features as differences (p1 - p2)
    rank_diff        = if_else(flip, winner_rank         - loser_rank,
                               loser_rank          - winner_rank),
    rank_points_diff = if_else(flip, winner_rank_points  - loser_rank_points,
                               loser_rank_points   - winner_rank_points),
    
    # Categorical features for p1
    p1_hand = if_else(flip, winner_hand, loser_hand),
    p1_ioc  = if_else(flip, winner_ioc,  loser_ioc),
    p2_hand = if_else(flip, loser_hand,  winner_hand),
    p2_ioc  = if_else(flip, loser_ioc,   winner_ioc),
    p1_age = if_else(flip, winner_age, loser_age),
    p2_age = if_else(flip, loser_age,  winner_age),
    
    # Target: 1 if p1 won, 0 if p1 lost
    target = as.factor(if_else(flip, 1L, 0L))
  ) %>%
  # Drop original winner/loser columns
  select(-c(winner_rank, loser_rank,
            winner_rank_points, loser_rank_points,
            winner_age, loser_age,
            winner_hand, loser_hand,
            winner_ioc, loser_ioc))

# Sanity checks
table(matches$target)       # should be roughly 50/50

# Number of different countries in p1_ioc and p2_ioc and count
country_table <- matches %>% 
  select(p1_ioc, p2_ioc) %>%
  pivot_longer(everything(), names_to = "player", values_to = "ioc") %>%
  group_by(ioc) %>%
  summarise(count = n()) %>%
  arrange(desc(count))
country_table %>% print(n = 108) # top 10 countries

# draw size have just one value which is 32 so we will drop it
matches %<>% select(-draw_size)

# correlation matrix of numeric features 
correlation(matches)

num_df <- matches[sapply(matches, is.numeric)] # only numeric columns for correlation matrix
cor_mat <- cor(num_df, use = "pairwise.complete.obs")

corrplot(cor_mat,
         method = "color",
         type = "upper",
         tl.col = "black",
         tl.srt = 45,
         addCoef.col = "black",    # adds numbers
         number.cex = 0.7,         # number size
         number.digits = 2,        # 2 decimal places
         diag = FALSE)             # hide diagonal (always 1)

# t-test for each numeric feature vs target
numeric_cols <- c("rank_diff", "rank_points_diff", "p1_age", "p2_age", "year", "month")

map(numeric_cols, ~ {
  t_result <- t.test(matches[[.x]] ~ matches$target)
  tibble(
    feature  = .x,
    p_value  = t_result$p.value,
    mean_p1win  = t_result$estimate[1],
    mean_p1loss = t_result$estimate[2]
  )
}) %>% bind_rows()


factor_cols <- c("surface", "tourney_level", "round", "p1_hand", "p2_hand")

map(factor_cols, ~ {
  tbl <- table(matches[[.x]], matches$target)
  tibble(
    feature   = .x,
    p_value   = chisq.test(tbl)$p.value,
    cramers_v = cramerV(tbl)
  )
}) %>% bind_rows()

# What's driving the hand effect?
table(matches$p1_hand, matches$target) %>% prop.table(margin = 1)
table(matches$p2_hand, matches$target) %>% prop.table(margin = 1)

matches %>% count(p1_hand, sort = TRUE)

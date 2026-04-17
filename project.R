library(tidyverse)
library(magrittr)
library(Amelia)
library(purrr)

# Read data matches from 2020 to 2024
matches <- list()
for (year in 2020:2024) { 
  file_name <- paste0("atp_matches_futures_", year, ".csv")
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
missmap(matches, main = "Missing values in ATP Matches Futures dataset", col = c("red", "green"), legend = TRUE)

# Check for duplicates
duplicates <- matches %>% group_by(tourney_id, match_num) %>% 
  filter(n() > 1)
duplicates

# Percentage of missing values in each column where 
missing_percentage <- round(colSums(is.na(matches)) / nrow(matches) * 100, 2)
missing_percentage

# Delete columns with 100% missing values
m100missing <- names(missing_percentage[missing_percentage == 100])
matches <- matches %>% select(-all_of(m100missing))
missing_percentage <- missing_percentage[missing_percentage < 100]

missing_percentage

# Delete columns with more than 50% missing values
matches %<>% select(-all_of(names(missing_percentage[missing_percentage > 50])))
missing_percentage <- missing_percentage[missing_percentage <= 50]
missing_percentage

# Height for looser is 31.71% missing and for winner 16.69% also there are nonsense values as 3, 15, 71 and so on so we desided to drop these columns
matches %<>% select(-c(winner_ht, loser_ht))

# Score tells us the result of the game and its post game information so we will not drop it
matches %<>% select(-c(score))

# Names are not important because we have ids so we will drop them
matches %<>% select(-c(winner_name, loser_name, tourney_name))

# math_num is id of the match wich is useless information and tourney_id we dont want to use because models can learn to predict the winner based on the tournament it should rather predict from turnament features as surface, draw_size and so on
matches %<>% select(-c(match_num, tourney_id))


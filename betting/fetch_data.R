# Downloads match results (2025+) and closing odds into betting/data/.
# Sources were chosen because they allow automated access (checked 2026-12-14):
#   - betbetter.world: closing no-vig probabilities, CC BY 4.0, credit "Bet Better"
#   - stats.tennismylife.org (TML): results in Sackmann format, non-commercial use only
# tennis-data.co.uk is deliberately not used: its terms exclude bots and AI.
# Run from the project root: Rscript betting/fetch_data.R

sources <- c(
  "odds.csv"     = "https://betbetter.world/studies/data/tennis-atp-favourites-2024-2026.csv",
  "tml_2025.csv" = "https://stats.tennismylife.org/data/2025.csv",
  "tml_2026.csv" = "https://stats.tennismylife.org/data/2026.csv"
)

dir.create("betting/data", showWarnings = FALSE, recursive = TRUE)
for (f in names(sources)) {
  path <- file.path("betting/data", f)
  if (file.exists(path)) next  # keep the snapshot the results were computed on
  download.file(sources[[f]], path, mode = "wb", quiet = TRUE)
  n <- nrow(read.csv(path))
  if (n < 1000) { unlink(path); stop("Unexpected content for ", f, ": ", n, " rows") }
  cat(f, n, "rows\n")
}

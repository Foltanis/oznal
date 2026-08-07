# =============================================================================
# ATP Match Outcome Prediction — Shiny Application
# =============================================================================
# Run with: shiny::runApp("app.R")
# Requires: renv.lock for reproducibility (see bottom of file)
# =============================================================================

# =============================================================================
# ATP Match Outcome Prediction — Shiny Application
# =============================================================================

library(shiny)
library(shinydashboard)
library(shinyWidgets)
library(shinybusy)
library(tidyverse)
library(glmnet)
library(randomForest)
library(xgboost)
library(pROC)
library(caret)
library(DT)
library(plotly)

# ── Helper: prepare feature matrix ───────────────────────────────────────────
prepare_matrix <- function(data, features) {
  data %>%
    select(all_of(intersect(features, colnames(data)))) %>%
    mutate(across(everything(), as.numeric)) %>%
    as.matrix()
}

# ── Helper: evaluate predictions ─────────────────────────────────────────────
evaluate_model <- function(pred_prob, actual, threshold = 0.5) {
  pred_class <- factor(if_else(pred_prob > threshold, "win", "loss"),
                       levels = c("loss", "win"))
  cm  <- confusionMatrix(pred_class, actual, positive = "win")
  roc <- roc(as.numeric(actual == "win"), pred_prob, quiet = TRUE)
  list(
    accuracy  = round(cm$overall["Accuracy"],  4),
    precision = round(cm$byClass["Precision"], 4),
    recall    = round(cm$byClass["Recall"],    4),
    f1        = round(cm$byClass["F1"],        4),
    auc       = round(as.numeric(auc(roc)),    4),
    roc       = roc,
    cm        = cm$table
  )
}

# ── Best tuned parameters ─────────────────────────────────────────────────────
BEST_PARAMS <- list(
  lr  = list(alpha = 0.9, lambda_auto = TRUE),
  rf  = list(ntree = 600, mtry = 42, nodesize = 1),
  xgb = list(eta = 0.05, max_depth = 19,
             min_child_weight = 50, nrounds = 1000,
             subsample = 1, colsample_bytree = 1)
)

# =============================================================================
# UI
# =============================================================================

ui <- dashboardPage(
  skin = "blue",
  
  dashboardHeader(
    title = span(icon("tennis-ball", lib = "font-awesome"), "ATP Match Predictor"),
    titleWidth = 280
  ),
  
  dashboardSidebar(
    width = 280,
    sidebarMenu(
      id = "tabs",
      menuItem("Data Loading",      tabName = "data_load",  icon = icon("database")),
      menuItem("Data Exploration",  tabName = "explore",    icon = icon("search")),
      menuItem("Overview",          tabName = "overview",   icon = icon("home")),
      menuItem("Model Comparison",  tabName = "comparison", icon = icon("chart-bar")),
      menuItem("Logistic Regression", tabName = "lr",       icon = icon("project-diagram")),
      menuItem("Random Forest",     tabName = "rf",         icon = icon("tree")),
      menuItem("XGBoost",           tabName = "xgb",        icon = icon("bolt")),
      menuItem("Live Prediction",   tabName = "predict",    icon = icon("play")),
      menuItem("Feature Analysis",  tabName = "features",   icon = icon("search"))
    ),
    hr(),
    div(style = "padding: 10px 15px; color: #aaa; font-size: 11px;",
        strong("Dataset"), br(), "ATP Main Tour 2015–2024", br(), br(),
        strong("Split"), br(),
        "Train: 2015–2022", br(),
        "Val:   2023", br(),
        "Test:  2024"
    )
  ),
  
  dashboardBody(
    tags$head(tags$style(HTML("
      .content-wrapper { background-color: #f4f6f9; }
      .box { border-radius: 8px; }
      .metric-box { text-align: center; padding: 15px; }
      .metric-value { font-size: 32px; font-weight: bold; color: #3c8dbc; }
      .metric-label { font-size: 13px; color: #666; margin-top: 4px; }
      .param-section { background: #f9f9f9; padding: 12px;
                       border-radius: 6px; margin-bottom: 10px; }
    "))),
    
    tabItems(
      
      # ── Data Loading tab ─────────────────────────────────────────────────
      tabItem(tabName = "data_load",
              fluidRow(
                box(width = 12, title = "Data Loading", status = "primary",
                    solidHeader = TRUE,
                    p("Upload your processed CSV files or load from default paths.
                After loading, use the sampling controls to work with a subset.")
                )
              ),
              fluidRow(
                # Upload panel
                box(width = 4, title = "Upload Files", status = "info",
                    solidHeader = TRUE,
                    h4("Train data"),
                    fileInput("upload_train", NULL,
                              accept = ".csv", placeholder = "train_data.csv"),
                    h4("Validation data"),
                    fileInput("upload_val", NULL,
                              accept = ".csv", placeholder = "val_data.csv"),
                    h4("Test data"),
                    fileInput("upload_test", NULL,
                              accept = ".csv", placeholder = "test_data.csv"),
                    h4("Feature lists (.rds)"),
                    fileInput("upload_features", NULL,
                              accept = ".rds", placeholder = "feature_lists.rds"),
                    hr(),
                    actionButton("load_defaults", "Load from default paths",
                                 class = "btn-default btn-block",
                                 icon = icon("folder-open")),
                    br(),
                    uiOutput("load_status")
                ),
                
                # Sampling panel
                box(width = 4, title = "Sampling", status = "warning",
                    solidHeader = TRUE,
                    p("Select how many matches to use from each split.
                Smaller samples speed up model fitting."),
                    br(),
                    strong("Train set"),
                    uiOutput("train_size_ui"),
                    sliderInput("sample_train", "Matches to use",
                                min = 100, max = 1000, value = 1000, step = 100),
                    br(),
                    strong("Validation set"),
                    uiOutput("val_size_ui"),
                    sliderInput("sample_val", "Matches to use",
                                min = 100, max = 1000, value = 500, step = 100),
                    br(),
                    strong("Test set"),
                    uiOutput("test_size_ui"),
                    sliderInput("sample_test", "Matches to use",
                                min = 100, max = 1000, value = 500, step = 100),
                    br(),
                    checkboxInput("sample_stratify", "Stratify by outcome", value = TRUE),
                    actionButton("apply_sampling", "Apply Sampling",
                                 class = "btn-warning btn-block",
                                 icon = icon("filter"))
                ),
                
                # Summary panel
                box(width = 4, title = "Loaded Data Summary", status = "success",
                    solidHeader = TRUE,
                    h4("Raw dataset sizes"),
                    tableOutput("raw_sizes_table"),
                    hr(),
                    h4("Active sample sizes"),
                    tableOutput("sample_sizes_table"),
                    br(),
                    uiOutput("sampling_note")
                )
              )
      ),
      
      # ── Data Exploration tab ──────────────────────────────────────────────
      tabItem(tabName = "explore",
              fluidRow(
                box(width = 12, title = "Data Explorer", status = "primary",
                    solidHeader = TRUE,
                    fluidRow(
                      column(3,
                             selectInput("explore_split", "Dataset:",
                                         choices = c("Train" = "train",
                                                     "Validation" = "val",
                                                     "Test" = "test"),
                                         selected = "val")
                      ),
                      column(3,
                             selectInput("explore_feature", "Feature for distribution:",
                                         choices = NULL)
                      ),
                      column(3,
                             selectInput("explore_filter_outcome", "Filter by outcome:",
                                         choices = c("All" = "all",
                                                     "Win only" = "win",
                                                     "Loss only" = "loss"),
                                         selected = "all")
                      ),
                      column(3,
                             br(),
                             downloadButton("download_sample", "Download active sample",
                                            class = "btn-default btn-block")
                      )
                    )
                )
              ),
              fluidRow(
                box(width = 6, title = "Feature Distribution by Outcome",
                    status = "info",
                    plotlyOutput("explore_density", height = "320px")),
                box(width = 6, title = "Outcome Balance", status = "info",
                    plotlyOutput("explore_balance", height = "320px"))
              ),
              fluidRow(
                box(width = 12, title = "Data Table", status = "info",
                    DTOutput("explore_table"))
              )
      ),
      
      # ── Overview tab ─────────────────────────────────────────────────────
      tabItem(tabName = "overview",
              fluidRow(
                box(width = 12, title = "Project Overview", status = "primary",
                    solidHeader = TRUE,
                    p("This application demonstrates ATP match outcome prediction
                using three machine learning models trained on 10 years of
                ATP tour data (2015–2024)."),
                    p(strong("Hypothesis:"), " Pre-match player attributes and
                engineered form/serve features can predict ATP match outcomes
                significantly above the naive rank-based baseline."),
                    hr(),
                    fluidRow(
                      column(3, div(class = "metric-box",
                                    div(class = "metric-value", textOutput("n_train")),
                                    div(class = "metric-label", "Training matches (active sample)"))),
                      column(3, div(class = "metric-box",
                                    div(class = "metric-value", textOutput("n_val")),
                                    div(class = "metric-label", "Validation matches (active sample)"))),
                      column(3, div(class = "metric-box",
                                    div(class = "metric-value", textOutput("n_features")),
                                    div(class = "metric-label", "Features (Partition B)"))),
                      column(3, div(class = "metric-box",
                                    div(class = "metric-value", textOutput("rank_baseline")),
                                    div(class = "metric-label", "Rank heuristic baseline")))
                    )
                )
              ),
              fluidRow(
                box(width = 6, title = "Model Summary", status = "info",
                    tableOutput("model_summary_table")),
                box(width = 6, title = "Feature Partitions", status = "info",
                    tableOutput("partition_summary"))
              )
      ),
      
      # ── Model Comparison tab ──────────────────────────────────────────────
      tabItem(tabName = "comparison",
              fluidRow(
                box(width = 12, title = "Model Performance Comparison",
                    status = "primary", solidHeader = TRUE,
                    fluidRow(
                      column(4,
                             radioButtons("comparison_split", "Evaluate on:",
                                          choices = c("Validation set" = "val",
                                                      "Test set (final)" = "test"),
                                          selected = "val", inline = TRUE)
                      ),
                      column(4,
                             radioButtons("comparison_partition", "Feature partition:",
                                          choices = c("Partition A (baseline)" = "A",
                                                      "Partition B (full)" = "B"),
                                          selected = "B", inline = TRUE)
                      ),
                      column(4,
                             actionButton("run_comparison", "Run Comparison",
                                          class = "btn-primary btn-block",
                                          icon = icon("play"))
                      )
                    )
                )
              ),
              fluidRow(
                box(width = 12, title = "Metrics", status = "success",
                    DTOutput("comparison_table"))
              ),
              fluidRow(
                box(width = 6, title = "ROC Curves", status = "info",
                    plotlyOutput("roc_plot", height = "400px")),
                box(width = 6, title = "Accuracy Comparison", status = "info",
                    plotlyOutput("accuracy_bar", height = "400px"))
              )
      ),
      
      # ── LR tab ───────────────────────────────────────────────────────────
      tabItem(tabName = "lr",
              fluidRow(
                box(width = 4, title = "Logistic Regression Parameters",
                    status = "warning", solidHeader = TRUE,
                    div(class = "param-section",
                        p(strong("Regularization")),
                        sliderInput("lr_alpha", "Alpha (0=Ridge, 1=Lasso)",
                                    min = 0, max = 1,
                                    value = BEST_PARAMS$lr$alpha, step = 0.05),
                        p(em(style="color:#888; font-size:11px;",
                             "Best from tuning: α=", BEST_PARAMS$lr$alpha)),
                        sliderInput("lr_threshold", "Decision threshold",
                                    min = 0.3, max = 0.7, value = 0.5, step = 0.01),
                        numericInput("lr_nfolds", "CV folds for lambda",
                                     value = 5, min = 3, max = 10)
                    ),
                    actionButton("fit_lr", "Fit Model",
                                 class = "btn-warning btn-block",
                                 icon = icon("cogs")),
                    br(),
                    actionButton("reset_lr", "Reset to Best Parameters",
                                 class = "btn-default btn-block")
                ),
                box(width = 8, title = "LR Results", status = "warning",
                    fluidRow(
                      valueBoxOutput("lr_accuracy", width = 3),
                      valueBoxOutput("lr_auc",      width = 3),
                      valueBoxOutput("lr_f1",       width = 3),
                      valueBoxOutput("lr_lambda",   width = 3)
                    ),
                    plotlyOutput("lr_coef_plot", height = "350px")
                )
              ),
              fluidRow(
                box(width = 6, title = "ROC Curve", status = "warning",
                    plotlyOutput("lr_roc", height = "350px")),
                box(width = 6, title = "Lambda Path", status = "warning",
                    plotlyOutput("lr_lambda_path", height = "350px"))
              )
      ),

      # ── RF tab ───────────────────────────────────────────────────────────
      tabItem(tabName = "rf",
              fluidRow(
                box(width = 4, title = "Random Forest Parameters",
                    status = "success", solidHeader = TRUE,
                    div(class = "param-section",
                        p(strong("Tree Parameters")),
                        sliderInput("rf_ntree", "Number of trees",
                                    min = 100, max = 1000,
                                    value = BEST_PARAMS$rf$ntree, step = 50),
                        p(em(style="color:#888; font-size:11px;",
                             "Best: ntree=", BEST_PARAMS$rf$ntree)),
                        sliderInput("rf_mtry", "mtry (features per split)",
                                    min = 2, max = 43,
                                    value = BEST_PARAMS$rf$mtry, step = 1),
                        sliderInput("rf_nodesize", "Min node size",
                                    min = 1, max = 50,
                                    value = BEST_PARAMS$rf$nodesize, step = 1),
                        sliderInput("rf_threshold", "Decision threshold",
                                    min = 0.3, max = 0.7, value = 0.5, step = 0.01),
                        div(style = "color: #888; font-size: 11px;",
                            icon("info-circle"),
                            " RF training may take ~30 seconds")
                    ),
                    actionButton("fit_rf", "Fit Model",
                                 class = "btn-success btn-block",
                                 icon = icon("cogs")),
                    br(), br(),
                    actionButton("reset_rf", "Reset to Best Parameters",
                                 class = "btn-default btn-block")
                ),
                box(width = 8, title = "RF Results", status = "success",
                    fluidRow(
                      valueBoxOutput("rf_accuracy",    width = 3),
                      valueBoxOutput("rf_auc",         width = 3),
                      valueBoxOutput("rf_f1",          width = 3),
                      valueBoxOutput("rf_ntree_used",  width = 3)
                    ),
                    plotlyOutput("rf_imp_plot", height = "350px")
                )
              ),
              fluidRow(
                box(width = 6, title = "ROC Curve", status = "success",
                    plotlyOutput("rf_roc", height = "350px")),
                box(width = 6, title = "OOB Error Convergence", status = "success",
                    plotlyOutput("rf_oob_plot", height = "350px"))
              )
      ),
      
      # ── XGBoost tab ──────────────────────────────────────────────────────
      tabItem(tabName = "xgb",
              fluidRow(
                box(width = 4, title = "XGBoost Parameters",
                    status = "danger", solidHeader = TRUE,
                    div(class = "param-section",
                        p(strong("Learning Parameters")),
                        sliderInput("xgb_eta", "Learning rate (eta)",
                                    min = 0.01, max = 0.3,
                                    value = BEST_PARAMS$xgb$eta, step = 0.01),
                        p(em(style="color:#888; font-size:11px;",
                             "Best: eta=", BEST_PARAMS$xgb$eta)),
                        sliderInput("xgb_depth", "Max tree depth",
                                    min = 2, max = 25,
                                    value = BEST_PARAMS$xgb$max_depth, step = 1),
                        sliderInput("xgb_mcw", "Min child weight",
                                    min = 1, max = 100,
                                    value = BEST_PARAMS$xgb$min_child_weight, step = 1),
                        sliderInput("xgb_nrounds", "Max rounds (early stopping)",
                                    min = 100, max = 2000,
                                    value = BEST_PARAMS$xgb$nrounds, step = 50),
                        sliderInput("xgb_threshold", "Decision threshold",
                                    min = 0.3, max = 0.7, value = 0.5, step = 0.01)
                    ),
                    actionButton("fit_xgb", "Fit Model",
                                 class = "btn-danger btn-block",
                                 icon = icon("cogs")),
                    br(),
                    actionButton("reset_xgb", "Reset to Best Parameters",
                                 class = "btn-default btn-block")
                ),
                box(width = 8, title = "XGBoost Results", status = "danger",
                    fluidRow(
                      valueBoxOutput("xgb_accuracy",    width = 3),
                      valueBoxOutput("xgb_auc",         width = 3),
                      valueBoxOutput("xgb_f1",          width = 3),
                      valueBoxOutput("xgb_best_rounds", width = 3)
                    ),
                    plotlyOutput("xgb_imp_plot", height = "350px")
                )
              ),
              fluidRow(
                box(width = 6, title = "ROC Curve", status = "danger",
                    plotlyOutput("xgb_roc", height = "350px")),
                box(width = 6, title = "Training vs Validation Loss", status = "danger",
                    plotlyOutput("xgb_loss_plot", height = "350px"))
              )
      ),

      # ── Live Prediction tab ───────────────────────────────────────────────
      tabItem(tabName = "predict",
              fluidRow(
                box(width = 12, title = "Single Match Prediction",
                    status = "primary", solidHeader = TRUE,
                    p("Enter pre-match statistics to predict the outcome.
                All three models will predict simultaneously.")
                )
              ),
              fluidRow(
                box(width = 4, title = "Player", status = "info",
                    numericInput("p_rank",     "Player rank",        value = 50),
                    numericInput("p_rank_pts", "Player rank points", value = 1000),
                    numericInput("p_age",      "Player age",         value = 25),
                    numericInput("p_ht",       "Player height (cm)", value = 185),
                    selectInput("p_region", "Player region",
                                choices = c("Europe"="europe",
                                            "North America"="north_america",
                                            "South America"="south_america",
                                            "Central America"="central_america",
                                            "Asia"="asia",
                                            "Oceania"="oceania",
                                            "Africa"="africa",
                                            "Middle East"="middleeast",
                                            "Russia / Central Asia"="russia_centralasia"),
                                selected = "europe"),
                    sliderInput("p_form",  "Recent form (last 5, 0-1)",
                                min=0, max=1, value=0.6, step=0.05),
                    sliderInput("p_hold",  "Serve hold % (0-1)",
                                min=0, max=1, value=0.7, step=0.05),
                    sliderInput("p_surf_wr", "Surface win rate (0-1)",
                                min=0, max=1, value=0.55, step=0.05),
                    sliderInput("p_1st_pct", "1st serve in % (0-1)",
                                min=0.3, max=0.9, value=0.6, step=0.05),
                    sliderInput("p_ace_rate", "Avg aces per match",
                                min=0, max=20, value=5, step=1),
                    sliderInput("p_tb_wr", "Tiebreak win rate (0-1)",
                                min=0, max=1, value=0.5, step=0.05),
                    sliderInput("p_fatigue", "Matches last 30 days",
                                min=0, max=15, value=3, step=1)
                ),
                box(width = 4, title = "Opponent", status = "warning",
                    numericInput("o_rank",     "Opponent rank",        value = 80),
                    numericInput("o_rank_pts", "Opponent rank points", value = 700),
                    numericInput("o_age",      "Opponent age",         value = 27),
                    numericInput("o_ht",       "Opponent height (cm)", value = 183),
                    selectInput("o_region", "Opponent region",
                                choices = c("Europe"="europe",
                                            "North America"="north_america",
                                            "South America"="south_america",
                                            "Central America"="central_america",
                                            "Asia"="asia",
                                            "Oceania"="oceania",
                                            "Africa"="africa",
                                            "Middle East"="middleeast",
                                            "Russia / Central Asia"="russia_centralasia"),
                                selected = "europe"),
                    sliderInput("o_form",  "Opponent form (last 5, 0-1)",
                                min=0, max=1, value=0.4, step=0.05),
                    sliderInput("o_hold",  "Opponent hold % (0-1)",
                                min=0, max=1, value=0.65, step=0.05),
                    sliderInput("o_surf_wr", "Opponent surface win rate (0-1)",
                                min=0, max=1, value=0.45, step=0.05),
                    sliderInput("o_1st_pct", "1st serve in % (0-1)",
                                min=0.3, max=0.9, value=0.58, step=0.05),
                    sliderInput("o_ace_rate", "Avg aces per match",
                                min=0, max=20, value=4, step=1),
                    sliderInput("o_tb_wr", "Tiebreak win rate (0-1)",
                                min=0, max=1, value=0.5, step=0.05),
                    sliderInput("o_fatigue", "Matches last 30 days",
                                min=0, max=15, value=3, step=1)
                ),
                box(width = 4, title = "Match Context", status = "success",
                    selectInput("match_surface", "Surface",
                                choices = c("Hard", "Clay", "Grass"), selected = "Hard"),
                    sliderInput("match_round", "Round",
                                min=1, max=8, value=4, step=1, ticks=FALSE),
                    p(em(style="color:#888; font-size:11px;",
                         "1=R128, 4=R16, 6=QF, 7=SF, 8=Final")),
                    sliderInput("match_level", "Tournament level",
                                min=1, max=5, value=3, step=1),
                    p(em(style="color:#888; font-size:11px;",
                         "1=Davis Cup, 3=Masters, 5=Grand Slam")),
                    sliderInput("h2h_rate", "H2H win rate (0-1)",
                                min=0, max=1, value=0.5, step=0.05),
                    br(),
                    actionButton("run_prediction", "Predict Match",
                                 class = "btn-primary btn-block btn-lg",
                                 icon = icon("play"))
                )
              ),
              fluidRow(
                box(width = 12, title = "Prediction Results", status = "primary",
                    fluidRow(
                      column(4, uiOutput("pred_lr_box")),
                      column(4, uiOutput("pred_rf_box")),
                      column(4, uiOutput("pred_xgb_box"))
                    ),
                    br(),
                    plotlyOutput("pred_gauge_plot", height = "200px")
                )
              )
      ),
      
      # ── Feature Analysis tab ──────────────────────────────────────────────
      tabItem(tabName = "features",
              fluidRow(
                box(width = 12, title = "Feature Importance Across Methods",
                    status = "primary", solidHeader = TRUE,
                    plotlyOutput("importance_heatmap", height = "500px"))
              ),
              fluidRow(
                box(width = 6, title = "Top Features by Method", status = "info",
                    selectInput("imp_model", "Select model:",
                                choices = c("Logistic Regression" = "lr",
                                            "Random Forest"       = "rf",
                                            "XGBoost"             = "xgb")),
                    plotlyOutput("single_imp_plot", height = "400px")),
                box(width = 6, title = "Feature Correlation", status = "info",
                    plotlyOutput("corr_heatmap", height = "400px"))
              )
      )
      
    ) # end tabItems
  ) # end dashboardBody
)

# =============================================================================
# SERVER
# =============================================================================

server <- function(input, output, session) {
  
  # ── Raw loaded data (full CSVs) ───────────────────────────────────────────
  raw_data <- reactiveValues(
    train    = NULL,
    val      = NULL,
    test     = NULL,
    features = NULL,
    importance_comparison = NULL
  )
  
  # ── Active sampled data (used by models) ─────────────────────────────────
  active_data <- reactiveValues(
    train = NULL,
    val   = NULL,
    test  = NULL
  )
  
  # ── Load from default paths ───────────────────────────────────────────────
  observeEvent(input$load_defaults, {
    tryCatch({
      raw_data$train <- read_csv("processed/train_data.csv",
                                 show_col_types = FALSE) %>%
        mutate(did_win = factor(did_win, levels = c("loss", "win")))
      raw_data$val   <- read_csv("processed/val_data.csv",
                                 show_col_types = FALSE) %>%
        mutate(did_win = factor(did_win, levels = c("loss", "win")))
      raw_data$test  <- read_csv("processed/test_data.csv",
                                 show_col_types = FALSE) %>%
        mutate(did_win = factor(did_win, levels = c("loss", "win")))
      raw_data$features <- readRDS("processed/feature_lists.rds")
      
      if (file.exists("models/importance_comparison.csv")) {
        raw_data$importance_comparison <- read_csv(
          "models/importance_comparison.csv", show_col_types = FALSE)
      }
      
      # Update slider maxes
      updateSliderInput(session, "sample_train",
                        max   = nrow(raw_data$train),
                        value = min(1000, nrow(raw_data$train)))
      updateSliderInput(session, "sample_val",
                        max   = nrow(raw_data$val),
                        value = min(500, nrow(raw_data$val)))
      updateSliderInput(session, "sample_test",
                        max   = nrow(raw_data$test),
                        value = min(500, nrow(raw_data$test)))
      
      # Default: use full data as active
      active_data$train <- raw_data$train
      active_data$val   <- raw_data$val
      active_data$test  <- raw_data$test
      
      showNotification("Data loaded successfully!", type = "message")
    }, error = function(e) {
      showNotification(paste("Error loading data:", e$message), type = "error")
    })
  })
  
  # ── Load from uploaded files ──────────────────────────────────────────────
  observeEvent(input$upload_train, {
    req(input$upload_train)
    raw_data$train <- read_csv(input$upload_train$datapath,
                               show_col_types = FALSE) %>%
      mutate(did_win = factor(did_win, levels = c("loss", "win")))
    updateSliderInput(session, "sample_train",
                      max   = nrow(raw_data$train),
                      value = min(1000, nrow(raw_data$train)))
    active_data$train <- raw_data$train
    showNotification("Train data uploaded!", type = "message")
  })
  
  observeEvent(input$upload_val, {
    req(input$upload_val)
    raw_data$val <- read_csv(input$upload_val$datapath,
                             show_col_types = FALSE) %>%
      mutate(did_win = factor(did_win, levels = c("loss", "win")))
    updateSliderInput(session, "sample_val",
                      max   = nrow(raw_data$val),
                      value = min(500, nrow(raw_data$val)))
    active_data$val <- raw_data$val
    showNotification("Validation data uploaded!", type = "message")
  })
  
  observeEvent(input$upload_test, {
    req(input$upload_test)
    raw_data$test <- read_csv(input$upload_test$datapath,
                              show_col_types = FALSE) %>%
      mutate(did_win = factor(did_win, levels = c("loss", "win")))
    updateSliderInput(session, "sample_test",
                      max   = nrow(raw_data$test),
                      value = min(500, nrow(raw_data$test)))
    active_data$test <- raw_data$test
    showNotification("Test data uploaded!", type = "message")
  })
  
  observeEvent(input$upload_features, {
    req(input$upload_features)
    raw_data$features <- readRDS(input$upload_features$datapath)
    showNotification("Feature lists uploaded!", type = "message")
  })
  
  # ── Apply sampling ────────────────────────────────────────────────────────
  observeEvent(input$apply_sampling, {
    req(raw_data$train, raw_data$val, raw_data$test)
    set.seed(12)

    sample_split <- function(df, n, stratify) {
      n <- min(n, nrow(df))
      if (stratify && "did_win" %in% colnames(df)) {
        n_each <- floor(n / 2)
        wins   <- df %>% filter(did_win == "win")  %>%
          slice_sample(n = min(n_each, nrow(.)))
        losses <- df %>% filter(did_win == "loss") %>%
          slice_sample(n = min(n_each, nrow(.)))
        bind_rows(wins, losses)
      } else {
        slice_sample(df, n = n)
      }
    }
    
    active_data$train <- sample_split(raw_data$train,
                                      input$sample_train,
                                      input$sample_stratify)
    active_data$val   <- sample_split(raw_data$val,
                                      input$sample_val,
                                      input$sample_stratify)
    active_data$test  <- sample_split(raw_data$test,
                                      input$sample_test,
                                      input$sample_stratify)
    
    showNotification(
      paste0("Sampling applied — Train: ", nrow(active_data$train),
             " | Val: ", nrow(active_data$val),
             " | Test: ", nrow(active_data$test)),
      type = "message"
    )
  })
  
  # ── Data loading status ───────────────────────────────────────────────────
  output$load_status <- renderUI({
    items <- list()
    status_icon <- function(ok) {
      if (ok) icon("check-circle", style = "color:green")
      else     icon("times-circle", style = "color:red")
    }
    div(
      p(status_icon(!is.null(raw_data$train)),  " Train data"),
      p(status_icon(!is.null(raw_data$val)),    " Validation data"),
      p(status_icon(!is.null(raw_data$test)),   " Test data"),
      p(status_icon(!is.null(raw_data$features))," Feature lists")
    )
  })
  
  # ── Slider label helpers ──────────────────────────────────────────────────
  output$train_size_ui <- renderUI({
    n <- if (!is.null(raw_data$train)) nrow(raw_data$train) else "not loaded"
    em(style="color:#888; font-size:11px;", paste("Total available:", n))
  })
  output$val_size_ui <- renderUI({
    n <- if (!is.null(raw_data$val)) nrow(raw_data$val) else "not loaded"
    em(style="color:#888; font-size:11px;", paste("Total available:", n))
  })
  output$test_size_ui <- renderUI({
    n <- if (!is.null(raw_data$test)) nrow(raw_data$test) else "not loaded"
    em(style="color:#888; font-size:11px;", paste("Total available:", n))
  })
  
  output$raw_sizes_table <- renderTable({
    tibble(
      Split = c("Train", "Validation", "Test"),
      Rows  = c(
        if (!is.null(raw_data$train)) nrow(raw_data$train) else NA,
        if (!is.null(raw_data$val))   nrow(raw_data$val)   else NA,
        if (!is.null(raw_data$test))  nrow(raw_data$test)  else NA
      )
    )
  }, striped = TRUE)
  
  output$sample_sizes_table <- renderTable({
    tibble(
      Split = c("Train", "Validation", "Test"),
      `Active rows` = c(
        if (!is.null(active_data$train)) nrow(active_data$train) else NA,
        if (!is.null(active_data$val))   nrow(active_data$val)   else NA,
        if (!is.null(active_data$test))  nrow(active_data$test)  else NA
      )
    )
  }, striped = TRUE)
  
  output$sampling_note <- renderUI({
    req(active_data$train)
    if (input$sample_stratify) {
      em(style="color:#27ae60; font-size:11px;",
         icon("check"), " Stratified sampling active (50/50 win/loss)")
    } else {
      em(style="color:#888; font-size:11px;", "Random sampling (no stratification)")
    }
  })
  
  # ── Download active sample ────────────────────────────────────────────────
  output$download_sample <- downloadHandler(
    filename = function() {
      paste0("sample_", input$explore_split, "_",
             format(Sys.time(), "%Y%m%d_%H%M%S"), ".csv")
    },
    content = function(file) {
      d <- switch(input$explore_split,
                  train = active_data$train,
                  val   = active_data$val,
                  test  = active_data$test)
      req(d)
      write_csv(d, file)
    }
  )
  
  # ── Data Exploration ──────────────────────────────────────────────────────
  explore_data <- reactive({
    d <- switch(input$explore_split,
                train = active_data$train,
                val   = active_data$val,
                test  = active_data$test)
    req(d)
    if (input$explore_filter_outcome != "all") {
      d <- d %>% filter(did_win == input$explore_filter_outcome)
    }
    d
  })
  
  # Update feature selector when data loads
  observe({
    req(active_data$val)
    num_cols <- active_data$val %>%
      select(where(is.numeric)) %>% colnames()
    updateSelectInput(session, "explore_feature", choices = num_cols,
                      selected = num_cols[1])
  })
  
  output$explore_density <- renderPlotly({
    req(explore_data(), input$explore_feature)
    d <- switch(input$explore_split,
                train = active_data$train,
                val   = active_data$val,
                test  = active_data$test)
    req(d, input$explore_feature %in% colnames(d))
    
    wins  <- d %>% filter(did_win == "win")  %>% pull(input$explore_feature)
    losses<- d %>% filter(did_win == "loss") %>% pull(input$explore_feature)
    
    plot_ly() %>%
      add_trace(x = wins,   type = "histogram", name = "Win",
                marker = list(color = "rgba(70,130,180,0.6)"),
                histnorm = "probability density") %>%
      add_trace(x = losses, type = "histogram", name = "Loss",
                marker = list(color = "rgba(220,50,50,0.6)"),
                histnorm = "probability density") %>%
      layout(barmode = "overlay",
             xaxis = list(title = input$explore_feature),
             yaxis = list(title = "Density"),
             title = paste("Distribution of", input$explore_feature))
  })
  
  output$explore_balance <- renderPlotly({
    req(explore_data())
    counts <- explore_data() %>%
      count(did_win) %>%
      mutate(pct = round(n / sum(n) * 100, 1))
    
    plot_ly(counts, x = ~did_win, y = ~n, type = "bar",
            text = ~paste0(pct, "%"),
            textposition = "outside",
            marker = list(color = c("tomato", "steelblue"))) %>%
      layout(xaxis = list(title = "Outcome"),
             yaxis = list(title = "Count"),
             title = "Outcome Balance in Active Sample")
  })
  
  output$explore_table <- renderDT({
    req(explore_data())
    explore_data() %>%
      select(did_win, everything()) %>%
      datatable(
        options = list(
          pageLength = 15,
          scrollX = TRUE,
          dom = "lfrtip"
        ),
        rownames = FALSE,
        filter = "top"
      ) %>%
      formatStyle("did_win",
                  backgroundColor = styleEqual(c("win","loss"),
                                               c("rgba(70,130,180,0.15)",
                                                 "rgba(220,50,50,0.15)")))
  })
  
  # ── Reactive model stores ─────────────────────────────────────────────────
  lr_result  <- reactiveVal(NULL)
  rf_result  <- reactiveVal(NULL)
  xgb_result <- reactiveVal(NULL)
  
  # ── Overview metrics ──────────────────────────────────────────────────────
  output$n_train <- renderText({
    req(active_data$train)
    format(nrow(active_data$train), big.mark = ",")
  })
  output$n_val <- renderText({
    req(active_data$val)
    format(nrow(active_data$val), big.mark = ",")
  })
  output$n_features <- renderText({
    req(raw_data$features)
    length(raw_data$features$all)
  })
  output$rank_baseline <- renderText({
    req(active_data$val)
    acc <- active_data$val %>%
      mutate(pred = if_else(rank_diff > 0, "win", "loss")) %>%
      summarise(acc = mean(pred == did_win)) %>% pull(acc)
    paste0(round(acc * 100, 1), "%")
  })
  
  output$model_summary_table <- renderTable({
    tibble(
      Model = c("Logistic Regression", "Random Forest", "XGBoost"),
      Family = c("Parametric / Linear",
                 "Non-parametric / Ensemble",
                 "Non-parametric / Boosting"),
      `Key Parameter` = c(
        paste0("α=", BEST_PARAMS$lr$alpha),
        paste0("mtry=", BEST_PARAMS$rf$mtry, ", ntree=", BEST_PARAMS$rf$ntree),
        paste0("eta=", BEST_PARAMS$xgb$eta, ", depth=", BEST_PARAMS$xgb$max_depth)
      )
    )
  }, striped = TRUE, hover = TRUE)
  
  output$partition_summary <- renderTable({
    req(raw_data$features)
    fl <- raw_data$features
    tibble(
      Partition = c("A — Baseline", "B — Full", "Lasso selected"),
      Features  = c(length(fl$main), length(fl$all), length(fl$lasso))
    )
  }, striped = TRUE, hover = TRUE)
  
  # ── Model Comparison ──────────────────────────────────────────────────────
  comparison_results <- eventReactive(input$run_comparison, {
    req(active_data$val, active_data$test, raw_data$features)
    split_data <- if (input$comparison_split == "val") {
      active_data$val
    } else {
      active_data$test
    }
    # Load saved models matching the selected partition
    part <- input$comparison_partition
    lr_m  <- tryCatch(readRDS(paste0("models/lr_partition_", part, ".rds")),  error=function(e) NULL)
    rf_m  <- tryCatch(readRDS(paste0("models/rf_partition_", part, ".rds")),  error=function(e) NULL)
    xgb_m <- tryCatch(xgb.load(paste0("models/xgb_partition_", part, ".model")), error=function(e) NULL)

    # Extract features from model to handle old/new feature list mismatch
    model_features <- if (!is.null(lr_m)) {
      setdiff(rownames(coef(lr_m)), "(Intercept)")
    } else if (!is.null(rf_m)) {
      rownames(rf_m$importance)
    } else {
      if (part == "A") raw_data$features$main else raw_data$features$all
    }

    X <- prepare_matrix(split_data, model_features)

    show_modal_spinner(spin = "fading-circle", text = "Running models...")
    prob_lr <- tryCatch(predict(lr_m, X, type="response")[,1], error=function(e) NULL)
    prob_rf <- tryCatch(
      predict(rf_m,
              split_data %>% select(all_of(intersect(model_features, colnames(split_data)))) %>%
                mutate(across(everything(), as.numeric)),
              type = "prob")[, "win"],
      error = function(e) NULL)
    prob_xgb <- tryCatch(predict(xgb_m, xgb.DMatrix(data=X)), error=function(e) NULL)
    remove_modal_spinner()
    
    list(
      lr  = if (!is.null(prob_lr))  evaluate_model(prob_lr,  split_data$did_win) else NULL,
      rf  = if (!is.null(prob_rf))  evaluate_model(prob_rf,  split_data$did_win) else NULL,
      xgb = if (!is.null(prob_xgb)) evaluate_model(prob_xgb, split_data$did_win) else NULL,
      probs  = list(lr=prob_lr, rf=prob_rf, xgb=prob_xgb),
      actual = split_data$did_win
    )
  })
  
  output$comparison_table <- renderDT({
    req(comparison_results())
    r <- comparison_results()
    rows <- list()
    if (!is.null(r$lr))  rows[["Logistic Regression"]] <- r$lr
    if (!is.null(r$rf))  rows[["Random Forest"]]       <- r$rf
    if (!is.null(r$xgb)) rows[["XGBoost"]]             <- r$xgb
    map_dfr(names(rows), function(nm) {
      m <- rows[[nm]]
      tibble(Model=nm, Accuracy=m$accuracy, Precision=m$precision,
             Recall=m$recall, F1=m$f1, AUC=m$auc)
    }) %>%
      datatable(options=list(dom="t", pageLength=10), rownames=FALSE) %>%
      formatStyle("AUC",
                  background=styleColorBar(range(0.7, 0.9), "lightblue"),
                  backgroundSize="100% 90%", backgroundRepeat="no-repeat",
                  backgroundPosition="center")
  })
  
  output$roc_plot <- renderPlotly({
    req(comparison_results())
    r <- comparison_results()
    p <- plot_ly()
    colors   <- c(lr="steelblue", rf="forestgreen", xgb="darkorange")
    names_m  <- c(lr="LR", rf="RF", xgb="XGB")
    for (nm in c("lr","rf","xgb")) {
      if (!is.null(r$probs[[nm]])) {
        roc_obj <- roc(as.numeric(r$actual=="win"), r$probs[[nm]], quiet=TRUE)
        p <- p %>% add_trace(
          x=1-roc_obj$specificities, y=roc_obj$sensitivities,
          type="scatter", mode="lines",
          name=paste0(names_m[nm], " AUC=", round(auc(roc_obj),3)),
          line=list(color=colors[nm], width=2))
      }
    }
    p %>%
      add_trace(x=c(0,1), y=c(0,1), type="scatter", mode="lines",
                line=list(dash="dash", color="grey"),
                name="Random", showlegend=FALSE) %>%
      layout(xaxis=list(title="FPR"), yaxis=list(title="TPR"),
             title="ROC Curves")
  })
  
  output$accuracy_bar <- renderPlotly({
    req(comparison_results())
    r <- comparison_results()
    models<-c(); accs<-c(); aucs<-c()
    for (nm in c("lr","rf","xgb")) {
      if (!is.null(r[[nm]])) {
        models <- c(models, c(lr="LR",rf="RF",xgb="XGB")[nm])
        accs   <- c(accs,   r[[nm]]$accuracy)
        aucs   <- c(aucs,   r[[nm]]$auc)
      }
    }
    plot_ly() %>%
      add_trace(x=models, y=accs, type="bar", name="Accuracy",
                marker=list(color="steelblue")) %>%
      add_trace(x=models, y=aucs, type="bar", name="AUC",
                marker=list(color="darkorange")) %>%
      layout(barmode="group",
             yaxis=list(range=c(0.6,0.9), title="Score"),
             title="Accuracy and AUC by Model")
  })
  
  # ── LR — manual fit ───────────────────────────────────────────────────────
  observeEvent(input$fit_lr, {
    req(active_data$train, active_data$val, raw_data$features)
    features <- raw_data$features$all
    X_train  <- prepare_matrix(active_data$train, features)
    X_val    <- prepare_matrix(active_data$val,   features)
    y_train  <- active_data$train$did_win
    y_val    <- active_data$val$did_win

    show_modal_spinner(spin = "fading-circle", text = "Fitting LR...")
    set.seed(12)
    cv_fit <- cv.glmnet(X_train, y_train, family="binomial",
                        alpha=input$lr_alpha, nfolds=input$lr_nfolds)
    fit    <- glmnet(X_train, y_train, family="binomial",
                     alpha=input$lr_alpha, lambda=cv_fit$lambda.min)
    prob    <- predict(fit, X_val, type="response")[,1]
    metrics <- evaluate_model(prob, y_val, input$lr_threshold)
    coefs   <- coef(fit) %>% as.matrix() %>% as.data.frame() %>%
      rownames_to_column("feature") %>% rename(coef=s0) %>%
      filter(feature != "(Intercept)", coef != 0) %>%
      arrange(desc(abs(coef)))
    lr_result(list(metrics=metrics, coefs=coefs, prob=prob,
                   lambda=cv_fit$lambda.min, cv_fit=cv_fit))
    remove_modal_spinner()
  })
  
  observeEvent(input$reset_lr, {
    updateSliderInput(session,  "lr_alpha",     value=BEST_PARAMS$lr$alpha)
    updateSliderInput(session,  "lr_threshold", value=0.5)
    updateNumericInput(session, "lr_nfolds",    value=5)
  })
  
  output$lr_accuracy <- renderValueBox({
    r <- lr_result()
    val <- if (!is.null(r)) paste0(round(r$metrics$accuracy*100,1),"%") else "—"
    valueBox(val, "Accuracy", icon=icon("check"), color="yellow")
  })
  output$lr_auc <- renderValueBox({
    r <- lr_result()
    val <- if (!is.null(r)) r$metrics$auc else "—"
    valueBox(val, "AUC", icon=icon("chart-area"), color="blue")
  })
  output$lr_f1 <- renderValueBox({
    r <- lr_result()
    val <- if (!is.null(r)) r$metrics$f1 else "—"
    valueBox(val, "F1 Score", icon=icon("balance-scale"), color="green")
  })
  output$lr_lambda <- renderValueBox({
    r <- lr_result()
    val <- if (!is.null(r)) round(r$lambda,5) else "—"
    valueBox(val, "Best Lambda", icon=icon("sliders-h"), color="red")
  })
  
  output$lr_coef_plot <- renderPlotly({
    r <- lr_result()
    if (is.null(r) || nrow(r$coefs)==0) return(NULL)
    df <- r$coefs %>% slice_head(n=20) %>%
      mutate(direction=if_else(coef>0,"Positive","Negative"))
    plot_ly(df, x=~coef, y=~reorder(feature,abs(coef)),
            type="bar", orientation="h",
            color=~direction,
            colors=c("Positive"="steelblue","Negative"="tomato")) %>%
      layout(title="Top 20 Coefficients",
             xaxis=list(title="Coefficient"), yaxis=list(title=""))
  })
  output$lr_roc <- renderPlotly({
    r <- lr_result(); req(r)
    ro <- r$metrics$roc
    plot_ly(x=~(1-ro$specificities), y=~ro$sensitivities,
            type="scatter", mode="lines",
            line=list(color="steelblue",width=2),
            name=paste0("AUC=",r$metrics$auc)) %>%
      add_trace(x=c(0,1), y=c(0,1), mode="lines",
                line=list(dash="dash",color="grey"), name="Random") %>%
      layout(xaxis=list(title="FPR"), yaxis=list(title="TPR"),
             title="ROC — Logistic Regression")
  })
  output$lr_lambda_path <- renderPlotly({
    r <- lr_result(); req(r)
    cv <- r$cv_fit
    df <- tibble(log_lambda=log(cv$lambda), cvm=cv$cvm,
                 cvup=cv$cvup, cvlo=cv$cvlo)
    plot_ly(df, x=~log_lambda) %>%
      add_ribbons(ymin=~cvlo, ymax=~cvup,
                  fillcolor="rgba(70,130,180,0.2)",
                  line=list(color="transparent"), name="CV band") %>%
      add_trace(y=~cvm, type="scatter", mode="lines+markers",
                line=list(color="steelblue"), name="CV error") %>%
      add_segments(x=log(cv$lambda.min), xend=log(cv$lambda.min),
                   y=min(df$cvlo), yend=max(df$cvup),
                   line=list(dash="dash",color="red"), name="lambda.min") %>%
      layout(xaxis=list(title="log(Lambda)"),
             yaxis=list(title="CV Error"), title="Lambda Selection Path")
  })
  
  # ── RF — manual fit ───────────────────────────────────────────────────────
  observeEvent(input$reset_rf, {
    updateSliderInput(session, "rf_ntree",     value=BEST_PARAMS$rf$ntree)
    updateSliderInput(session, "rf_mtry",      value=BEST_PARAMS$rf$mtry)
    updateSliderInput(session, "rf_nodesize",  value=BEST_PARAMS$rf$nodesize)
    updateSliderInput(session, "rf_threshold", value=0.5)
  })
  
  observeEvent(input$fit_rf, {
    req(active_data$train, active_data$val, raw_data$features)
    features <- raw_data$features$all
    show_modal_spinner(spin = "fading-circle", text = "Fitting Random Forest...")
    set.seed(12)
    rf_fit <- randomForest(
      x        = active_data$train %>%
        select(all_of(intersect(features, colnames(active_data$train)))) %>%
        mutate(across(everything(), as.numeric)),
      y        = active_data$train$did_win,
      ntree    = input$rf_ntree, mtry=input$rf_mtry,
      nodesize = input$rf_nodesize, importance=TRUE)
    prob <- predict(rf_fit,
                    active_data$val %>%
                      select(all_of(intersect(features, colnames(active_data$val)))) %>%
                      mutate(across(everything(), as.numeric)),
                    type="prob")[,"win"]
    metrics <- evaluate_model(prob, active_data$val$did_win, input$rf_threshold)
    imp_df  <- importance(rf_fit, type=1) %>% as.data.frame() %>%
      rownames_to_column("feature") %>%
      rename(importance=MeanDecreaseAccuracy) %>%
      arrange(desc(importance))
    rf_result(list(metrics=metrics, imp=imp_df, prob=prob, model=rf_fit))
    remove_modal_spinner()
  })
  
  output$rf_accuracy   <- renderValueBox({
    r <- rf_result()
    val <- if (!is.null(r)) paste0(round(r$metrics$accuracy*100,1),"%") else "—"
    valueBox(val,"Accuracy",icon=icon("check"),color="green")
  })
  output$rf_auc        <- renderValueBox({
    r <- rf_result()
    val <- if (!is.null(r)) r$metrics$auc else "—"
    valueBox(val,"AUC",icon=icon("chart-area"),color="blue")
  })
  output$rf_f1         <- renderValueBox({
    r <- rf_result()
    val <- if (!is.null(r)) r$metrics$f1 else "—"
    valueBox(val,"F1 Score",icon=icon("balance-scale"),color="yellow")
  })
  output$rf_ntree_used <- renderValueBox({
    valueBox(input$rf_ntree,"Trees used",icon=icon("tree"),color="red")
  })
  output$rf_imp_plot <- renderPlotly({
    r <- rf_result(); if (is.null(r)) return(NULL)
    df <- r$imp %>% slice_head(n=20)
    plot_ly(df, x=~importance, y=~reorder(feature,importance),
            type="bar", orientation="h",
            marker=list(color="forestgreen")) %>%
      layout(title="Top 20 Feature Importances",
             xaxis=list(title="Mean Decrease Accuracy"), yaxis=list(title=""))
  })
  output$rf_roc <- renderPlotly({
    r <- rf_result(); req(r)
    ro <- r$metrics$roc
    plot_ly(x=~(1-ro$specificities), y=~ro$sensitivities,
            type="scatter", mode="lines",
            line=list(color="forestgreen",width=2),
            name=paste0("AUC=",r$metrics$auc)) %>%
      add_trace(x=c(0,1), y=c(0,1), mode="lines",
                line=list(dash="dash",color="grey"), name="Random") %>%
      layout(xaxis=list(title="FPR"), yaxis=list(title="TPR"),
             title="ROC — Random Forest")
  })
  output$rf_oob_plot <- renderPlotly({
    r <- rf_result(); req(r)
    df <- tibble(ntree=seq_len(nrow(r$model$err.rate)),
                 oob_error=r$model$err.rate[,"OOB"])
    plot_ly(df, x=~ntree, y=~oob_error, type="scatter", mode="lines",
            line=list(color="forestgreen",width=1.5)) %>%
      layout(xaxis=list(title="Number of Trees"),
             yaxis=list(title="OOB Error"), title="OOB Error Convergence")
  })
  
  # ── XGBoost — manual fit ──────────────────────────────────────────────────
  observeEvent(input$fit_xgb, {
    req(active_data$train, active_data$val, raw_data$features)
    features <- raw_data$features$all
    X_train  <- prepare_matrix(active_data$train, features)
    X_val    <- prepare_matrix(active_data$val,   features)
    y_train  <- as.integer(active_data$train$did_win == "win")
    y_val_n  <- as.integer(active_data$val$did_win   == "win")
    dtrain   <- xgb.DMatrix(data=X_train, label=y_train)
    dval     <- xgb.DMatrix(data=X_val,   label=y_val_n)

    show_modal_spinner(spin = "fading-circle", text = "Fitting XGBoost...")
    set.seed(12)
    xgb_fit <- xgb.train(
      params = list(objective="binary:logistic", eval_metric="logloss",
                    eta=input$xgb_eta, max_depth=input$xgb_depth,
                    min_child_weight=input$xgb_mcw,
                    subsample=BEST_PARAMS$xgb$subsample,
                    colsample_bytree=BEST_PARAMS$xgb$colsample_bytree),
      data=dtrain, nrounds=input$xgb_nrounds,
      evals=list(train=dtrain, val=dval),
      callbacks=list(xgb.cb.evaluation.log(),
                     xgb.cb.early.stop(stopping_rounds=20)),
      verbose=0)
    prob    <- predict(xgb_fit, dval)
    metrics <- evaluate_model(prob, active_data$val$did_win, input$xgb_threshold)
    imp_df  <- xgb.importance(model=xgb_fit) %>% as_tibble()

    eval_log <- tryCatch(
      as.data.frame(attr(xgb_fit, "evaluation_log")),
      error = function(e) NULL)
    val_col <- grep("^val", colnames(eval_log), value = TRUE)[1]
    best_iter <- if (!is.null(val_col)) which.min(eval_log[[val_col]])
                 else nrow(eval_log)

    xgb_result(list(metrics=metrics, imp=imp_df, prob=prob,
                    model=xgb_fit, eval_log=eval_log,
                    best_iter=best_iter))
    remove_modal_spinner()
  })
  
  observeEvent(input$reset_xgb, {
    updateSliderInput(session, "xgb_eta",       value=BEST_PARAMS$xgb$eta)
    updateSliderInput(session, "xgb_depth",     value=BEST_PARAMS$xgb$max_depth)
    updateSliderInput(session, "xgb_mcw",       value=BEST_PARAMS$xgb$min_child_weight)
    updateSliderInput(session, "xgb_nrounds",   value=BEST_PARAMS$xgb$nrounds)
    updateSliderInput(session, "xgb_threshold", value=0.5)
  })
  
  output$xgb_accuracy <- renderValueBox({
    r <- xgb_result()
    val <- if (!is.null(r)) paste0(round(r$metrics$accuracy*100,1),"%") else "—"
    valueBox(val,"Accuracy",icon=icon("check"),color="red")
  })
  output$xgb_auc <- renderValueBox({
    r <- xgb_result()
    val <- if (!is.null(r)) r$metrics$auc else "—"
    valueBox(val,"AUC",icon=icon("chart-area"),color="blue")
  })
  output$xgb_f1 <- renderValueBox({
    r <- xgb_result()
    val <- if (!is.null(r)) r$metrics$f1 else "—"
    valueBox(val,"F1 Score",icon=icon("balance-scale"),color="green")
  })
  output$xgb_best_rounds <- renderValueBox({
    r <- xgb_result()
    val <- if (!is.null(r)) r$best_iter else input$xgb_nrounds
    valueBox(val,"Best rounds",icon=icon("stopwatch"),color="yellow")
  })
  output$xgb_imp_plot <- renderPlotly({
    r <- xgb_result(); if (is.null(r)) return(NULL)
    df <- r$imp %>% slice_head(n=20)
    plot_ly(df, x=~Gain, y=~reorder(Feature,Gain),
            type="bar", orientation="h",
            marker=list(color="darkorange")) %>%
      layout(title="Top 20 Feature Importances (Gain)",
             xaxis=list(title="Gain"), yaxis=list(title=""))
  })
  output$xgb_roc <- renderPlotly({
    r <- xgb_result(); req(r)
    ro <- r$metrics$roc
    plot_ly(x=~(1-ro$specificities), y=~ro$sensitivities,
            type="scatter", mode="lines",
            line=list(color="darkorange",width=2),
            name=paste0("AUC=",r$metrics$auc)) %>%
      add_trace(x=c(0,1), y=c(0,1), mode="lines",
                line=list(dash="dash",color="grey"), name="Random") %>%
      layout(xaxis=list(title="FPR"), yaxis=list(title="TPR"),
             title="ROC — XGBoost")
  })
  output$xgb_loss_plot <- renderPlotly({
    r <- xgb_result(); req(r, r$eval_log)
    log_df    <- r$eval_log
    train_col <- grep("^train", colnames(log_df), value = TRUE)[1]
    val_col   <- grep("^val",   colnames(log_df), value = TRUE)[1]
    req(train_col, val_col)
    iters <- if ("iter" %in% colnames(log_df)) log_df$iter else seq_len(nrow(log_df))
    plot_ly() %>%
      add_trace(x=iters, y=log_df[[train_col]], type="scatter", mode="lines",
                name="Train loss", line=list(color="darkorange")) %>%
      add_trace(x=iters, y=log_df[[val_col]], type="scatter", mode="lines",
                name="Val loss", line=list(color="red",dash="dash")) %>%
      add_segments(x=r$best_iter, xend=r$best_iter,
                   y=min(log_df[[val_col]])*0.95,
                   yend=max(log_df[[train_col]])*1.05,
                   line=list(dash="dot",color="grey"), name="Best iter") %>%
      layout(xaxis=list(title="Round"), yaxis=list(title="Log Loss"),
             title="Training vs Validation Loss")
  })
  
  # ── Live Prediction ───────────────────────────────────────────────────────
  observeEvent(input$run_prediction, {
    req(raw_data$features)
    
    regions <- c("north_america","south_america","central_america",
                  "europe","russia_centralasia","oceania",
                  "asia","africa","middleeast")
    p_reg <- setNames(as.integer(regions == input$p_region),
                      paste0("player_", regions))
    o_reg <- setNames(as.integer(regions == input$o_region),
                      paste0("opponent_", regions))

    new_match <- as_tibble(c(
      list(
        rank_diff=input$p_rank-input$o_rank,
        rank_ratio=input$p_rank/max(input$o_rank,1),
        rank_points_diff=input$p_rank_pts-input$o_rank_pts,
        player_rank=input$p_rank, opponent_rank=input$o_rank,
        player_rank_points=input$p_rank_pts, opponent_rank_points=input$o_rank_pts,
        player_age=input$p_age, opponent_age=input$o_age,
        age_diff=input$p_age-input$o_age,
        player_ht=input$p_ht, opponent_ht=input$o_ht,
        ht_diff=input$p_ht-input$o_ht,
        surface_hard=as.integer(input$match_surface=="Hard"),
        surface_clay=as.integer(input$match_surface=="Clay"),
        surface_grass=as.integer(input$match_surface=="Grass"),
        tourney_level_ord=input$match_level, round_ord=input$match_round,
        player_form_last5=input$p_form, opponent_form_last5=input$o_form,
        diff_form_last5=input$p_form-input$o_form,
        diff_form_last10=input$p_form-input$o_form,
        player_surface_win_rate=input$p_surf_wr,
        opponent_surface_win_rate=input$o_surf_wr,
        diff_surface_win_rate=input$p_surf_wr-input$o_surf_wr,
        player_avg_aces=input$p_ace_rate, opponent_avg_aces=input$o_ace_rate,
        diff_avg_aces=input$p_ace_rate-input$o_ace_rate,
        player_hold_pct=input$p_hold, opponent_hold_pct=input$o_hold,
        diff_hold_pct=input$p_hold-input$o_hold,
        player_1stserve_pct=input$p_1st_pct,
        diff_1stserve_pct=input$p_1st_pct-input$o_1st_pct,
        player_tiebreak_wr=input$p_tb_wr, opponent_tiebreak_wr=input$o_tb_wr,
        diff_tiebreak_win_rate=input$p_tb_wr-input$o_tb_wr,
        player_fatigue=input$p_fatigue, opponent_fatigue=input$o_fatigue,
        diff_matches_last_30d=input$p_fatigue-input$o_fatigue,
        player_h2h_win_rate=input$h2h_rate,
        diff_h2h_win_rate=input$h2h_rate-0.5,
        year=2024, month=6
      ),
      as.list(p_reg),
      as.list(o_reg)
    ))
    
    lr_m  <- tryCatch(readRDS("models/lr_partition_B.rds"),      error=function(e) NULL)
    rf_m  <- tryCatch(readRDS("models/rf_partition_B.rds"),      error=function(e) NULL)
    xgb_m <- tryCatch(xgb.load("models/xgb_partition_B.model"), error=function(e) NULL)

    # Extract features from model to handle old/new feature list mismatch
    model_features <- if (!is.null(lr_m)) {
      setdiff(rownames(coef(lr_m)), "(Intercept)")
    } else if (!is.null(rf_m)) {
      rownames(rf_m$importance)
    } else {
      raw_data$features$all
    }

    avail    <- intersect(model_features, colnames(new_match))
    X_new    <- new_match %>% select(all_of(avail)) %>%
      mutate(across(everything(), as.numeric)) %>% as.matrix()
    missing_cols <- setdiff(model_features, avail)
    if (length(missing_cols) > 0) {
      extra <- matrix(0, nrow=1, ncol=length(missing_cols),
                      dimnames=list(NULL, missing_cols))
      X_new <- cbind(X_new, extra)[, model_features, drop=FALSE]
    }

    prob_lr  <- tryCatch(predict(lr_m, X_new, type="response")[,1], error=function(e) NA)
    prob_rf  <- tryCatch(predict(rf_m, as.data.frame(X_new), type="prob")[,"win"], error=function(e) NA)
    prob_xgb <- tryCatch(predict(xgb_m, xgb.DMatrix(data=X_new)), error=function(e) NA)
    
    session$userData$pred_probs <- list(lr=prob_lr, rf=prob_rf, xgb=prob_xgb)
    
    make_pred_box <- function(p, model_name) {
      if (is.na(p)) return(div("Model not available"))
      color <- if (p>0.5) "#27ae60" else "#e74c3c"
      label <- if (p>0.5) "WIN" else "LOSS"
      div(style=paste0("text-align:center; padding:20px; background:",color,
                       "; color:white; border-radius:10px;"),
          h3(model_name), h1(paste0(round(p*100,1),"%")), h3(label),
          p(paste0("Confidence: ", round(abs(p-0.5)*200,0), "%")))
    }
    
    output$pred_lr_box  <- renderUI(make_pred_box(prob_lr,  "Logistic Regression"))
    output$pred_rf_box  <- renderUI(make_pred_box(prob_rf,  "Random Forest"))
    output$pred_xgb_box <- renderUI(make_pred_box(prob_xgb, "XGBoost"))
    
    output$pred_gauge_plot <- renderPlotly({
      probs <- c(lr=prob_lr, rf=prob_rf, xgb=prob_xgb)
      probs <- probs[!is.na(probs)]
      if (length(probs)==0) return(NULL)
      avg <- mean(probs)
      plot_ly(type="indicator", mode="gauge+number+delta",
              value=round(avg*100,1),
              title=list(text="Ensemble Average P(win)"),
              delta=list(reference=50),
              gauge=list(
                axis=list(range=list(0,100)),
                bar=list(color=if(avg>0.5)"#27ae60" else "#e74c3c"),
                steps=list(
                  list(range=c(0,33),  color="rgba(231,76,60,0.2)"),
                  list(range=c(33,67), color="rgba(241,196,15,0.2)"),
                  list(range=c(67,100),color="rgba(39,174,96,0.2)")),
                threshold=list(line=list(color="black",width=4),
                               thickness=0.75, value=50))) %>%
        layout(margin=list(t=60))
    })
  })
  
  # ── Feature Analysis ──────────────────────────────────────────────────────
  output$importance_heatmap <- renderPlotly({
    req(raw_data$importance_comparison)
    ic <- raw_data$importance_comparison %>%
      filter(avg_importance > 0.05) %>%
      arrange(avg_importance)
    methods <- c("Logistic Regression", "Random Forest", "XGBoost")
    z_mat <- as.matrix(ic[, c("imp_lr", "imp_rf", "imp_xgb")])
    plot_ly(x=methods, y=ic$feature, z=z_mat, type="heatmap",
            colorscale=list(c(0,"white"),c(1,"steelblue"))) %>%
      layout(title="Feature Importance Heatmap",
             xaxis=list(title=""),
             yaxis=list(title="", categoryorder="array",
                        categoryarray=ic$feature))
  })
  
  output$single_imp_plot <- renderPlotly({
    req(raw_data$importance_comparison)
    ic  <- raw_data$importance_comparison
    col <- switch(input$imp_model, lr="imp_lr", rf="imp_rf", xgb="imp_xgb")
    df  <- ic %>% select(feature, importance=all_of(col)) %>%
      arrange(importance) %>% slice_tail(n=15) %>%
      mutate(feature=factor(feature, levels=feature))
    plot_ly(df, x=~importance, y=~feature,
            type="bar", orientation="h",
            marker=list(color=switch(input$imp_model,
                                     lr="steelblue", rf="forestgreen", xgb="darkorange"))) %>%
      layout(title=paste("Top 15 —",
                         switch(input$imp_model, lr="LR", rf="RF", xgb="XGB")),
             xaxis=list(title="Normalised Importance"), yaxis=list(title=""))
  })
  
  output$corr_heatmap <- renderPlotly({
    req(active_data$val, raw_data$features)
    features <- intersect(raw_data$features$all, colnames(active_data$val))
    num_data <- active_data$val %>%
      select(all_of(features)) %>%
      mutate(across(everything(), as.numeric)) %>%
      select(where(~ sd(., na.rm=TRUE) > 0))
    req(ncol(num_data) >= 2)
    cor_mat <- cor(num_data, use="pairwise.complete.obs")
    vars  <- apply(cor_mat, 1, function(x) sum(abs(x) > 0.3))
    n_show <- min(20, length(vars))
    top_n <- names(sort(vars, decreasing=TRUE))[seq_len(n_show)]
    top_n <- top_n[top_n %in% rownames(cor_mat)]
    req(length(top_n) >= 2)
    cor_sub <- cor_mat[top_n, top_n]
    plot_ly(x=top_n, y=top_n, z=cor_sub, type="heatmap",
            colorscale=list(c(0,"tomato"),c(0.5,"white"),c(1,"steelblue")),
            zmin=-1, zmax=1) %>%
      layout(title="Feature Correlation (top 20)",
             xaxis=list(tickangle=45), yaxis=list(title=""))
  })
  
}

shinyApp(ui=ui, server=server)

# =============================================================================
# REPRODUCIBILITY — renv
# =============================================================================
# To lock package versions for reproducibility:
#
# 1. Install renv:      install.packages("renv")
# 2. Initialise:        renv::init()
# 3. Snapshot versions: renv::snapshot()
#    This creates renv.lock with exact versions of all packages
#
# 4. To restore on another machine:
#    renv::restore()
#
# Key package versions used in this project:
#   shiny          >= 1.7.5
#   shinydashboard >= 0.7.2
#   shinyWidgets   >= 0.7.6
#   glmnet         >= 4.1.7
#   randomForest   >= 4.7.1
#   xgboost        >= 1.7.5
#   pROC           >= 1.18.0
#   plotly         >= 4.10.2
#   DT             >= 0.28
#   tidyverse      >= 2.0.0
# =============================================================================

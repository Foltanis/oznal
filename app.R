# =============================================================================
# ATP Match Outcome Prediction — Shiny Application
# =============================================================================
# Run with: shiny::runApp("app.R")
# Requires: renv.lock for reproducibility (see bottom of file)
# =============================================================================

# ── Library versions locked via renv ─────────────────────────────────────────
# To restore exact environment: renv::restore()
library(shiny)
library(shinydashboard)
library(shinyWidgets)
library(tidyverse)
library(glmnet)
library(randomForest)
library(xgboost)
library(pROC)
library(caret)
library(DT)
library(plotly)

# ── Load saved models and data ───────────────────────────────────────────────
# These are saved from the modelling notebook
# Adjust paths if needed

load_app_data <- function() {
  tryCatch({
    list(
      lr_model    = readRDS("models/lr_partition_B.rds"),
      rf_model    = readRDS("models/rf_partition_B.rds"),
      xgb_model   = xgb.load("models/xgb_partition_B.model"),
      val_data    = read_csv("processed/val_data.csv", show_col_types = FALSE) %>%
        mutate(did_win = factor(did_win, levels = c("loss", "win"))),
      train_data  = read_csv("processed/train_data.csv", show_col_types = FALSE) %>%
        mutate(did_win = factor(did_win, levels = c("loss", "win"))),
      test_data   = read_csv("processed/test_data.csv", show_col_types = FALSE) %>%
        mutate(did_win = factor(did_win, levels = c("loss", "win"))),
      feature_lists = readRDS("processed/feature_lists.rds"),
      importance_comparison = read_csv("models/importance_comparison.csv",
                                        show_col_types = FALSE)
    )
  }, error = function(e) {
    showNotification(paste("Error loading data:", e$message), type = "error")
    NULL
  })
}

# ── Best tuned parameters (from tuning notebook) ─────────────────────────────
BEST_PARAMS <- list(
  lr  = list(alpha = 0.1, lambda_auto = TRUE),
  rf  = list(ntree = 500, mtry = 20, nodesize = 1),
  xgb = list(eta = 0.05, max_depth = 6,
              min_child_weight = 10, nrounds = 500,
              subsample = 0.8, colsample_bytree = 0.8)
)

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

# =============================================================================
# UI
# =============================================================================

ui <- dashboardPage(
  skin = "blue",

  dashboardHeader(
    title = span(
      icon("tennis-ball", lib = "font-awesome"),
      "ATP Match Predictor"
    ),
    titleWidth = 280
  ),

  dashboardSidebar(
    width = 280,
    sidebarMenu(
      id = "tabs",
      menuItem("Overview",        tabName = "overview",    icon = icon("home")),
      menuItem("Model Comparison",tabName = "comparison",  icon = icon("chart-bar")),
      menuItem("Logistic Regression", tabName = "lr",      icon = icon("project-diagram")),
      menuItem("Random Forest",   tabName = "rf",          icon = icon("tree")),
      menuItem("XGBoost",         tabName = "xgb",         icon = icon("bolt")),
      menuItem("Live Prediction", tabName = "predict",     icon = icon("play")),
      menuItem("Feature Analysis",tabName = "features",    icon = icon("search"))
    ),
    hr(),
    div(style = "padding: 10px 15px; color: #aaa; font-size: 11px;",
        strong("Dataset"),
        br(), "ATP Main Tour 2015–2024",
        br(), br(),
        strong("Split"),
        br(), "Train: 2015–2021",
        br(), "Val:   2022",
        br(), "Test:  2023"
    )
  ),

  dashboardBody(
    tags$head(
      tags$style(HTML("
        .content-wrapper { background-color: #f4f6f9; }
        .box { border-radius: 8px; }
        .metric-box { text-align: center; padding: 15px; }
        .metric-value { font-size: 32px; font-weight: bold; color: #3c8dbc; }
        .metric-label { font-size: 13px; color: #666; margin-top: 4px; }
        .param-section { background: #f9f9f9; padding: 12px;
                         border-radius: 6px; margin-bottom: 10px; }
        .best-badge { background: #27ae60; color: white; padding: 2px 8px;
                      border-radius: 10px; font-size: 11px; }
      "))
    ),

    tabItems(

      # ── Overview tab ───────────────────────────────────────────────────────
      tabItem(tabName = "overview",
        fluidRow(
          box(width = 12, title = "Project Overview", status = "primary",
              solidHeader = TRUE,
              p("This application demonstrates ATP match outcome prediction
                using three machine learning models trained on 10 years of
                ATP tour data (2015–2024). The models predict whether a
                given player will win a match based on pre-match features
                including ranking, recent form, serve statistics, and H2H record."),
              p(strong("Hypothesis:"), " Pre-match player attributes and
                engineered form/serve features can predict ATP match outcomes
                significantly above the naive rank-based baseline."),
              hr(),
              fluidRow(
                column(3, div(class = "metric-box",
                  div(class = "metric-value", textOutput("n_train")),
                  div(class = "metric-label", "Training matches"))),
                column(3, div(class = "metric-box",
                  div(class = "metric-value", textOutput("n_val")),
                  div(class = "metric-label", "Validation matches"))),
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

      # ── Model Comparison tab ───────────────────────────────────────────────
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

      # ── LR tab ────────────────────────────────────────────────────────────
      tabItem(tabName = "lr",
        fluidRow(
          box(width = 4, title = "Logistic Regression Parameters",
              status = "warning", solidHeader = TRUE,
              div(class = "param-section",
                p(strong("Regularization")),
                sliderInput("lr_alpha", "Alpha (0=Ridge, 1=Lasso)",
                            min = 0, max = 1, value = BEST_PARAMS$lr$alpha,
                            step = 0.05),
                p(em(style="color:#888; font-size:11px;",
                     "Best from tuning: α=", BEST_PARAMS$lr$alpha)),
                sliderInput("lr_threshold", "Decision threshold",
                            min = 0.3, max = 0.7,
                            value = 0.5, step = 0.01),
                numericInput("lr_nfolds", "CV folds for lambda",
                             value = 5, min = 3, max = 10)
              ),
              actionButton("fit_lr", "Fit Model",
                           class = "btn-warning btn-block",
                           icon = icon("cogs")),
              br(), br(),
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
          box(width = 6, title = "Lambda Path",  status = "warning",
              plotlyOutput("lr_lambda_path", height = "350px"))
        )
      ),

      # ── RF tab ────────────────────────────────────────────────────────────
      tabItem(tabName = "rf",
        fluidRow(
          box(width = 4, title = "Random Forest Parameters",
              status = "success", solidHeader = TRUE,
              div(class = "param-section",
                p(strong("Tree Parameters")),
                sliderInput("rf_ntree", "Number of trees",
                            min = 100, max = 700,
                            value = BEST_PARAMS$rf$ntree, step = 50),
                p(em(style="color:#888; font-size:11px;",
                     "Best: ntree=", BEST_PARAMS$rf$ntree)),
                sliderInput("rf_mtry", "mtry (features per split)",
                            min = 2, max = 43,
                            value = BEST_PARAMS$rf$mtry, step = 1),
                p(em(style="color:#888; font-size:11px;",
                     "Best: mtry=", BEST_PARAMS$rf$mtry,
                     " | Default sqrt(43)≈6")),
                sliderInput("rf_nodesize", "Min node size",
                            min = 1, max = 50,
                            value = BEST_PARAMS$rf$nodesize, step = 1),
                sliderInput("rf_threshold", "Decision threshold",
                            min = 0.3, max = 0.7,
                            value = 0.5, step = 0.01)
              ),
              actionButton("fit_rf", "Fit Model",
                           class = "btn-success btn-block",
                           icon = icon("cogs")),
              br(), br(),
              actionButton("reset_rf", "Reset to Best Parameters",
                           class = "btn-default btn-block"),
              br(),
              div(style = "color: #888; font-size: 11px;",
                  icon("info-circle"),
                  " RF retraining takes ~30 seconds")
          ),
          box(width = 8, title = "RF Results", status = "success",
              fluidRow(
                valueBoxOutput("rf_accuracy", width = 3),
                valueBoxOutput("rf_auc",      width = 3),
                valueBoxOutput("rf_f1",       width = 3),
                valueBoxOutput("rf_ntree_used", width = 3)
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

      # ── XGBoost tab ───────────────────────────────────────────────────────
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
                            min = 2, max = 10,
                            value = BEST_PARAMS$xgb$max_depth, step = 1),
                p(em(style="color:#888; font-size:11px;",
                     "Best: depth=", BEST_PARAMS$xgb$max_depth)),
                sliderInput("xgb_mcw", "Min child weight",
                            min = 1, max = 50,
                            value = BEST_PARAMS$xgb$min_child_weight,
                            step = 1),
                sliderInput("xgb_nrounds", "Max rounds (early stopping)",
                            min = 100, max = 1000,
                            value = BEST_PARAMS$xgb$nrounds, step = 50),
                sliderInput("xgb_threshold", "Decision threshold",
                            min = 0.3, max = 0.7,
                            value = 0.5, step = 0.01)
              ),
              actionButton("fit_xgb", "Fit Model",
                           class = "btn-danger btn-block",
                           icon = icon("cogs")),
              br(), br(),
              actionButton("reset_xgb", "Reset to Best Parameters",
                           class = "btn-default btn-block")
          ),
          box(width = 8, title = "XGBoost Results", status = "danger",
              fluidRow(
                valueBoxOutput("xgb_accuracy",     width = 3),
                valueBoxOutput("xgb_auc",          width = 3),
                valueBoxOutput("xgb_f1",           width = 3),
                valueBoxOutput("xgb_best_rounds",  width = 3)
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
          box(width = 4, title = "Player (Your prediction target)",
              status = "info",
              numericInput("p_rank",       "Player rank",          value = 50),
              numericInput("p_rank_pts",   "Player rank points",   value = 1000),
              numericInput("p_age",        "Player age",           value = 25),
              numericInput("p_ht",         "Player height (cm)",   value = 185),
              sliderInput("p_form",   "Recent form (last 5 matches, 0-1)",
                          min=0, max=1, value=0.6, step=0.1),
              sliderInput("p_hold",   "Serve hold % (0-1)",
                          min=0, max=1, value=0.7, step=0.05),
              sliderInput("p_surf_wr","Surface win rate (0-1)",
                          min=0, max=1, value=0.55, step=0.05)
          ),
          box(width = 4, title = "Opponent", status = "warning",
              numericInput("o_rank",       "Opponent rank",          value = 80),
              numericInput("o_rank_pts",   "Opponent rank points",   value = 700),
              numericInput("o_age",        "Opponent age",           value = 27),
              numericInput("o_ht",         "Opponent height (cm)",   value = 183),
              sliderInput("o_form",   "Opponent form (last 5, 0-1)",
                          min=0, max=1, value=0.4, step=0.1),
              sliderInput("o_hold",   "Opponent hold % (0-1)",
                          min=0, max=1, value=0.65, step=0.05),
              sliderInput("o_surf_wr","Opponent surface win rate (0-1)",
                          min=0, max=1, value=0.45, step=0.05)
          ),
          box(width = 4, title = "Match Context", status = "success",
              selectInput("match_surface", "Surface",
                          choices = c("Hard", "Clay", "Grass"),
                          selected = "Hard"),
              sliderInput("match_round", "Round",
                          min=1, max=8, value=4, step=1,
                          ticks = FALSE),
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

  # ── Load data on startup ──────────────────────────────────────────────────
  app_data <- reactive({ load_app_data() })

  # ── Reactive model stores ─────────────────────────────────────────────────
  lr_result  <- reactiveVal(NULL)
  rf_result  <- reactiveVal(NULL)
  xgb_result <- reactiveVal(NULL)

  # ── Overview metrics ──────────────────────────────────────────────────────
  output$n_train <- renderText({
    req(app_data())
    format(nrow(app_data()$train_data) / 2, big.mark = ",")
  })
  output$n_val <- renderText({
    req(app_data())
    format(nrow(app_data()$val_data) / 2, big.mark = ",")
  })
  output$n_features <- renderText({
    req(app_data())
    length(app_data()$feature_lists$all)
  })
  output$rank_baseline <- renderText({
    req(app_data())
    acc <- app_data()$val_data %>%
      mutate(pred = if_else(rank_diff > 0, "win", "loss")) %>%
      summarise(acc = mean(pred == did_win)) %>%
      pull(acc)
    paste0(round(acc * 100, 1), "%")
  })

  output$model_summary_table <- renderTable({
    tibble(
      Model = c("Logistic Regression", "Random Forest", "XGBoost"),
      Family = c("Parametric / Linear",
                 "Non-parametric / Ensemble",
                 "Non-parametric / Boosting"),
      `Key Parameter` = c(
        paste0("α=", BEST_PARAMS$lr$alpha, " (elastic net)"),
        paste0("mtry=", BEST_PARAMS$rf$mtry,
               ", ntree=", BEST_PARAMS$rf$ntree),
        paste0("eta=", BEST_PARAMS$xgb$eta,
               ", depth=", BEST_PARAMS$xgb$max_depth)
      )
    )
  }, striped = TRUE, hover = TRUE)

  output$partition_summary <- renderTable({
    req(app_data())
    fl <- app_data()$feature_lists
    tibble(
      Partition = c("A — Baseline pre-match",
                    "B — Full feature set",
                    "Lasso selected"),
      Features  = c(length(fl$main),
                    length(fl$all),
                    length(fl$lasso))
    )
  }, striped = TRUE, hover = TRUE)

  # ── Model Comparison ──────────────────────────────────────────────────────
  comparison_results <- eventReactive(input$run_comparison, {
    req(app_data())
    d   <- app_data()
    split_data <- if (input$comparison_split == "val") d$val_data else d$test_data
    features   <- if (input$comparison_partition == "A") {
      d$feature_lists$main
    } else {
      d$feature_lists$all
    }

    X <- prepare_matrix(split_data, features)

    withProgress(message = "Running models...", value = 0, {
      # LR
      incProgress(0.33, detail = "Logistic Regression")
      prob_lr <- tryCatch(
        predict(d$lr_model, X, type = "response")[, 1],
        error = function(e) NULL
      )

      # RF
      incProgress(0.33, detail = "Random Forest")
      prob_rf <- tryCatch(
        predict(d$rf_model,
                split_data %>% select(all_of(intersect(features, colnames(split_data)))) %>%
                  mutate(across(everything(), as.numeric)),
                type = "prob")[, "win"],
        error = function(e) NULL
      )

      # XGB
      incProgress(0.34, detail = "XGBoost")
      dmat <- xgb.DMatrix(data = X)
      prob_xgb <- tryCatch(
        predict(d$xgb_model, dmat),
        error = function(e) NULL
      )
    })

    list(
      lr  = if (!is.null(prob_lr))  evaluate_model(prob_lr,  split_data$did_win) else NULL,
      rf  = if (!is.null(prob_rf))  evaluate_model(prob_rf,  split_data$did_win) else NULL,
      xgb = if (!is.null(prob_xgb)) evaluate_model(prob_xgb, split_data$did_win) else NULL,
      probs = list(lr = prob_lr, rf = prob_rf, xgb = prob_xgb),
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
      datatable(options = list(dom = "t", pageLength = 10),
                rownames = FALSE) %>%
      formatStyle("AUC",
        background = styleColorBar(range(0.7, 0.9), "lightblue"),
        backgroundSize = "100% 90%",
        backgroundRepeat = "no-repeat",
        backgroundPosition = "center")
  })

  output$roc_plot <- renderPlotly({
    req(comparison_results())
    r <- comparison_results()
    p <- plot_ly()
    colors <- c(lr = "steelblue", rf = "forestgreen", xgb = "darkorange")
    names_map <- c(lr = "LR", rf = "RF", xgb = "XGB")
    for (nm in c("lr", "rf", "xgb")) {
      if (!is.null(r$probs[[nm]])) {
        roc_obj <- roc(as.numeric(r$actual == "win"),
                       r$probs[[nm]], quiet = TRUE)
        p <- p %>% add_trace(
          x = 1 - roc_obj$specificities,
          y = roc_obj$sensitivities,
          type = "scatter", mode = "lines",
          name = paste0(names_map[nm], " AUC=",
                        round(auc(roc_obj), 3)),
          line = list(color = colors[nm], width = 2)
        )
      }
    }
    p %>%
      add_trace(x = c(0,1), y = c(0,1), type = "scatter", mode = "lines",
                line = list(dash = "dash", color = "grey"),
                name = "Random", showlegend = FALSE) %>%
      layout(xaxis = list(title = "False Positive Rate"),
             yaxis = list(title = "True Positive Rate"),
             title = "ROC Curves")
  })

  output$accuracy_bar <- renderPlotly({
    req(comparison_results())
    r <- comparison_results()
    models <- c(); accs <- c(); aucs <- c()
    for (nm in c("lr", "rf", "xgb")) {
      if (!is.null(r[[nm]])) {
        label <- c(lr="LR", rf="RF", xgb="XGB")[nm]
        models <- c(models, label)
        accs   <- c(accs,   r[[nm]]$accuracy)
        aucs   <- c(aucs,   r[[nm]]$auc)
      }
    }
    plot_ly() %>%
      add_trace(x = models, y = accs, type = "bar", name = "Accuracy",
                marker = list(color = "steelblue")) %>%
      add_trace(x = models, y = aucs, type = "bar", name = "AUC",
                marker = list(color = "darkorange")) %>%
      layout(barmode = "group",
             yaxis = list(range = c(0.6, 0.9), title = "Score"),
             title = "Accuracy and AUC by Model")
  })

  # ── LR Model ─────────────────────────────────────────────────────────────
  observeEvent(input$reset_lr, {
    updateSliderInput(session, "lr_alpha",     value = BEST_PARAMS$lr$alpha)
    updateSliderInput(session, "lr_threshold", value = 0.5)
    updateNumericInput(session, "lr_nfolds",   value = 5)
  })

  observeEvent(input$fit_lr, {
    req(app_data())
    d <- app_data()
    features <- d$feature_lists$all
    X_train <- prepare_matrix(d$train_data, features)
    X_val   <- prepare_matrix(d$val_data,   features)
    y_train <- d$train_data$did_win
    y_val   <- d$val_data$did_win

    withProgress(message = "Fitting Logistic Regression...", value = 0.3, {
      set.seed(12)
      cv_fit <- cv.glmnet(X_train, y_train, family = "binomial",
                          alpha = input$lr_alpha,
                          nfolds = input$lr_nfolds)
      incProgress(0.4)
      fit <- glmnet(X_train, y_train, family = "binomial",
                    alpha = input$lr_alpha, lambda = cv_fit$lambda.min)
      incProgress(0.2)
      prob  <- predict(fit, X_val, type = "response")[, 1]
      metrics <- evaluate_model(prob, y_val, input$lr_threshold)

      coefs <- coef(fit) %>% as.matrix() %>% as.data.frame() %>%
        rownames_to_column("feature") %>% rename(coef = s0) %>%
        filter(feature != "(Intercept)", coef != 0) %>%
        arrange(desc(abs(coef)))

      lr_result(list(metrics = metrics, coefs = coefs,
                     prob = prob, lambda = cv_fit$lambda.min,
                     cv_fit = cv_fit))
    })
  })

  output$lr_accuracy <- renderValueBox({
    r <- lr_result()
    val <- if (!is.null(r)) paste0(round(r$metrics$accuracy*100, 1), "%") else "—"
    valueBox(val, "Accuracy", icon = icon("check"), color = "yellow")
  })
  output$lr_auc <- renderValueBox({
    r <- lr_result()
    val <- if (!is.null(r)) r$metrics$auc else "—"
    valueBox(val, "AUC", icon = icon("chart-area"), color = "blue")
  })
  output$lr_f1 <- renderValueBox({
    r <- lr_result()
    val <- if (!is.null(r)) r$metrics$f1 else "—"
    valueBox(val, "F1 Score", icon = icon("balance-scale"), color = "green")
  })
  output$lr_lambda <- renderValueBox({
    r <- lr_result()
    val <- if (!is.null(r)) round(r$lambda, 5) else "—"
    valueBox(val, "Best Lambda", icon = icon("sliders-h"), color = "red")
  })

  output$lr_coef_plot <- renderPlotly({
    r <- lr_result()
    if (is.null(r) || nrow(r$coefs) == 0) return(NULL)
    df <- r$coefs %>% slice_head(n = 20) %>%
      mutate(direction = if_else(coef > 0, "Positive", "Negative"))
    plot_ly(df, x = ~coef, y = ~reorder(feature, abs(coef)),
            type = "bar", orientation = "h",
            color = ~direction,
            colors = c("Positive" = "steelblue", "Negative" = "tomato")) %>%
      layout(title = "Top 20 Coefficients",
             xaxis = list(title = "Coefficient"),
             yaxis = list(title = ""))
  })

  output$lr_roc <- renderPlotly({
    r <- lr_result()
    req(r)
    roc_obj <- r$metrics$roc
    plot_ly(x = ~(1 - roc_obj$specificities),
            y = ~roc_obj$sensitivities,
            type = "scatter", mode = "lines",
            line = list(color = "steelblue", width = 2),
            name = paste0("AUC=", r$metrics$auc)) %>%
      add_trace(x = c(0,1), y = c(0,1), mode = "lines",
                line = list(dash = "dash", color = "grey"),
                name = "Random") %>%
      layout(xaxis = list(title = "FPR"), yaxis = list(title = "TPR"),
             title = "ROC Curve — Logistic Regression")
  })

  output$lr_lambda_path <- renderPlotly({
    r <- lr_result()
    req(r)
    cv <- r$cv_fit
    df <- tibble(
      log_lambda = log(cv$lambda),
      cvm        = cv$cvm,
      cvup       = cv$cvup,
      cvlo       = cv$cvlo
    )
    plot_ly(df, x = ~log_lambda) %>%
      add_ribbons(ymin = ~cvlo, ymax = ~cvup,
                  fillcolor = "rgba(70,130,180,0.2)",
                  line = list(color = "transparent"),
                  name = "CV band") %>%
      add_trace(y = ~cvm, type = "scatter", mode = "lines+markers",
                line = list(color = "steelblue"), name = "CV error") %>%
      add_segments(x = log(cv$lambda.min), xend = log(cv$lambda.min),
                   y = min(df$cvlo), yend = max(df$cvup),
                   line = list(dash = "dash", color = "red"),
                   name = "lambda.min") %>%
      layout(xaxis = list(title = "log(Lambda)"),
             yaxis = list(title = "CV Error"),
             title = "Lambda Selection Path")
  })

  # ── RF Model ──────────────────────────────────────────────────────────────
  observeEvent(input$reset_rf, {
    updateSliderInput(session, "rf_ntree",     value = BEST_PARAMS$rf$ntree)
    updateSliderInput(session, "rf_mtry",      value = BEST_PARAMS$rf$mtry)
    updateSliderInput(session, "rf_nodesize",  value = BEST_PARAMS$rf$nodesize)
    updateSliderInput(session, "rf_threshold", value = 0.5)
  })

  observeEvent(input$fit_rf, {
    req(app_data())
    d <- app_data()
    features <- d$feature_lists$all

    withProgress(message = "Fitting Random Forest (this takes ~30s)...",
                 value = 0.1, {
      set.seed(12)
      rf_fit <- randomForest(
        x          = d$train_data %>% select(all_of(intersect(features, colnames(d$train_data)))) %>%
                       mutate(across(everything(), as.numeric)),
        y          = d$train_data$did_win,
        ntree      = input$rf_ntree,
        mtry       = input$rf_mtry,
        nodesize   = input$rf_nodesize,
        importance = TRUE
      )
      incProgress(0.7)
      prob <- predict(rf_fit,
        d$val_data %>% select(all_of(intersect(features, colnames(d$val_data)))) %>%
          mutate(across(everything(), as.numeric)),
        type = "prob")[, "win"]
      metrics <- evaluate_model(prob, d$val_data$did_win, input$rf_threshold)

      imp_df <- importance(rf_fit, type = 1) %>%
        as.data.frame() %>% rownames_to_column("feature") %>%
        rename(importance = MeanDecreaseAccuracy) %>%
        arrange(desc(importance))

      rf_result(list(metrics = metrics, imp = imp_df,
                     prob = prob, model = rf_fit))
    })
  })

  output$rf_accuracy   <- renderValueBox({
    r <- rf_result()
    val <- if (!is.null(r)) paste0(round(r$metrics$accuracy*100,1),"%") else "—"
    valueBox(val, "Accuracy", icon=icon("check"), color="green")
  })
  output$rf_auc        <- renderValueBox({
    r <- rf_result()
    val <- if (!is.null(r)) r$metrics$auc else "—"
    valueBox(val, "AUC", icon=icon("chart-area"), color="blue")
  })
  output$rf_f1         <- renderValueBox({
    r <- rf_result()
    val <- if (!is.null(r)) r$metrics$f1 else "—"
    valueBox(val, "F1 Score", icon=icon("balance-scale"), color="yellow")
  })
  output$rf_ntree_used <- renderValueBox({
    valueBox(input$rf_ntree, "Trees used",
             icon=icon("tree"), color="red")
  })

  output$rf_imp_plot <- renderPlotly({
    r <- rf_result()
    if (is.null(r)) return(NULL)
    df <- r$imp %>% slice_head(n = 20)
    plot_ly(df, x = ~importance, y = ~reorder(feature, importance),
            type = "bar", orientation = "h",
            marker = list(color = "forestgreen")) %>%
      layout(title = "Top 20 Feature Importances (Mean Decrease Accuracy)",
             xaxis = list(title = "Importance"),
             yaxis = list(title = ""))
  })

  output$rf_roc <- renderPlotly({
    r <- rf_result()
    req(r)
    roc_obj <- r$metrics$roc
    plot_ly(x = ~(1-roc_obj$specificities), y = ~roc_obj$sensitivities,
            type="scatter", mode="lines",
            line=list(color="forestgreen", width=2),
            name=paste0("AUC=", r$metrics$auc)) %>%
      add_trace(x=c(0,1), y=c(0,1), mode="lines",
                line=list(dash="dash", color="grey"), name="Random") %>%
      layout(xaxis=list(title="FPR"), yaxis=list(title="TPR"),
             title="ROC Curve — Random Forest")
  })

  output$rf_oob_plot <- renderPlotly({
    r <- rf_result()
    req(r)
    df <- tibble(
      ntree     = seq_len(nrow(r$model$err.rate)),
      oob_error = r$model$err.rate[, "OOB"]
    )
    plot_ly(df, x = ~ntree, y = ~oob_error, type="scatter", mode="lines",
            line=list(color="forestgreen", width=1.5)) %>%
      layout(xaxis=list(title="Number of Trees"),
             yaxis=list(title="OOB Error Rate"),
             title="OOB Error Convergence")
  })

  # ── XGBoost Model ─────────────────────────────────────────────────────────
  observeEvent(input$reset_xgb, {
    updateSliderInput(session, "xgb_eta",    value = BEST_PARAMS$xgb$eta)
    updateSliderInput(session, "xgb_depth",  value = BEST_PARAMS$xgb$max_depth)
    updateSliderInput(session, "xgb_mcw",    value = BEST_PARAMS$xgb$min_child_weight)
    updateSliderInput(session, "xgb_nrounds",value = BEST_PARAMS$xgb$nrounds)
    updateSliderInput(session, "xgb_threshold", value = 0.5)
  })

  observeEvent(input$fit_xgb, {
    req(app_data())
    d <- app_data()
    features  <- d$feature_lists$all
    X_train   <- prepare_matrix(d$train_data, features)
    X_val     <- prepare_matrix(d$val_data,   features)
    y_train   <- as.integer(d$train_data$did_win == "win")
    y_val_num <- as.integer(d$val_data$did_win   == "win")

    dtrain <- xgb.DMatrix(data = X_train, label = y_train)
    dval   <- xgb.DMatrix(data = X_val,   label = y_val_num)

    withProgress(message = "Fitting XGBoost...", value = 0.2, {
      set.seed(12)
      xgb_log <- list()
      xgb_fit <- xgb.train(
        params = list(
          objective        = "binary:logistic",
          eval_metric      = "logloss",
          eta              = input$xgb_eta,
          max_depth        = input$xgb_depth,
          min_child_weight = input$xgb_mcw,
          subsample        = 0.8,
          colsample_bytree = 0.8
        ),
        data                  = dtrain,
        nrounds               = input$xgb_nrounds,
        watchlist             = list(train = dtrain, val = dval),
        early_stopping_rounds = 20,
        verbose               = 0,
        callbacks             = list(cb.evaluation.log())
      )
      incProgress(0.6)
      prob    <- predict(xgb_fit, dval)
      metrics <- evaluate_model(prob, d$val_data$did_win, input$xgb_threshold)
      imp_df  <- xgb.importance(model = xgb_fit) %>% as_tibble()

      xgb_result(list(metrics = metrics, imp = imp_df,
                      prob = prob, model = xgb_fit,
                      eval_log = xgb_fit$evaluation_log,
                      best_iter = xgb_fit$best_iteration))
    })
  })

  output$xgb_accuracy    <- renderValueBox({
    r <- xgb_result()
    val <- if (!is.null(r)) paste0(round(r$metrics$accuracy*100,1),"%") else "—"
    valueBox(val, "Accuracy", icon=icon("check"), color="red")
  })
  output$xgb_auc         <- renderValueBox({
    r <- xgb_result()
    val <- if (!is.null(r)) r$metrics$auc else "—"
    valueBox(val, "AUC", icon=icon("chart-area"), color="blue")
  })
  output$xgb_f1          <- renderValueBox({
    r <- xgb_result()
    val <- if (!is.null(r)) r$metrics$f1 else "—"
    valueBox(val, "F1 Score", icon=icon("balance-scale"), color="green")
  })
  output$xgb_best_rounds <- renderValueBox({
    r <- xgb_result()
    val <- if (!is.null(r)) r$best_iter else input$xgb_nrounds
    valueBox(val, "Best rounds", icon=icon("stopwatch"), color="yellow")
  })

  output$xgb_imp_plot <- renderPlotly({
    r <- xgb_result()
    if (is.null(r)) return(NULL)
    df <- r$imp %>% slice_head(n = 20)
    plot_ly(df, x = ~Gain, y = ~reorder(Feature, Gain),
            type="bar", orientation="h",
            marker=list(color="darkorange")) %>%
      layout(title="Top 20 Feature Importances (Gain)",
             xaxis=list(title="Gain"), yaxis=list(title=""))
  })

  output$xgb_roc <- renderPlotly({
    r <- xgb_result()
    req(r)
    roc_obj <- r$metrics$roc
    plot_ly(x=~(1-roc_obj$specificities), y=~roc_obj$sensitivities,
            type="scatter", mode="lines",
            line=list(color="darkorange", width=2),
            name=paste0("AUC=", r$metrics$auc)) %>%
      add_trace(x=c(0,1), y=c(0,1), mode="lines",
                line=list(dash="dash", color="grey"), name="Random") %>%
      layout(xaxis=list(title="FPR"), yaxis=list(title="TPR"),
             title="ROC Curve — XGBoost")
  })

  output$xgb_loss_plot <- renderPlotly({
    r <- xgb_result()
    req(r, r$eval_log)
    log <- r$eval_log
    plot_ly(log, x = ~iter) %>%
      add_trace(y = ~train_logloss, type="scatter", mode="lines",
                name="Train loss", line=list(color="darkorange")) %>%
      add_trace(y = ~val_logloss, type="scatter", mode="lines",
                name="Val loss", line=list(color="red", dash="dash")) %>%
      add_segments(x=r$best_iter, xend=r$best_iter,
                   y=min(log$val_logloss)*0.95,
                   yend=max(log$train_logloss)*1.05,
                   line=list(dash="dot", color="grey"),
                   name="Best iteration") %>%
      layout(xaxis=list(title="Round"),
             yaxis=list(title="Log Loss"),
             title="Training vs Validation Loss")
  })

  # ── Live Prediction ───────────────────────────────────────────────────────
  observeEvent(input$run_prediction, {
    req(app_data())
    d <- app_data()

    # Build feature vector from inputs
    new_match <- tibble(
      rank_diff             = input$p_rank    - input$o_rank,
      rank_ratio            = input$p_rank    / max(input$o_rank, 1),
      rank_points_diff      = input$p_rank_pts - input$o_rank_pts,
      player_rank           = input$p_rank,
      opponent_rank         = input$o_rank,
      player_rank_points    = input$p_rank_pts,
      opponent_rank_points  = input$o_rank_pts,
      player_age            = input$p_age,
      opponent_age          = input$o_age,
      age_diff              = input$p_age  - input$o_age,
      player_ht             = input$p_ht,
      opponent_ht           = input$o_ht,
      ht_diff               = input$p_ht   - input$o_ht,
      surface_hard          = as.integer(input$match_surface == "Hard"),
      surface_clay          = as.integer(input$match_surface == "Clay"),
      surface_grass         = as.integer(input$match_surface == "Grass"),
      tourney_level_ord     = input$match_level,
      round_ord             = input$match_round,
      player_form_last5     = input$p_form,
      opponent_form_last5   = input$o_form,
      diff_form_last5       = input$p_form    - input$o_form,
      diff_form_last10      = input$p_form    - input$o_form,
      player_surface_win_rate   = input$p_surf_wr,
      opponent_surface_win_rate = input$o_surf_wr,
      diff_surface_win_rate     = input$p_surf_wr - input$o_surf_wr,
      player_hold_pct       = input$p_hold,
      opponent_hold_pct     = input$o_hold,
      diff_hold_pct         = input$p_hold   - input$o_hold,
      diff_h2h_win_rate     = input$h2h_rate - 0.5,
      player_h2h_win_rate   = input$h2h_rate,
      # fill remaining with neutral values
      diff_avg_aces         = 0, diff_avg_df = 0,
      diff_1stserve_pct     = 0, player_1stserve_pct = 0.6,
      diff_tiebreak_win_rate = 0, player_tiebreak_wr = 0.5,
      opponent_tiebreak_wr  = 0.5,
      player_fatigue        = 3, opponent_fatigue = 3,
      diff_matches_last_30d = 0,
      year = 2023, month = 6
    )

    features <- d$feature_lists$all
    avail    <- intersect(features, colnames(new_match))
    X_new    <- new_match %>% select(all_of(avail)) %>%
      mutate(across(everything(), as.numeric)) %>% as.matrix()

    # Add missing columns as 0
    missing_cols <- setdiff(features, avail)
    if (length(missing_cols) > 0) {
      extra <- matrix(0, nrow=1, ncol=length(missing_cols),
                      dimnames=list(NULL, missing_cols))
      X_new <- cbind(X_new, extra)[, features, drop=FALSE]
    }

    prob_lr  <- tryCatch(predict(d$lr_model, X_new, type="response")[,1],
                          error=function(e) NA)
    prob_rf  <- tryCatch(predict(d$rf_model,
                                  as.data.frame(X_new), type="prob")[,"win"],
                          error=function(e) NA)
    dmat_new <- xgb.DMatrix(data = X_new)
    prob_xgb <- tryCatch(predict(d$xgb_model, dmat_new),
                          error=function(e) NA)

    # Store for rendering
    session$userData$pred_probs <- list(lr=prob_lr, rf=prob_rf, xgb=prob_xgb)

    output$pred_lr_box <- renderUI({
      p <- prob_lr
      if (is.na(p)) return(div("Model not available"))
      color  <- if (p > 0.5) "#27ae60" else "#e74c3c"
      label  <- if (p > 0.5) "WIN" else "LOSS"
      div(style=paste0("text-align:center; padding:20px; background:", color,
                        "; color:white; border-radius:10px;"),
          h3("Logistic Regression"),
          h1(paste0(round(p*100,1), "%")),
          h3(label),
          p(paste0("Confidence: ", round(abs(p-0.5)*200, 0), "%"))
      )
    })

    output$pred_rf_box <- renderUI({
      p <- prob_rf
      if (is.na(p)) return(div("Model not available"))
      color <- if (p > 0.5) "#27ae60" else "#e74c3c"
      label <- if (p > 0.5) "WIN" else "LOSS"
      div(style=paste0("text-align:center; padding:20px; background:", color,
                        "; color:white; border-radius:10px;"),
          h3("Random Forest"),
          h1(paste0(round(p*100,1), "%")),
          h3(label),
          p(paste0("Confidence: ", round(abs(p-0.5)*200, 0), "%"))
      )
    })

    output$pred_xgb_box <- renderUI({
      p <- prob_xgb
      if (is.na(p)) return(div("Model not available"))
      color <- if (p > 0.5) "#27ae60" else "#e74c3c"
      label <- if (p > 0.5) "WIN" else "LOSS"
      div(style=paste0("text-align:center; padding:20px; background:", color,
                        "; color:white; border-radius:10px;"),
          h3("XGBoost"),
          h1(paste0(round(p*100,1), "%")),
          h3(label),
          p(paste0("Confidence: ", round(abs(p-0.5)*200, 0), "%"))
      )
    })

    output$pred_gauge_plot <- renderPlotly({
      probs <- c(lr=prob_lr, rf=prob_rf, xgb=prob_xgb)
      probs <- probs[!is.na(probs)]
      if (length(probs) == 0) return(NULL)
      avg <- mean(probs)

      plot_ly(
        type = "indicator", mode = "gauge+number+delta",
        value = round(avg * 100, 1),
        title = list(text = "Ensemble Average P(win)"),
        delta = list(reference = 50),
        gauge = list(
          axis = list(range = list(0, 100)),
          bar  = list(color = if (avg > 0.5) "#27ae60" else "#e74c3c"),
          steps = list(
            list(range=c(0,33),  color="rgba(231,76,60,0.2)"),
            list(range=c(33,67), color="rgba(241,196,15,0.2)"),
            list(range=c(67,100),color="rgba(39,174,96,0.2)")
          ),
          threshold = list(line=list(color="black", width=4),
                           thickness=0.75, value=50)
        )
      ) %>% layout(margin=list(t=60))
    })
  })

  # ── Feature Analysis ──────────────────────────────────────────────────────
  output$importance_heatmap <- renderPlotly({
    req(app_data())
    ic <- app_data()$importance_comparison
    req(ic, nrow(ic) > 0)

    ic_long <- ic %>%
      filter(avg_importance > 0.05) %>%
      pivot_longer(c(imp_lr, imp_rf, imp_xgb),
                   names_to="method", values_to="importance") %>%
      mutate(method = recode(method,
               "imp_lr"  = "Logistic Regression",
               "imp_rf"  = "Random Forest",
               "imp_xgb" = "XGBoost"))

    plot_ly(ic_long,
            x = ~method, y = ~reorder(feature, avg_importance),
            z = ~importance, type="heatmap",
            colorscale=list(c(0,"white"), c(1,"steelblue")),
            showscale=TRUE) %>%
      layout(title="Feature Importance Heatmap Across Methods",
             xaxis=list(title=""), yaxis=list(title=""))
  })

  output$single_imp_plot <- renderPlotly({
    req(app_data())
    ic <- app_data()$importance_comparison
    col <- switch(input$imp_model,
                  lr = "imp_lr", rf = "imp_rf", xgb = "imp_xgb")
    col_name <- switch(input$imp_model,
                       lr="Logistic Regression",
                       rf="Random Forest", xgb="XGBoost")

    df <- ic %>% select(feature, importance = all_of(col)) %>%
      arrange(desc(importance)) %>% slice_head(n=15)

    plot_ly(df, x=~importance, y=~reorder(feature, importance),
            type="bar", orientation="h",
            marker=list(color=switch(input$imp_model,
              lr="steelblue", rf="forestgreen", xgb="darkorange"))) %>%
      layout(title=paste("Top 15 Features —", col_name),
             xaxis=list(title="Normalised Importance"),
             yaxis=list(title=""))
  })

  output$corr_heatmap <- renderPlotly({
    req(app_data())
    d <- app_data()
    features <- intersect(d$feature_lists$all, colnames(d$val_data))

    cor_mat <- d$val_data %>%
      select(all_of(features)) %>%
      mutate(across(everything(), as.numeric)) %>%
      cor(use="pairwise.complete.obs")

    # Show top 20 most variable features for readability
    vars <- apply(cor_mat, 1, function(x) sum(abs(x) > 0.3))
    top20 <- names(sort(vars, decreasing=TRUE))[1:min(20, length(vars))]
    cor_sub <- cor_mat[top20, top20]

    plot_ly(x=top20, y=top20, z=cor_sub, type="heatmap",
            colorscale=list(c(0,"tomato"), c(0.5,"white"), c(1,"steelblue")),
            zmin=-1, zmax=1) %>%
      layout(title="Feature Correlation (top 20 by correlation count)",
             xaxis=list(tickangle=45),
             yaxis=list(title=""))
  })

}

# =============================================================================
# Run application
# =============================================================================
shinyApp(ui = ui, server = server)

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

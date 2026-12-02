# PSTAT 197A | Fall 2026
# How to Use Gradient Boosting in R
# Annotated End-to-End Reproduction Script
#
# Run from the repository root:
# source("scripts/vignette-script.R")
#
# This script reproduces the data preparation, models,
# tables, and figures presented in vignette.qmd.
#
# The full hyperparameter tuning grid contains 24
# configurations and is computationally intensive.
#
# Do not use test-set results to select hyperparameters.


# ============================================================
# 2. Set up your R environment
# ============================================================

# Identify the packages required throughout the analysis.
required <- c(
  "tidyverse",
  "recipes",
  "xgboost",
  "lightgbm",
  "scales",
  "knitr"
)

# Check whether all required packages are installed.
missing_packages <- required[
  !vapply(
    required,
    requireNamespace,
    logical(1),
    quietly = TRUE
  )
]

# Stop execution if any required packages are missing.
if (length(missing_packages)) {
  stop(
    "Install missing packages: ",
    paste(missing_packages, collapse = ", ")
  )
}

# Check compatibility with the XGBoost R interface.
if (packageVersion("xgboost") < "3.0.0") {
  stop(
    "This vignette requires the XGBoost 3.x R interface
    or a compatible newer version."
  )
}

# Load packages for data manipulation and visualization.
library(tidyverse)

# Verify that the working directory is the repository root.
stopifnot(
  file.exists("scripts/preprocessing.R"),
  dir.exists("data/raw")
)

# Create the image directory if it does not already exist.
dir.create("img", showWarnings = FALSE)


# ============================================================
# 3. Prepare your dataset
# ============================================================

# Combine and clean the nine raw manufacturer datasets.
# This standardizes column names, adds manufacturer labels,
# removes duplicate records, and excludes invalid years.
source("scripts/preprocessing.R")

# Display the dimensions of the cleaned dataset.
print(dim(cars))

# Inspect the first five observations.
print(head(cars, 5))


# ============================================================
# 3.1. Split the data before modeling
# ============================================================

# Create reproducible training, validation, and test sets.
# The shared script uses random seed 197 and a 70/15/15 split.
source("scripts/data-split.R")

# Summarize the number of observations in each partition.
split_sizes <- tibble(
  Dataset = c("Training", "Validation", "Test"),
  Observations = c(
    nrow(train_data),
    nrow(validation_data),
    nrow(test_data)
  )
)

print(split_sizes)


# ============================================================
# 4. Explore relationships gradient boosting can capture
# ============================================================

# Generate exploratory statistics and visualizations using
# training data rather than the held-out test data.
source("scripts/exploratory-analysis.R")

# Display the distribution of vehicle prices.
print(p1)

# Examine the nonlinear relationship between mileage and price.
print(p2)

# Compare mileage-price relationships across manufacturers
# to identify potential interactions between predictors.
print(p5)

# Examine Pearson correlations between numerical predictors
# and vehicle price.
print(price_correlations)


# ============================================================
# 5. Convert predictors into model-ready inputs
# ============================================================

# Fit a preprocessing recipe using training data only.
# Pool rare categories, handle novel categories, create dummy
# variables, and remove zero-variance predictors.
#
# Apply identical transformations to all three partitions.
source("scripts/model-preparation.R")

# Load the shared function for calculating RMSE, MAE, and R2.
source("scripts/evaluation-metrics.R")

# Display the dimensions of the encoded predictor matrices.
# Each partition should contain the same predictor columns.
print(
  rbind(
    Training = dim(X_train),
    Validation = dim(X_validation),
    Test = dim(X_test)
  )
)


# ============================================================
# 6. Establish a baseline model
# ============================================================

# Fit multiple linear regression using the encoded predictors.
# The baseline provides a benchmark for evaluating the
# predictive performance of gradient boosting.
source("scripts/baseline-model.R")

# Display training and validation performance.
# Reserve the test results for the final model comparison.
print(
  filter(
    baseline_results,
    Dataset != "Test"
  )
)

# Display actual versus predicted prices for linear regression.
print(p_baseline)


# ============================================================
# 7. How to train an XGBoost model
# ============================================================

# Train the initial XGBoost regression model using:
#   - 300 boosting rounds
#   - Maximum tree depth of 6
#   - Learning rate of 0.1
#   - Row subsampling of 0.8
#   - Column subsampling of 0.8
#
# The model uses squared-error loss and histogram-based
# tree construction.
source("scripts/xgboost-model.R")

# Display initial XGBoost training and validation metrics.
print(
  filter(
    xgb_results,
    Dataset != "Test"
  )
)

# Display training and validation learning curves.
# These curves show how prediction error changes as
# additional trees are added to the ensemble.
print(p_learning)

# Display actual versus predicted prices for XGBoost.
print(p_xgb)


# ============================================================
# 7.1. Inspect feature importance
# ============================================================

# Display the most important encoded predictors based on gain.
# Gain measures improvement in the training objective
# attributable to splits involving a predictor.
#
# Feature importance should not be interpreted causally.
print(p_importance)


# ============================================================
# 7.2. Predict when a numerical feature is missing
# ============================================================

# Copy one validation observation to demonstrate native
# missing-value handling without modifying the original data.
example_car <- X_validation[1, , drop = FALSE]

# Generate a prediction using the original complete observation.
example_original <- predict(
  xgb_model,
  xgb.DMatrix(
    example_car,
    missing = NA
  )
)

# Replace mileage with NA to represent an unknown value.
# NA is different from a recorded mileage of zero.
example_car[1, "mileage"] <- NA_real_

# Generate a prediction with the missing mileage value.
# XGBoost can route missing values through its decision trees
# without requiring manual numerical imputation.
example_missing <- predict(
  xgb_model,
  xgb.DMatrix(
    example_car,
    missing = NA
  )
)

# Compare predictions with and without the mileage information.
print(
  tibble(
    Scenario = c(
      "Original mileage",
      "Missing mileage"
    ),
    Prediction = c(
      example_original,
      example_missing
    )
  )
)

# This demonstration establishes that the model can generate
# predictions with missing inputs. It does not establish
# predictive accuracy under systematic missingness.


# ============================================================
# 8. Tune hyperparameters and prevent overfitting
# ============================================================

# Display the 24 hyperparameter combinations evaluated.
#
# eta: learning rate
# max_depth: maximum complexity of individual trees
# min_child_weight: minimum sum of instance Hessians
# required for a child node
tuning_grid_example <- expand_grid(
  eta = c(0.01, 0.05, 0.1, 0.3),
  max_depth = c(4, 6, 8),
  min_child_weight = c(1, 5)
)

print(tuning_grid_example, n = Inf)

# Execute the complete XGBoost tuning procedure.
#
# The tuning script:
#   1. Evaluates 24 hyperparameter configurations.
#   2. Allows up to 2,500 boosting rounds per configuration.
#   3. Applies early stopping after 30 rounds without
#      improvement in validation RMSE.
#   4. Ranks configurations by validation RMSE.
#   5. Refits the selected configuration.
#   6. Generates predictions using the selected iteration.
#   7. Saves evaluation results and visualizations.
#
# Hyperparameters are selected using validation performance,
# not test-set performance.
source("scripts/xgboost-tuning.R")

# Display the five configurations with the lowest
# validation RMSE.
print(
  head(tuning_summary, 5),
  width = Inf
)

# Display the selected hyperparameter configuration.
print(best_config, width = Inf)

# Visualize validation RMSE across tuning configurations.
print(p_tuning)

# Display the selected model's learning curves.
# The best iteration is identified using validation RMSE.
print(p_tuned_learning)

# Display training and validation performance for
# the tuned XGBoost model.
print(
  filter(
    tuned_results,
    Dataset != "Test"
  )
)


# ============================================================
# 9. How to train a LightGBM model
# ============================================================

# Train LightGBM using the same encoded predictors and
# data partitions used by the other models.
#
# The LightGBM model uses:
#   - Learning rate of 0.05
#   - Maximum of 31 leaves per tree
#   - Maximum tree depth of 8
#   - Minimum of 20 observations per leaf
#   - Maximum of 2,500 boosting rounds
#   - Early stopping patience of 30 rounds
#
# LightGBM typically uses a leaf-wise tree-growth strategy,
# whereas the default XGBoost configuration grows depth-wise.
source("scripts/lightgbm-model.R")

# Display LightGBM training and validation performance.
# Convert dataset labels to lowercase for consistent filtering.
print(
  filter(
    lgb_results,
    tolower(Dataset) != "test"
  )
)

# Display actual versus predicted prices for LightGBM.
print(p_lgb)


# ============================================================
# 10. Evaluate and compare the final models
# ============================================================

# Combine evaluation results from all four fitted models.
# Standardize dataset labels to account for differences
# in capitalization between the supporting scripts.
all_model_results <- bind_rows(
  baseline_results,
  xgb_results,
  tuned_results,
  lgb_results
) |>
  mutate(Dataset = tolower(Dataset))

# Extract held-out test-set performance for each model.
# Order models from lowest to highest test RMSE.
test_results <- all_model_results |>
  filter(Dataset == "test") |>
  arrange(RMSE)

# Verify that all four models produced valid test results.
stopifnot(
  nrow(test_results) == 4L,
  n_distinct(test_results$Model) == 4L,
  all(is.finite(test_results$RMSE)),
  all(is.finite(test_results$MAE)),
  all(is.finite(test_results$R2))
)

# Display the final comparison table using the same
# evaluation metrics presented in the primary vignette.
print(
  knitr::kable(
    select(
      test_results,
      Model,
      RMSE,
      MAE,
      R2
    ),
    digits = 3
  )
)

# Create a bar chart comparing held-out test RMSE.
# Lower RMSE indicates better predictive performance
# under squared-error evaluation.
p_final_comparison <- ggplot(
  test_results,
  aes(
    x = reorder(Model, RMSE),
    y = RMSE
  )
) +
  geom_col(fill = "steelblue") +
  coord_flip() +
  scale_y_continuous(
    labels = scales::label_dollar(prefix = "£")
  ) +
  theme_minimal() +
  labs(
    title = "Held-out Test RMSE by Model",
    x = NULL,
    y = "RMSE"
  )

# Display the final model comparison figure.
print(p_final_comparison)

# Save the comparison figure to the image directory.
ggsave(
  "img/fig-final-model-comparison.png",
  plot = p_final_comparison,
  width = 8,
  height = 4.5,
  dpi = 300
)

# Export the final test-set results.
write_csv(
  test_results,
  "data/processed/model-comparison.csv"
)


# ============================================================
# 11-12. Application guidance and references
# ============================================================

# These sections of vignette.qmd contain explanatory text,
# recommendations for applying gradient boosting to other
# datasets, and references for further learning.
#
# No additional computations are required.


# ============================================================
# 13. Reproduce the complete workflow
# ============================================================

# Validate the final dataset and shared partition sizes.
# These expected values correspond to the specific version
# of the used-car dataset included in this repository.
stopifnot(
  nrow(cars) == 97709L,
  nrow(train_data) == 68396L,
  nrow(validation_data) == 14656L,
  nrow(test_data) == 14657L
)

# Record the R version, operating system, and package versions
# to help other users reproduce the analysis.
print(sessionInfo())

# Confirm successful execution of the complete workflow.
cat("\nAll final reproducibility checks passed.\n")
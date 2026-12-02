# How to Use Gradient Boosting in R
# Reproducible End-to-End Analysis

library(tidyverse)
library(recipes)
library(xgboost)
library(lightgbm)

# Rebuild the cleaned dataset from raw files
source("scripts/preprocessing.R")

# Inspect the cleaned dataset
print(dim(cars))
print(head(cars, 5))

# Create reproducible data partitions
source("scripts/data-split.R")

# Summarize partition sizes
split_sizes <- tibble(
  Dataset = c("Training", "Validation", "Test"),
  Observations = c(
    nrow(train_data),
    nrow(validation_data),
    nrow(test_data)
  )
)

print(split_sizes)

# Reproduce exploratory analysis
source("scripts/exploratory-analysis.R")

print(p1)
print(p2)

# Prepare predictors and evaluation metrics
source("scripts/model-preparation.R")
source("scripts/evaluation-metrics.R")
source("scripts/baseline-model.R")

# Review training and validation performance before comparing final test results.
print(filter(baseline_results, Dataset != "Test"))
print(p_baseline)


# --------------------------------------------------------------
# 7. How to train an XGBoost model
# --------------------------------------------------------------

# Train the original 300-round model and regenerate its diagnostic plots.
source("scripts/xgboost-model.R")

# Compare the initial model's learning curves and validation predictions.
print(filter(xgb_results, Dataset != "Test"))
print(p_learning)
print(p_xgb)


# --------------------------------------------------------------
# 7.1. Inspect feature importance
# --------------------------------------------------------------

# Display the top encoded features by relative split gain.
print(p_importance)


# --------------------------------------------------------------
# 7.2. Predict when a numerical feature is missing
# --------------------------------------------------------------

# Copy a validation row; never alter the shared validation matrix.
example_car <- X_validation[1, , drop = FALSE]
example_original <- predict(xgb_model, xgb.DMatrix(example_car, missing = NA))
# NA denotes an unknown mileage, not a mileage of zero.
example_car[1, "mileage"] <- NA_real_
example_missing <- predict(xgb_model, xgb.DMatrix(example_car, missing = NA))
print(tibble(Scenario = c("Original mileage", "Missing mileage"),
             Prediction = c(example_original, example_missing)))


# --------------------------------------------------------------
# 8. Tune hyperparameters and prevent overfitting
# --------------------------------------------------------------

# Display the 4 x 3 x 2 grid used in the tuning script.
tuning_grid_example <- expand_grid(eta = c(0.01, 0.05, 0.1, 0.3),
                                   max_depth = c(4, 6, 8),
                                   min_child_weight = c(1, 5))
print(tuning_grid_example, n = Inf)

# Run the full grid search, refit the selected model, and regenerate results.
source("scripts/xgboost-tuning.R")

# Inspect the leading configurations and the validation comparison plot.
print(head(tuning_summary, 5), width = Inf)
print(best_config, width = Inf)
print(p_tuning)

# Examine the selected iteration and the training-validation gap.
print(p_tuned_learning)
print(filter(tuned_results, Dataset != "Test"))


# --------------------------------------------------------------
# 9. How to train a LightGBM model
# --------------------------------------------------------------

# Train LightGBM using the same data partitions and evaluation metrics.
source("scripts/lightgbm-model.R")

# Inspect LightGBM validation predictions and non-test performance.
print(filter(lgb_results, tolower(Dataset) != "test"))
print(p_lgb)


# --------------------------------------------------------------
# 10. Evaluate and compare the final models
# --------------------------------------------------------------

# Combine scores and normalize inconsistent capitalization in dataset labels.
all_model_results <- bind_rows(baseline_results, xgb_results, tuned_results, lgb_results) |>
  mutate(Dataset = tolower(Dataset))
# Keep one row per model for the final held-out comparison.
test_results <- all_model_results |>
  filter(Dataset == "test") |>
  arrange(RMSE)
stopifnot(nrow(test_results) == 4L, n_distinct(test_results$Model) == 4L)
print(knitr::kable(select(test_results, Model, RMSE, MAE, R2), digits = 3))

# Visualize the test RMSE; retain all models rather than only showing the winner.
p_final_comparison <- ggplot(test_results, aes(x = reorder(Model, RMSE), y = RMSE)) +
  geom_col(fill = "steelblue") +
  coord_flip() +
  scale_y_continuous(labels = scales::label_dollar(prefix = "£")) +
  theme_minimal() +
  labs(title = "Held-out Test RMSE by Model", x = NULL, y = "RMSE")
print(p_final_comparison)
# Save the additional comparison figure and numerical scores.
ggsave("img/fig-final-model-comparison.png", p_final_comparison, width = 8, height = 4.5, dpi = 300)
write_csv(test_results, "data/processed/model-comparison.csv")


# --------------------------------------------------------------
# 13. Reproduce the complete workflow
# --------------------------------------------------------------

# Record the R version, attached packages and platform for reproducibility.
print(sessionInfo())

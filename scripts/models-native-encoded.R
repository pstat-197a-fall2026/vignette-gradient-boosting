# PSTAT 197A: Gradient Boosting Vignette
# Gradient Boosting Models with Native Categorical Handling

# Utilizes the same code as xgboost-model.R
# Modified to use XGBoost's categorical handling
# Same work process except it now uses the non-encoded data 
# Adds comparison between xgboost-results and xgboost-nonencoded
# Repeats for LightGBM

library(tidyverse)
library(xgboost)
library(lightgbm)

# Load prepared data and evaluation metrics
source("scripts/preparation-nonencoded.R")
source("scripts/evaluation-metrics.R")

set.seed(197)

# Convert training data into DMatrix format
dtrain <- xgb.DMatrix(
  data = X_train,
  label = y_train,
  missing = NA
)

# Convert validation data into DMatrix format
dvalidation <- xgb.DMatrix(
  data = X_validation,
  label = y_validation,
  missing = NA
)

dtest <- xgb.DMatrix(data = X_test, label = y_test, missing = NA)

# Specify initial XGBoost parameters
# Changed to make tree_method and max_cat_to_onehot explicit
xgb_parameters <- list(
  objective = "reg:squarederror",
  eval_metric = "rmse",
  max_depth = 6,
  eta = 0.1,
  subsample = 0.8,
  colsample_bytree = 0.8,
  nthread = 4,
  tree_method = "hist",
  max_cat_to_onehot = 4
)

# Specify datasets to monitor during training
evaluation_sets <- list(
  train = dtrain,
  validation = dvalidation
)


# Train XGBoost regression model
xgb_model <- xgb.train(
  params = xgb_parameters,
  data = dtrain,
  nrounds = 300,
  evals = evaluation_sets,
  verbose = 1,
  print_every_n = 25
)

# Generate predictions
train_pred_xgb <- predict(xgb_model, dtrain)

validation_pred_xgb <- predict(
  xgb_model,
  dvalidation
)

test_pred_xgb <- predict(
  xgb_model,
  dtest
)

# Calculate evaluation metrics
xgb_unencoded_results <- bind_rows(
  evaluate_model(y_train, train_pred_xgb) %>%
    mutate(Dataset = "Training"),
  
  evaluate_model(y_validation, validation_pred_xgb) %>%
    mutate(Dataset = "Validation"),
  
  evaluate_model(y_test, test_pred_xgb) %>%
    mutate(Dataset = "Test")
) %>%
  mutate(Model = "XGBoost with Native Encoding") %>%
  select(Model, Dataset, everything())

print(xgb_unencoded_results)



# loads in the results from xgboost-results.csv
# we're going to compare based on the testing results

xgboost_encoded <- read_csv("data/processed/xgboost-results.csv")

xgboost_encoded_test <- xgboost_encoded %>% 
  filter(Dataset == "Test")

xgboost_nonencoded_test <- xgb_unencoded_results %>% 
  filter(Dataset == "Test")


# creates a table of the two results
results <- rbind(xgboost_encoded_test, xgboost_nonencoded_test)



# Uses the same code as the lightgbm-model script
# Only minor changes to use the data that has not been encoded yet

# converts the data into a usable form for fitting later
lgb_rules <- lgb.convert_with_rules(data = X_train)
lgb_x_train <- lgb_rules$data
lgb_x_validation <- lgb.convert_with_rules(data = X_validation,
                                           rules = lgb_rules$rules)$data
lgb_x_test <- lgb.convert_with_rules(data = X_test,
                                   rules = lgb_rules$rules)$data


# converts data into matrices
train_conv <- as.matrix(lgb_x_train, with=FALSE) 
validation_conv <- as.matrix(lgb_x_validation, with=FALSE)
test_conv <- as.matrix(lgb_x_test, with=FALSE)


#training data -> LightGBM format
dtrain_lgb <- lgb.Dataset(
  data = train_conv,
  label = y_train, 
  categorical_feature = c("model", "transmission", "fuelType", "make")
)

#validation dataset using training data
dvalidation_lgb <- lgb.Dataset.create.valid(
  dataset = dtrain_lgb,
  data = validation_conv,
  label = y_validation
)

#hyperparameters
lgb_parameters <- list(
  objective = "regression",
  metric = "rmse",
  learning_rate = 0.05,
  num_leaves = 31,
  max_depth = 8,
  min_data_in_leaf = 20,
  feature_fraction = 0.8,
  bagging_fraction = 0.8,
  bagging_freq = 1,
  num_threads = 4,
  seed = 197,
  verbosity = -1
  
)

#LightGBM early stopping 
lgb_model <- lgb.train(
  params = lgb_parameters,
  data = dtrain_lgb,
  nrounds = 2500,
  valids = list(validation = dvalidation_lgb),
  early_stopping_rounds = 30,
  verbose = 1,
  eval_freq = 100
)

#predictions using best boosting iteration
train_pred_lgb <- predict(
  lgb_model, train_conv,
  num_iteration = lgb_model$best_iter
)

validation_pred_lgb <- predict(
  lgb_model, validation_conv,
  num_iteration = lgb_model$best_iter
)

test_pred_lgb <- predict(
  lgb_model, test_conv,
  num_iteration = lgb_model$best_iter
)

#evaluation of LightGBM performance
lgb_unencoded_results <- bind_rows(
  evaluate_model(y_train, train_pred_lgb) |>
    mutate(Dataset = "Training"),
  
  evaluate_model(y_validation, validation_pred_lgb) |>
    mutate(Dataset = "Validation"),
  
  evaluate_model(y_test, test_pred_lgb) |>
    mutate(Dataset = "Test")
) |>
  mutate(Model = "LightGBM with Native Encoding") |>
  select(Model, Dataset, everything()
)
print(lgb_unencoded_results)


# adds the LightGBM results to our test results table

lgb_encoded <- read_csv("data/processed/lightgbm-results.csv")

lgb_encoded_test <- lgb_encoded %>%
  filter(Dataset == "test") %>%
  mutate(Dataset = "Test")
  
lgb_nonencoded_test <- lgb_unencoded_results %>% 
  filter(Dataset == "Test")

both_results <- rbind(results, lgb_encoded_test, lgb_nonencoded_test)

print(both_results)


# creates a csv of the native vs manual encoding test metrics
write_csv(
  both_results,
  "data/processed/native-encoding-results.csv"
)


# Makes simpler model names 
# (N) means it uses native encoding
simpler_results <- both_results
simpler_results$Model <- c("XGBoost", "XGBoost (N)", "LightGBM", "LightGBM (N)")

# Plots our RSME 
ggplot(simpler_results, aes(x = Model, y = RMSE)) + 
  geom_col(fill = c("blue", "red", "blue", "red")) + 
  theme_minimal() + 
  labs(y = "Test RMSE",
       title = "Test RMSE vs Model", 
       subtitle = "Native vs One Hot Encoding")

ggsave(
  "img/fig-native-comparison-rmse.png",
  plot = get_last_plot(),
)

# Plots our models' MAE
ggplot(simpler_results, aes(x = Model, y = MAE)) + 
  geom_col(fill = c("blue", "red", "blue", "red")) + 
  theme_minimal() + 
  labs(y = "Test MAE",
       title = "Test MAE vs Model", 
       subtitle = "Native vs One Hot Encoding")

ggsave(
  "img/fig-native-comparison-mae.png",
  plot = get_last_plot(),
)

# Plots our models' R^2
ggplot(simpler_results, aes(x = Model, y = R2)) + 
  geom_col(fill = c("blue", "red", "blue", "red")) + 
  theme_minimal() + 
  labs(y = "Test R2",
       title = "Test R2 vs Model", 
       subtitle = "Native vs One Hot Encoding") + 
  coord_cartesian(ylim = c(0.95, 0.97))

ggsave(
  "img/fig-native-comparison-r2.png",
  plot = get_last_plot(),
)

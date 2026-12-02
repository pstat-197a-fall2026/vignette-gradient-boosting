Gradient boosting with XGBoost and LightGBM: predicting used car prices in R

# Vignette Gradient Boosting

## Contributors:

Kaydon Lee, Kiera Doan, Phillip Tung Phi, Sami Gibson, Sid Revanuru

## Vignette abstract

This vignette introduces gradient boosting, a machine learning method that sequentially combines decision trees to improve predictive performance. We demonstrate the implementation of XGBoost and LightGBM in R using a dataset of 97,709 used car listings across nine manufacturers in the United Kingdom. The vignette walks through data preparation, feature encoding, model training, hyperparameter tuning, early stopping, and performance evaluation, using multiple linear regression as a baseline for comparison.

Both gradient boosting models substantially outperform the linear regression baseline on the test dataset. Tuned XGBoost achieves an RMSE of £1,894 and an R² of 0.962, while LightGBM achieves an RMSE of £1,796 and an R² of 0.966, demonstrating the ability of gradient boosting to capture complex relationships between vehicle characteristics and price.

**Learning Objectives**: after completing this vignette, readers should be able to:

- Explain how gradient boosting sequentially combines decision trees to improve predictions.

- Prepare structured data for gradient boosting models in R.

- Train and evaluate XGBoost and LightGBM regression models.

- Compare gradient boosting models against a linear regression baseline.

- Understand how hyperparameters such as learning rate and tree depth influence model performance.

- Recognize overfitting and understand how early stopping can improve generalization.

- Understand key differences between XGBoost and LightGBM.

## Repository contents

### Data

`data/raw/`: Nine manufacturer-specific datasets obtained from Kaggle.

`data/processed/`: Combined and cleaned dataset, model evaluation results, and hyperparameter tuning results.

- The original combined dataset contains 99,187 observations.

- After removing exact duplicates and observations with implausible registration years, the final dataset contains 97,709 observations and 10 variables.

- Vehicle listing price in British pounds (£) is the response variable.

### Scripts

`preprocessing.R` : Combines, cleans, standardizes, and validates the raw datasets.

`data-split.R` : Creates reproducible 70% training, 15% validation, and 15% testing partitions.

`exploratory-analysis.R` : Generates summary statistics, exploratory visualizations, and correlation analysis.

`model-preparation.R` : Encodes categorical predictors and prepares consistent model input matrices.

`evaluation-metrics.R` : Defines shared functions for calculating RMSE, MAE, and R².

`baseline-model.R` : Implements and evaluates multiple linear regression.

`xgboost-model.R` : Implements the initial XGBoost regression model and generates diagnostic visualizations.

`xgboost-tuning.R` : Performs hyperparameter tuning, early stopping, and evaluation of the tuned XGBoost model.

`lightgbm-model.R` : Implements and evaluates LightGBM for comparison with XGBoost.

`vignette-script.R` : Annotated end-to-end script that accompanies the primary vignette.

### Images

The `img/` directory contains figures generated throughout the analysis, including exploratory plots, actual versus predicted prices, learning curves, feature importance, and hyperparameter tuning visualizations.

### Primary Vignette

`vignette.qmd`: This is our primary document designed to guide readers through gradient boosting concepts and their implementation in R.

- `vignette.html` : Rendered html of our primary document.

## Reference list

1.  XGBoost Developers. [XGBoost for R Introduction](https://xgboost.readthedocs.io/en/latest/r_docs/R-package/docs/articles/xgboost_introduction.html). Official documentation introducing the implementation and configuration of XGBoost models in R.

2.  XGBoost Developers. [Introduction to Boosted Trees](https://xgboost.readthedocs.io/en/latest/tutorials/model.html). An introduction to gradient boosting, tree ensembles, objective functions, and regularization.

3.  LightGBM Developers. [LightGBM Features](https://lightgbm.readthedocs.io/en/latest/Features.html). Official documentation explaining LightGBM's tree growth strategy, computational efficiency, and algorithmic characteristics.

4.  XGBoost Developers. [Migration Guide for the R Package](https://xgboost.readthedocs.io/en/latest/R-package/migration_guide.html). Documentation describing changes between versions of the XGBoost R package.

**Dataset**: Desai, A. [100,000 UK Used Car Data Set](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes). Kaggle.

## Instructions

**Requirements**

- R

- RStudio (recommended)

- Quarto

- Git

**Install the required R packages:**

```         
install.packages(c(
  "tidyverse",
  "recipes",
  "xgboost",
  "lightgbm",
  "scales"
))
```

**Clone the repository:**

```         
git clone https://github.com/pstat-197a-fall2026/vignette-gradient-boosting.git
```

Open `vignette-gradient-boosting.Rproj` in RStudio to establish the correct working directory.

To reproduce the modeling analysis, run the following scripts from the repository's root directory:

```         
source("scripts/preprocessing.R")
source("scripts/exploratory-analysis.R")
source("scripts/baseline-model.R")
source("scripts/xgboost-model.R")
source("scripts/xgboost-tuning.R")
source("scripts/lightgbm-model.R")
```

The modeling scripts automatically source the required data preparation and evaluation scripts. Hyperparameter tuning may be computationally intensive.

Random seeds are specified throughout the analysis to support reproducibility.

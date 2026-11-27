# Model Benchmark & Performance Evaluation Report

## Executive Summary
Four regression architectures were trained and evaluated on the battery-level holdout split:
- **Baseline Linear Model:** Ridge Regression
- **Bagged Ensemble:** Random Forest Regressor
- **Histogram Gradient Boosting:** HistGradientBoosting Regressor
- **Gradient Boosted Decision Trees:** LightGBM Regressor

The split is completely group-disjoint across batteries: **118 Train batteries (89,453 records)** and **26 Test batteries (19,559 records)**.

## Benchmark Results

| Model | Test MAE (cycles) | Test RMSE (cycles) | Test R² | Test MAPE (%) | Max Error | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** | 39.58 | 58.63 | 0.9657 | 15.23% | 325.6 | 1.4s |
| **HistGradientBoosting** | 40.04 | 59.36 | 0.9649 | 15.29% | 304.1 | 3.85s |
| **Random Forest** | 52.00 | 76.25 | 0.9420 | 19.40% | 350.5 | 2.28s |
| **Ridge Regression** | 70.72 | 87.38 | 0.9239 | 32.47% | 251.7 | 0.02s |

## Key Takeaways
- **Best Performing Model:** **LightGBM** achieved the lowest test RMSE (58.63 cycles) and test MAE (39.58 cycles) with an outstanding R² of 0.9657.
- **Generalization:** No battery ID or leakage features were used during training. The models generalize well to completely unseen battery packs under varied environmental and operational stress conditions.
- **Next Steps:** Detailed residual diagnosis, lifecycle stage analysis, and feature importance explainability in `src/evaluate.py`.

# Preprocessing Report

## Applied transformations

- Standardized column labels (the supplied labels were already snake_case), parsed timestamps, sorted records by battery/time/cycle, and confirmed 0 exact duplicate rows; none were removed.
- Forward-filled `pack_temp_c` only within each battery, using preceding records only. This changed 1,725 values; any residual missing predictor values are median-imputed by the fitted Train-only pipeline.
- Kept IQR extremes: they are flags for review, not established sensor errors. No clipping/winsorization or fabricated repairs were applied.
- Separated 43,256 rows with censored/missing RUL labels from supervised data.
- Added 8 documented, past-safe engineered features.
- Fitted median imputation, robust scaling of numeric predictors, and one-hot encoding of metadata categories **only on 140 Train batteries**.

## Split and validation

The supplied metadata split is used as a group split: 89,453 labeled Train rows (140 batteries) and 19,559 labeled Test rows (30 batteries), with no shared battery IDs. Model-ready data has 49 predictors after transformation (plus audit ID and target). Predictors have 0 missing and 0 infinite values after transformation.

## Limitations

The repository calls this a simulated dataset. RUL labels are only available for EOL-reached observations, producing censoring that can bias supervised evaluation. No external measurement specifications justify treating statistical outliers as invalid.

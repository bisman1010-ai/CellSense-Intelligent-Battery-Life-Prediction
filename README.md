# CellSense: Intelligent EV Battery Remaining Useful Life (RUL) Prediction

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit App](https://img.shields.io/badge/Live%20Dashboard-Streamlit-FF4B4B.svg)](https://cellsense-intelligent-battery-life-prediction-zoqpzsugyappm7qe.streamlit.app/)

🚀 **Live Deployed App:** [https://cellsense-intelligent-battery-life-prediction-zoqpzsugyappm7qe.streamlit.app/](https://cellsense-intelligent-battery-life-prediction-zoqpzsugyappm7qe.streamlit.app/)

An end-to-end Machine Learning pipeline that audits, prepares, trains, evaluates, and deploys predictive regression models for Electric Vehicle (EV) battery Remaining Useful Life (RUL) estimation using cycle-level sensor telemetry across 200 battery packs.

---

## 🚀 Quickstart

### 1. Installation
```bash
python3 -m pip install -r requirements.txt
```

### 2. Run Complete End-to-End Pipeline
Downloads data, audits quality, generates EDA figures, performs leakage-safe preprocessing, trains 4 regression models, generates 20 publication figures, and compiles the mentor report:
```bash
python3 run_all.py
```

### 3. Launch Interactive Operations Dashboard
Explore unseen test fleet batteries, run real-time "What-If" RUL simulations, and inspect model explainability online at **[CellSense Live App](https://cellsense-intelligent-battery-life-prediction-zoqpzsugyappm7qe.streamlit.app/)**, or run locally:
```bash
streamlit run app.py
```

---

## 📊 Model Benchmark Results

Models were evaluated on **26 unseen test battery packs (19,559 cycle telemetry records)** strictly partitioned using group-disjoint holdout splitting (zero data leakage):

| Model Architecture | Test MAE (cycles) | Test RMSE (cycles) | Test R² | Test MAPE (%) | Near-EOL Median Error | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **LightGBM Regressor** | **39.58** | **58.63** | **0.9657** | **15.23%** | **15.28 cycles** | 1.32s |
| 🥈 **HistGradientBoosting** | 40.04 | 59.36 | 0.9649 | 15.29% | 15.35 cycles | 3.74s |
| 🥉 **Random Forest Regressor** | 52.00 | 76.25 | 0.9420 | 19.40% | 23.41 cycles | 2.18s |
| 📌 **Ridge Regression (Baseline)** | 70.72 | 87.38 | 0.9239 | 32.47% | 31.80 cycles | 0.03s |

### Key Lifecycle Discovery: Precision Near End-of-Life
For practical EV fleet management, the model's accuracy increases as packs approach failure:
- **Near-EOL (<200 cycles remaining):** Median error is only **15.28 cycles** (MAE: 29.16 cycles).
- **Mid-Life (200–600 cycles):** MAE: 29.82 cycles.
- **Early-Life (>600 cycles):** MAE: 60.68 cycles.

---

## 📂 Project Architecture

```
├── app.py                                              # Interactive Streamlit operations dashboard
├── run_all.py                                          # Master orchestrator script
├── requirements.txt                                    # Project dependencies
├── CellSense_Intelligent_EV_Battery_Life_Prediction.docx # Complete final mentor report (Sections 1-12)
├── src/
│   ├── download_data.py                                # Automated dataset download and extraction
│   ├── inspect_data.py                                 # Raw data quality checks and schema audit
│   ├── eda.py                                          # Exploratory data analysis & 13 diagnostic figures
│   ├── preprocess.py                                   # Leakage-safe feature engineering & group holdout split
│   ├── train_models.py                                 # Trains Ridge, RF, HistGB, LightGBM
│   ├── evaluate.py                                     # Generates publication figures 14-20 & error metrics
│   └── update_mentor_report.py                         # Appends results into final Word report
├── data/
│   ├── raw/Dataset/                                    # Raw telemetry CSVs
│   └── processed/                                      # Cleaned, engineered, train.csv, test.csv
└── output/
    ├── models/                                         # Saved fitted model joblib files
    ├── reports/                                        # Benchmark CSVs, dictionaries, audit markdown
    └── figures/                                        # 20 publication-grade PNG visualizations
```

---

## 🛡️ Leakage Safeguards & Integrity

1. **Target Derivation Exclusions:** `remaining_useful_efc` and `eol_reached` are excluded from model training to prevent target leakage.
2. **Identity & Time Exclusions:** `battery_id` and `timestamp` are strictly excluded from predictors.
3. **Temporal Rolling Lag:** Historical rolling statistics (e.g. 5-cycle smoothed SOH and pack voltage) are shifted by 1 cycle (`shift(1)`) so no current or future telemetry contaminates historical features.
4. **Group-Disjoint Splitting:** No battery pack appears in both training and testing datasets.

# Dell Global Operations — Kit Cycle Time Prediction

## Project Overview
Predicting the **Kit End Date (`kit_end`)** for Dell manufacturing sales orders using regression modeling on historical order, product complexity, factory calendar, and shift capacity datasets.

## Repository Structure
```text
Dell_DS_Case_Study_2026/
├── data/                        # Local datasets ONLY (excluded from Git via .gitignore)
│   ├── raw/                     # Place raw CSV/Excel files here locally
│   └── processed/               # Cleaned & merged intermediate datasets (local only)
├── notebooks/                   # Main end-to-end Jupyter Notebook (per submission guidelines)
│   └── VidurSrungarakavi_DS_Case_Notebook_2026.ipynb
├── src/                         # Modular, production-grade Python pipeline
│   ├── __init__.py
│   ├── config.py                # Paths, constants, and hyperparameters
│   ├── data_loader.py           # Ingestion and schema validation
│   ├── preprocessing.py         # Data cleaning, anomaly handling, and table joins
│   ├── feature_engineering.py   # Workload, calendar, and capacity features
│   ├── validation.py            # Time-ordered folds and leakage checks
│   ├── feature_checks.py        # Workload comparison, drift, and ablations
│   ├── plots.py                 # Presentation charts (saved to outputs/figures/)
│   ├── train.py                 # Time-aware validation and regression model training
│   ├── evaluate.py              # MAE, RMSE, R2, and error diagnostics
│   └── predict.py               # Inference pipeline & NumPy array export
├── models/                      # Saved model artifacts
├── outputs/
│   ├── predictions/             # Final inference NumPy array (VidurSrungarakavi_DS_Case_Predictions_2026.npy)
│   └── figures/                 # EDA and model diagnostic charts
├── reports/                     # Executive summary PDF/Word/PPT (VidurSrungarakavi_DS_Case_Report_2026.pdf)
├── .gitignore                   # Ensures raw/processed datasets are never pushed to GitHub
├── requirements.txt             # Reproducible Python dependencies
└── README.md                    # Project documentation and setup instructions
```

## Setup & Usage
1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Add Local Data (Do Not Commit):**
   Place the raw datasets inside `data/raw/`. Because `data/` and common data extensions (`*.csv`, `*.xlsx`, etc.) are listed in `.gitignore`, they will remain strictly local.
3. **Run Pipeline / Notebook:**
   Open `notebooks/VidurSrungarakavi_DS_Case_Notebook_2026.ipynb` or run the scripts in order:
   ```bash
   python src/data_loader.py          # data assessment
   python src/preprocessing.py        # clean and join
   python src/feature_engineering.py  # build features
   python src/train.py                # compare models on time-ordered folds
   python src/predict.py              # fit the selected model and save predictions
   python src/plots.py                # rebuild the charts
   ```
   LightGBM and XGBoost need OpenMP; on macOS run `brew install libomp` if they fail to load.

## Submission Checklist
- [x] Replace `YourName` in filenames with your actual name (`[YourName]_DS_Case_[Type]_2026.[ext]`)
- [x] Ensure **only ONE main Jupyter Notebook** is included
- [x] Export inference predictions as a **NumPy array** (`.npy`) in exact inference order
- [x] Include Executive Summary ([PDF report](reports/VidurSrungarakavi_DS_Case_Report_2026.pdf))
- [ ] Verify `git status` shows **zero datasets** staged before pushing to public GitHub repo

# Agricultural Credit Scorecard — Learning Curve Explorer

**Case Study No. 152 | Machine Learning Fundamentals (Module VI — Model Evaluation & Validation, CO4)**

## Project Structure
```text
.
├── data/
│   ├── data_description.txt
│   ├── farm_loans.csv
│   ├── test.csv
│   └── train.csv
├── outputs/
│   ├── charts/
│   │   ├── 01_logistic_learning_curve.png
│   │   ├── 02_random_forest_learning_curve.png
│   │   ├── 03_model_learning_curve_comparison.png
│   │   ├── 04_feature_importance.png
│   │   └── 05_roc_curve_comparison.png
│   ├── best_scorecard_model.joblib
│   ├── data_quality.json
│   ├── feature_importance.csv
│   ├── iqr_outlier_flags.csv
│   ├── learning_curve_results.csv
│   ├── model_metrics.csv
│   ├── run_summary.json
│   ├── train_sample_20_rows.csv
│   └── validation_predictions.csv
├── agricultural_credit_scorecard.py
├── app.py
├── Case_Study_152_Rollout_Report.pdf
├── learning_curve_study.ipynb
├── predict_default.py
├── README.md
├── requirements.txt
└── rollout_report.md
```

## Quick Start
1. **Run the single-file ML pipeline** (loads `data/farm_loans.csv`, splits 80/20, computes learning curves, saves outputs):
   ```bash
   python agricultural_credit_scorecard.py
   ```
2. **Launch the Streamlit Learning Curve Explorer**:
   ```bash
   streamlit run app.py
   ```
3. **Predict a single loan via CLI**:
   ```bash
   python predict_default.py --land-area 3.5 --rainfall-index 75.0 --crop-diversity 2 --repayment-history 0.80
   ```
4. **Open the Jupyter Notebook**:
   - `learning_curve_study.ipynb`

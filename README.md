# 🌾 Agricultural Credit Scorecard — Learning Curve Explorer

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?logo=streamlit&logoColor=white)](https://ankitraj-17-agricultural-credit-scorecard-app-ggrpii.streamlit.app)
[![Case Study](https://img.shields.io/badge/Case%20Study-No.%20152%20(CO4)-166534)](#)

> **Machine Learning Fundamentals | Module VI — Model Evaluation & Validation (CO4)**  
> **Live App:** https://ankitraj-17-agricultural-credit-scorecard-app-ggrpii.streamlit.app

---

## 📌 Problem Statement

Before expanding its farm loan credit scorecard to additional rural branches, a bank needs to know whether its model requires **more training data** or a **simpler, better-regularized model**.

This project:
1. Generates and validates a reproducible synthetic dataset of **700 farm loans** (`seed=42`, default rate `14.14%`).
2. Evaluates **Logistic Regression** (standardized) vs. **Random Forest** across **5 training sizes** (`20%` to `100%`) using 5-fold stratified `learning_curve` analysis.
3. Deploys an interactive **Streamlit Web Application** where users can score farm loans in real time, adjust the training fraction slider, inspect learning curves with shaded `±1 std` bands, and view dynamic fit diagnoses (**Underfitting**, **Good Fit**, or **Overfitting**).

---

## 📊 Key Findings & Model Comparison

### Hold-Out Test Performance (140 Unseen Loans)

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 Score | Generalization Behavior |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression** *(Recommended)* | **0.735** | **86.4%** | **0.600** | **0.150** | **0.240** | Converges cleanly at `40%–100%` data (`gap = 0.005` at 100%, **Good Fit**) |
| **Random Forest** | 0.694 | 85.0% | 0.400 | 0.100 | 0.160 | Training score saturated at `0.999–1.000`, persistent `0.33–0.36` gap (**Overfitting**) |

### Rollout Decision
- **Recommended Model:** Roll out **Logistic Regression** (`outputs/best_scorecard_model.joblib`). At this sample size (`700` loans), a regularized linear model generalizes reliably and outperforms an unconstrained tree ensemble.
- **Does More Data Help?** Adding more rows of the *same* 4 features yields diminishing returns beyond ~179–358 loans per fold because Logistic Regression's validation curve stabilizes near `0.75–0.76`.
- **What Additional Data Would Help Most?**
  1. **Multi-season crop yield & local weather shock history** (captures regional covariate risk).
  2. **Irrigation access & soil quality** (reduces sensitivity to rainfall variability).
  3. **Borrower debt-to-income ratio & existing informal credit obligations**.

---

## 🖥️ Streamlit Application Features

- **Farm Loan Risk Predictor:** Interactive form for `land_area`, `rainfall_index`, `crop_diversity`, and `repayment_history` with domain-safe input clipping and real-time default probability output.
- **Learning Curve Explorer:** Training fraction slider (`0.2`–`1.0`) and metric selector (`ROC-AUC`, `Accuracy`, `F1`) with live Matplotlib learning curves, shaded `±1 std` bands, and `st.write` fit diagnosis.
- **Batch CSV Scoring:** Upload a CSV of multiple farm loan applications and download scored predictions.

---

## 🗂️ Repository Structure

```text
.
├── .streamlit/
│   └── config.toml                          # Streamlit dark theme configuration
├── data/
│   ├── data_description.txt                 # Feature & target schema summary
│   ├── farm_loans.csv                       # Reproducible 700-row synthetic dataset (seed=42)
│   ├── train.csv                            # Stratified 80% training split (560 loans)
│   └── test.csv                             # Stratified 20% hold-out split (140 loans)
├── doc/
│   ├── Case_Study_152_Rollout_Report.pdf    # Formatted 15-page rollout report
│   ├── Farm_Loan_Credit_Scorecard_PPT.pdf   # 5-slide presentation deck
│   ├── Main_Project_Report_Case_Study_152.pdf # Formal 13-chapter main report
│   └── rollout_report.md                    # Executive half-page rollout decision report
├── main/
│   ├── __init__.py
│   ├── agricultural_credit_scorecard.py     # Core ML pipeline, learning curves & chart generation
│   ├── learning_curve_study.ipynb           # Interactive Jupyter Notebook study (executed with outputs)
│   └── predict_default.py                   # CLI inference script for single loans
├── outputs/
│   ├── charts/
│   │   ├── 01_logistic_learning_curve.png
│   │   ├── 02_random_forest_learning_curve.png
│   │   ├── 03_model_learning_curve_comparison.png
│   │   ├── 04_feature_importance.png
│   │   └── 05_roc_curve_comparison.png
│   ├── best_scorecard_model.joblib          # Saved Logistic Regression pipeline
│   ├── data_quality.json                    # Missingness & distribution checks
│   ├── feature_importance.csv               # Normalized feature importance comparison
│   ├── iqr_outlier_flags.csv                # IQR outlier summary
│   ├── learning_curve_all_metrics.csv       # Precomputed 5-size CV curves (ROC-AUC, Accuracy, F1)
│   ├── learning_curve_results.csv           # 5-size CV learning curve scores (ROC-AUC)
│   ├── model_metrics.csv                    # Hold-out test metrics
│   ├── run_summary.json                     # End-to-end pipeline metadata
│   ├── train_sample_20_rows.csv
│   └── validation_predictions.csv
├── app.py                                   # Streamlit web application
├── requirements.txt                         # Pinned Python dependencies
└── README.md
```

---

## 🚀 Quick Start (Local Setup)

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Ankitraj-17/Agricultural-credit-scorecard.git
cd Agricultural-credit-scorecard
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the ML Pipeline
Generates/loads `data/farm_loans.csv`, splits 80/20 stratified, computes 5-size learning curves on the 560 training rows, evaluates on the 140 unseen test rows, and saves charts, metrics, and the `.joblib` model to `outputs/`:
```bash
python main/agricultural_credit_scorecard.py
```

### 3. Launch the Streamlit App
```bash
streamlit run app.py
```

### 4. Score a Loan via CLI
```bash
python main/predict_default.py --land-area 3.5 --rainfall-index 75.0 --crop-diversity 2 --repayment-history 0.80
```

### 5. Explore the Jupyter Notebook
Open `main/learning_curve_study.ipynb` in Jupyter or VS Code to walk through the step-by-step analysis.

---

## 📦 Case Study No. 152 Deliverables

| Deliverable | File |
| :--- | :--- |
| **Jupyter Notebook** (Learning curve study) | [`main/learning_curve_study.ipynb`](main/learning_curve_study.ipynb) |
| **Streamlit App** (Curve explorer & risk predictor) | [`app.py`](app.py) |
| **Model File** (Saved scorecard model) | [`outputs/best_scorecard_model.joblib`](outputs/best_scorecard_model.joblib) |
| **Dataset** (Synthetic CSV with `seed=42`) | [`data/farm_loans.csv`](data/farm_loans.csv) |
| **Short Report** (Rollout decision) | [`doc/rollout_report.md`](doc/rollout_report.md) / [`doc/Case_Study_152_Rollout_Report.pdf`](doc/Case_Study_152_Rollout_Report.pdf) |

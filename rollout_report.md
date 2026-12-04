# Agricultural Credit Scorecard — Rollout Decision Report

**Case Study No. 152 | Module VI: Model Evaluation & Validation (CO4)**

## 1. Executive Summary & Rollout Decision
Before expanding the rural bank's farm loan scorecard to additional branches, we evaluated two candidate models—**Logistic Regression** (standardized) and **Random Forest**—on a reproducible synthetic dataset of **700 farm loans** (`seed=42`, default rate `14.14%`) using 5-fold stratified `learning_curve` analysis across five training sizes (`112` to `560` loans).

**Recommendation: Roll out the Logistic Regression scorecard (`scorecard_model.joblib`).**  
It achieves a higher hold-out **ROC-AUC of 0.735** (vs. **0.694** for Random Forest) and **86.4% test accuracy**, while maintaining a tight generalization gap as training data grows.

## 2. Learning Curve Findings (ROC-AUC)
- **Logistic Regression:** At small sample sizes (`20%–40%`, `112–224` loans), the train–validation gap is `0.060–0.082` (mild overfitting). Once training reaches **`60%–100%` (`336–560` loans)**, the training (`0.763`) and validation (`0.738`) curves converge closely (`gap = 0.025`), indicating a **Good Fit**.
- **Random Forest:** Across all five training fractions, training ROC-AUC remains saturated at `0.999–1.000` while validation ROC-AUC plateaus at `0.639–0.671`, leaving a persistent **`0.329–0.360` generalization gap** (**Overfitting**). The dataset is too small and noisy for an unconstrained tree ensemble.

## 3. Answer to the Bank's Core Question
The bank needs a **simpler, regularized model (Logistic Regression)** rather than a complex non-linear ensemble at this data scale. Adding more rows of the *same* four features yields diminishing returns once ~340+ loans are available, because Logistic Regression's validation curve has already stabilized near `0.738`.

## 4. What Additional Data Would Help Most
To push validation ROC-AUC beyond ~0.74 in future iterations, the bank should collect **higher-signal features** rather than only more rows:
1. **Multi-season crop yield & local weather-shock history** (captures regional covariate risk).
2. **Irrigation access & soil quality** (reduces sensitivity to rainfall variability).
3. **Borrower debt-to-income ratio & existing MFI/informal obligations** (improves default-timing precision).

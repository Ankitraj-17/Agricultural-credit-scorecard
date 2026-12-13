# Agricultural Credit Scorecard — Rollout Decision Report

**Case Study No. 152 | Module VI: Model Evaluation & Validation (CO4)**

## 1. Executive Summary & Rollout Decision
Before expanding the rural bank's farm loan scorecard to additional branches, we evaluated two candidate models—**Logistic Regression** (standardized) and **Random Forest**—on a reproducible synthetic dataset of **700 farm loans** (`seed=42`, default rate `14.14%`) using 5-fold stratified `learning_curve` analysis across five training sizes (`112` to `560` loans).

**Recommendation: Prefer the Logistic Regression scorecard (`outputs/best_scorecard_model.joblib`) as a prototype baseline, subject to further improvement and real-world validation before live branch deployment.**  
It achieves a higher hold-out **ROC-AUC of 0.735** (vs. **0.694** for Random Forest) and **86.43% test accuracy**, while maintaining a tight generalization gap (`0.0047`, ~`0.005` at 100%). However, its **recall on defaults is low (15%, F1 = 24%)**, meaning it misses many actual default cases at the default `0.50` threshold; threshold tuning, class weighting, richer features, and shadow-mode validation on real branch data are needed before production lending.

## 2. Learning Curve Findings (ROC-AUC)
- **Logistic Regression:** At the smallest sample size (`20%`, `89` loans per fold), the train–validation gap is `0.066` (mild overfitting). Once training reaches **`40%–100%` (`179–448` loans per fold)**, the training (`0.765`) and validation (`0.761`) curves converge closely (`gap = 0.005` at 100%), indicating a **Good Fit**.
- **Random Forest:** Across all five training fractions, training ROC-AUC remains saturated at `0.999` while validation ROC-AUC plateaus at `0.666–0.696`, leaving a persistent **`0.303–0.332` generalization gap** (**Overfitting**). The dataset is too small and noisy for an unconstrained tree ensemble.

## 3. Answer to the Bank's Core Question
The bank needs a **simpler, regularized model (Logistic Regression)** rather than a complex non-linear ensemble at this data scale. Adding more rows of the *same* four features yields diminishing returns once 40%–80% of the training data is available, because Logistic Regression's validation curve has already stabilized near `0.75–0.76`.

## 4. What Additional Data Would Help Most
To push validation ROC-AUC beyond ~0.74 in future iterations, the bank should collect **higher-signal features** rather than only more rows:
1. **Multi-season crop yield & local weather-shock history** (captures regional covariate risk).
2. **Irrigation access & soil quality** (reduces sensitivity to rainfall variability).
3. **Borrower debt-to-income ratio & existing MFI/informal obligations** (improves default-timing precision).

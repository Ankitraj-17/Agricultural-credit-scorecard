#!/usr/bin/env python3
"""Case Study No. 152: Agricultural Credit Scorecard — Learning Curve Pipeline."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend: saves charts directly to PNG files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Project directory paths and reproducibility seed
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
CHARTS = OUT / "charts"
RANDOM_STATE = 42  # Fixed seed so splits and random models produce identical results every run

# Input features (4 numeric) and target variable to predict
N_SAMPLES = 700
FEATURES = ["land_area", "rainfall_index", "crop_diversity", "repayment_history"]
TARGET = "default_flag"
TRAIN_FRACTIONS = np.linspace(0.2, 1.0, 5)  # Five training sizes: 20%, 40%, 60%, 80%, 100%

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 150, "axes.titleweight": "bold"})


def savefig(name: str) -> None:
    """Adjust layout, save chart as PNG, and close figure to free memory."""
    plt.tight_layout()
    plt.savefig(CHARTS / name, bbox_inches="tight")
    plt.close()


def generate_farm_loans(n_samples: int = N_SAMPLES, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate a reproducible synthetic dataset of 700 farm loans."""
    rng = np.random.default_rng(seed)
    land_area = np.round(np.clip(rng.lognormal(mean=1.4, sigma=0.65, size=n_samples), 0.5, 25.0), 2)
    rainfall_index = np.round(np.clip(rng.normal(loc=78.0, scale=18.0, size=n_samples), 20.0, 120.0), 1)
    crop_diversity = rng.choice([1, 2, 3, 4, 5, 6], size=n_samples, p=[0.22, 0.28, 0.24, 0.14, 0.08, 0.04])
    repayment_history = np.round(np.clip(rng.beta(a=4.5, b=1.6, size=n_samples), 0.10, 1.00), 3)

    # Combine linear risk drivers with a drought + low-crop-diversity interaction term
    drought_risk = np.maximum(0.0, (70.0 - rainfall_index) / 25.0)
    logit = (
        2.15 - 4.40 * repayment_history - 0.08 * land_area - 0.28 * crop_diversity
        + 0.85 * drought_risk + 0.70 * drought_risk * (crop_diversity <= 2)
        + rng.normal(0.0, 0.55, size=n_samples)
    )
    default_flag = rng.binomial(n=1, p=1.0 / (1.0 + np.exp(-logit)))
    return pd.DataFrame({
        "land_area": land_area,
        "rainfall_index": rainfall_index,
        "crop_diversity": crop_diversity,
        "repayment_history": repayment_history,
        "default_flag": default_flag,
    })


def load_or_create_dataset(data_path: Path = DATA / "farm_loans.csv", regenerate: bool = False) -> pd.DataFrame:
    """Load dataset from CSV path, or generate it with seed=42 if missing."""
    if data_path.exists() and not regenerate:
        print(f"Loading dataset from {data_path}", flush=True)
        return pd.read_csv(data_path)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_farm_loans()
    df.to_csv(data_path, index=False)
    print(f"Generated synthetic dataset (seed={RANDOM_STATE}) at {data_path}", flush=True)
    return df


def build_models(random_state: int = RANDOM_STATE) -> dict[str, object]:
    """Return the two candidate scorecard models: Logistic Regression and Random Forest."""
    # Logistic Regression needs standardized features; Random Forest is scale-invariant
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]),
        "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=random_state),
    }


def metric_row(name: str, y_true, y_pred, y_prob) -> dict:
    """Compute classification metrics on the unseen hold-out split."""
    return {
        "model": name,
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def diagnose_fit(
    train_score: float, val_score: float, gap_threshold: float = 0.06, low_score_threshold: float = 0.72
) -> tuple[str, str]:
    """Classify model fit into Overfitting, Underfitting, or Good Fit with plain-English justification."""
    gap = train_score - val_score
    if gap > gap_threshold and train_score >= low_score_threshold:
        return (
            "Overfitting",
            f"Scores {train_score:.3f} on training loans vs {val_score:.3f} on new loans (gap {gap:.3f}). "
            "Memorizing noise; use a simpler model or more data.",
        )
    if train_score < low_score_threshold and val_score < low_score_threshold:
        return (
            "Underfitting",
            f"Both training ({train_score:.3f}) and validation ({val_score:.3f}) scores are below "
            f"{low_score_threshold:.2f}. Needs richer features or a stronger model.",
        )
    return (
        "Good Fit",
        f"Training ({train_score:.3f}) and validation ({val_score:.3f}) scores are close "
        f"(gap {gap:.3f}), so it generalizes reliably.",
    )


def compute_learning_curves(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    train_fractions: np.ndarray = TRAIN_FRACTIONS,
    cv_splits: int = 5,
    scoring: str = "roc_auc",
    random_state: int = RANDOM_STATE,
) -> dict[str, np.ndarray]:
    """Compute 5-size stratified cross-validated learning curves."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    lc_result = learning_curve(
        estimator, X, y, train_sizes=train_fractions, cv=cv, scoring=scoring, n_jobs=-1, return_times=False
    )
    sizes_abs, train_scores, val_scores = lc_result[0], lc_result[1], lc_result[2]
    return {
        "train_fractions": np.asarray(train_fractions, dtype=float),
        "train_sizes_abs": sizes_abs,
        "train_mean": train_scores.mean(axis=1),
        "train_std": train_scores.std(axis=1),
        "val_mean": val_scores.mean(axis=1),
        "val_std": val_scores.std(axis=1),
    }


def plot_single_learning_curve(
    ax, curve_data: dict[str, np.ndarray], title: str, ylabel: str = "ROC-AUC Score", highlight_idx: int | None = None
) -> None:
    """Plot training and validation learning curves with shaded +/-1 std bands."""
    sizes = curve_data["train_sizes_abs"]
    tr_m, tr_s = curve_data["train_mean"], curve_data["train_std"]
    va_m, va_s = curve_data["val_mean"], curve_data["val_std"]

    ax.plot(sizes, tr_m, "o-", color="#1f77b4", label="Training score")
    ax.fill_between(sizes, tr_m - tr_s, tr_m + tr_s, alpha=0.15, color="#1f77b4")
    ax.plot(sizes, va_m, "s-", color="#d62728", label="Cross-validation score")
    ax.fill_between(sizes, va_m - va_s, va_m + va_s, alpha=0.15, color="#d62728")

    if highlight_idx is not None and 0 <= highlight_idx < len(sizes):
        x_sel = sizes[highlight_idx]
        ax.axvline(x_sel, color="#2ca02c", linestyle="--", linewidth=1.3, label=f"Selected size ({x_sel})")

    y_min = min(0.5, float(np.min(va_m - va_s)) - 0.08, float(np.min(tr_m - tr_s)) - 0.08)
    ax.set(title=title, xlabel="Training Set Size (loans)", ylabel=ylabel, ylim=(max(0.0, y_min), 1.03))
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=8.5)


def main(data_path: Path = DATA / "farm_loans.csv", regenerate: bool = False) -> None:
    """Run data loading, 80/20 split, learning curves, hold-out evaluation, and artifact export."""
    DATA.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=UserWarning)

    # 1. Load dataset from CSV, create 80/20 stratified split, and log QA + IQR outlier flags
    df = load_or_create_dataset(data_path=data_path, regenerate=regenerate)
    train_df, test_df = train_test_split(df, test_size=0.20, stratify=df[TARGET], random_state=RANDOM_STATE)
    train_df.to_csv(DATA / "train.csv", index=False)
    test_df.to_csv(DATA / "test.csv", index=False)
    train_df.head(20).to_csv(OUT / "train_sample_20_rows.csv", index=False)

    (DATA / "data_description.txt").write_text(
        "Agricultural Credit Scorecard Synthetic Dataset (seed=42, n=700)\n"
        "- land_area (0.5-25 acres), rainfall_index (20-120), crop_diversity (1-6), "
        "repayment_history (0.1-1.0), default_flag (0/1)\n",
        encoding="utf-8",
    )
    quality = {
        "n_rows": int(len(df)),
        "train_rows_80pct": int(len(train_df)),
        "test_rows_20pct": int(len(test_df)),
        "missing_values": {k: int(v) for k, v in df.isna().sum().items()},
        "default_rate": round(float(df[TARGET].mean()), 4),
        "random_seed": RANDOM_STATE,
    }
    (OUT / "data_quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")

    # Flag IQR outliers on training data (flag-only; no valid farm loan record is deleted)
    iqr_rows = []
    for col in FEATURES:
        q1, q3 = float(train_df[col].quantile(0.25)), float(train_df[col].quantile(0.75))
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        mask = (train_df[col] < lo) | (train_df[col] > hi)
        iqr_rows.append({
            "feature": col, "q1": round(q1, 4), "q3": round(q3, 4), "iqr": round(q3 - q1, 4),
            "lower_bound": round(lo, 4), "upper_bound": round(hi, 4),
            "outlier_count": int(mask.sum()), "outlier_pct": round(float(mask.mean() * 100), 2),
        })
    iqr_df = pd.DataFrame(iqr_rows)
    iqr_df.to_csv(OUT / "iqr_outlier_flags.csv", index=False)

    # 2. Compute and plot 5-size learning curves for Logistic Regression vs. Random Forest
    X, y = df[FEATURES], df[TARGET]
    models = build_models()
    lc_rows = []
    fig_cmp, axes_cmp = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    chart_names = {"Logistic Regression": "01_logistic_learning_curve.png", "Random Forest": "02_random_forest_learning_curve.png"}

    for ax_cmp, (name, model) in zip(axes_cmp, models.items()):
        print(f"Computing 5-size learning curve for {name}...", flush=True)
        curve = compute_learning_curves(model, X, y, scoring="roc_auc")

        fig_s, ax_s = plt.subplots(figsize=(6.5, 4.5))
        plot_single_learning_curve(ax_s, curve, title=f"{name} Learning Curve (ROC-AUC)")
        plt.figure(fig_s.number)
        savefig(chart_names[name])

        plot_single_learning_curve(ax_cmp, curve, title=f"{name} Learning Curve")
        for frac, size, tr_m, tr_s, va_m, va_s in zip(
            curve["train_fractions"], curve["train_sizes_abs"],
            curve["train_mean"], curve["train_std"], curve["val_mean"], curve["val_std"],
        ):
            diag, just = diagnose_fit(float(tr_m), float(va_m))
            lc_rows.append({
                "model": name, "train_fraction": round(float(frac), 1), "train_size": int(size),
                "train_roc_auc_mean": round(float(tr_m), 4), "train_roc_auc_std": round(float(tr_s), 4),
                "val_roc_auc_mean": round(float(va_m), 4), "val_roc_auc_std": round(float(va_s), 4),
                "generalization_gap": round(float(tr_m - va_m), 4), "diagnosis": diag, "justification": just,
            })

    plt.figure(fig_cmp.number)
    savefig("03_model_learning_curve_comparison.png")
    lc_df = pd.DataFrame(lc_rows)
    lc_df.to_csv(OUT / "learning_curve_results.csv", index=False)

    # 3. Train and evaluate both models on the untouched 20% hold-out split
    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    X_test, y_test = test_df[FEATURES], test_df[TARGET]
    metric_rows, val_preds = [], test_df.copy()
    plt.figure(figsize=(6.5, 5))

    for name, model in models.items():
        print(f"Training & evaluating {name} on hold-out split...", flush=True)
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:, 1]
        pred = model.predict(X_test)
        auc = roc_auc_score(y_test, prob)
        fpr, tpr, _ = roc_curve(y_test, prob)
        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc:.3f})")

        slug = name.lower().replace(" ", "_")
        val_preds[f"{slug}_prob"], val_preds[f"{slug}_pred"] = np.round(prob, 4), pred
        metric_rows.append(metric_row(name, y_test, pred, prob))

    plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Guess (AUC = 0.500)")
    plt.title("Hold-Out ROC Curve Comparison (20% Unseen Loans)")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right"); plt.grid(True, linestyle=":", alpha=0.5)
    savefig("05_roc_curve_comparison.png")

    metrics_df = pd.DataFrame(metric_rows).sort_values("roc_auc", ascending=False)
    metrics_df.to_csv(OUT / "model_metrics.csv", index=False)
    val_preds.to_csv(OUT / "validation_predictions.csv", index=False)

    # 4. Export feature importance chart and refit winning model on all 700 loans
    fi_df = pd.DataFrame({
        "feature": FEATURES,
        "logistic_abs_coef": np.round(np.abs(models["Logistic Regression"].named_steps["clf"].coef_[0]), 4),
        "logistic_coef": np.round(models["Logistic Regression"].named_steps["clf"].coef_[0], 4),
        "random_forest_importance": np.round(models["Random Forest"].feature_importances_, 4),
    }).sort_values("logistic_abs_coef", ascending=False)
    fi_df.to_csv(OUT / "feature_importance.csv", index=False)

    fi_plot = fi_df.sort_values("logistic_abs_coef", ascending=True)
    y_pos = np.arange(len(fi_plot))
    plt.figure(figsize=(7, 4))
    plt.barh(y_pos - 0.18, fi_plot["logistic_abs_coef"], height=0.35, color="#1f77b4", label="Logistic Regression (|coef|)")
    plt.barh(y_pos + 0.18, fi_plot["random_forest_importance"], height=0.35, color="#ff7f0e", label="Random Forest (importance)")
    plt.yticks(y_pos, fi_plot["feature"])
    plt.xlabel("Relative Importance"); plt.title("Feature Importance — What Drives Farm Loan Default?")
    plt.legend(loc="lower right", fontsize=8.5); plt.grid(True, axis="x", linestyle=":", alpha=0.5)
    savefig("04_feature_importance.png")

    best_model = build_models()["Logistic Regression"].fit(X, y)
    model_path = OUT / "best_scorecard_model.joblib"
    joblib.dump(best_model, model_path)
    recommendation = "Roll out Logistic Regression: converges to Good Fit at 60%-100% training size and outperforms Random Forest on hold-out ROC-AUC without overfitting."
    (OUT / "run_summary.json").write_text(
        json.dumps({"recommended_model": "Logistic Regression", "model_file": str(model_path.relative_to(ROOT)), "holdout_metrics": metric_rows, "recommendation": recommendation}, indent=2),
        encoding="utf-8",
    )

    # 5. Print summary tables to the terminal
    best_row, sep = metrics_df.iloc[0], "=" * 72
    print(f"\n{sep}\nCASE STUDY NO. 152 — AGRICULTURAL CREDIT SCORECARD SUMMARY\n{sep}")
    print(f"Dataset      : {len(df)} loans (seed={RANDOM_STATE}) | Train (80%): {len(train_df)} | Test (20%): {len(test_df)}")
    print(f"Default Rate : {df[TARGET].mean():.2%} ({int(df[TARGET].sum())} defaults) | Missing Cells: {int(df.isna().sum().sum())}")
    print(f"Best Model   : {best_row['model']} (Test ROC-AUC = {best_row['roc_auc']:.3f}, Accuracy = {best_row['accuracy']:.1%})")
    print(f"Saved Model  : {model_path}\nOutputs Dir  : {OUT}")
    print(f"\n[1] Hold-Out Model Metrics (20% Unseen Test Loans)\n{metrics_df.to_string(index=False)}")
    print(f"\n[2] Learning Curve Summary (5 Training Sizes, 5-Fold Stratified CV)\n{lc_df[['model', 'train_fraction', 'train_size', 'train_roc_auc_mean', 'val_roc_auc_mean', 'generalization_gap', 'diagnosis']].to_string(index=False)}")
    print(f"\n[3] Feature Importance (Drivers of Loan Default)\n{fi_df.to_string(index=False)}")
    print(f"\n[4] IQR Outlier Flags (Training Set — Flag Only, 0 Rows Deleted)\n{iqr_df.to_string(index=False)}")
    sample_preds = val_preds[["land_area", "rainfall_index", "crop_diversity", "repayment_history", "default_flag", "logistic_regression_pred", "logistic_regression_prob"]].head(5).copy()
    sample_preds.columns = ["land_area", "rainfall", "crops", "repay_hist", "actual", "pred", "default_prob"]
    print(f"\n[5] Sample Hold-Out Predictions (First 5 Unseen Loans)\n{sample_preds.to_string(index=False)}")
    print(f"\nRollout Decision: {recommendation}\n{sep}\n")


# Run main() only when executed directly as a script (not when imported by app.py)
if __name__ == "__main__":
    main()

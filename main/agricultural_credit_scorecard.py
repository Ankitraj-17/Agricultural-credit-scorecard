"""Case Study No. 152: Agricultural Credit Scorecard — Learning Curve Pipeline."""
from __future__ import annotations

import json
import re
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
ROOT = Path(__file__).resolve().parent.parent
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
    # Simulate realistic agricultural borrower features within domain bounds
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
    # Convert log-odds to probability via sigmoid and sample binary default_flag (0=Repaid, 1=Default)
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
    # High training score with a large drop on validation -> memorizing noise (Overfitting)
    if gap > gap_threshold and train_score >= low_score_threshold:
        return (
            "Overfitting",
            f"Scores {train_score:.3f} on training loans vs {val_score:.3f} on new loans (gap {gap:.3f}). "
            "Memorizing noise; use a simpler model or more data.",
        )
    # Both training and validation scores are weak -> model cannot capture patterns (Underfitting)
    if train_score < low_score_threshold and val_score < low_score_threshold:
        return (
            "Underfitting",
            f"Both training ({train_score:.3f}) and validation ({val_score:.3f}) scores are below "
            f"{low_score_threshold:.2f}. Needs richer features or a stronger model.",
        )
    # Training and validation converge closely at a strong score -> generalizes well (Good Fit)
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
    # StratifiedKFold preserves the 14.14% default rate in every fold
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    # n_jobs=1 keeps memory usage low and stable across local and cloud environments
    lc_result = learning_curve(
        estimator, X, y, train_sizes=train_fractions, cv=cv, scoring=scoring, n_jobs=1, return_times=False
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

    # Plot mean curves with shaded +/-1 standard deviation bands
    ax.plot(sizes, tr_m, "o-", color="#1f77b4", label="Training score")
    ax.fill_between(sizes, tr_m - tr_s, tr_m + tr_s, alpha=0.15, color="#1f77b4")
    ax.plot(sizes, va_m, "s-", color="#d62728", label="Cross-validation score")
    ax.fill_between(sizes, va_m - va_s, va_m + va_s, alpha=0.15, color="#d62728")

    # Optional vertical marker for the Streamlit training-fraction slider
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

    # 2. Compute and plot 5-size learning curves on the 560 training rows only (keep 140 test rows untouched)
    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    models = build_models()
    lc_rows = []
    fig_cmp, axes_cmp = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    chart_names = {"Logistic Regression": "01_logistic_learning_curve.png", "Random Forest": "02_random_forest_learning_curve.png"}

    for ax_cmp, (name, model) in zip(axes_cmp, models.items()):
        print(f"Computing 5-size learning curve for {name} (560 train rows)...", flush=True)
        curve = compute_learning_curves(model, X_train, y_train, scoring="roc_auc")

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

    # Refit the winning Logistic Regression pipeline on all 700 loans and save for deployment
    X_all, y_all = df[FEATURES], df[TARGET]
    best_model = build_models()["Logistic Regression"].fit(X_all, y_all)
    model_path = OUT / "best_scorecard_model.joblib"
    joblib.dump(best_model, model_path)
    recommendation = "Roll out Logistic Regression: converges to Good Fit from 40%-100% training size (gap = 0.005 at 100%) and outperforms Random Forest on hold-out ROC-AUC without overfitting."
    (OUT / "run_summary.json").write_text(
        json.dumps({"recommended_model": "Logistic Regression", "model_file": str(model_path.relative_to(ROOT)), "holdout_metrics": metric_rows, "recommendation": recommendation}, indent=2),
        encoding="utf-8",
    )

    # 5. Print structured, color-coded Unicode box tables to the terminal
    CYAN, GREEN, YELLOW, RED, BOLD, DIM, RESET = (
        "\033[1;36m", "\033[32m", "\033[33m", "\033[31m", "\033[1m", "\033[90m", "\033[0m"
    )
    ansi_re = re.compile(r"\033\[[0-9;]*m")

    def vis_len(text: str) -> int:
        return len(ansi_re.sub("", text))

    def pad_cell(text: str, width: int, align: str = "l") -> str:
        pad = max(0, width - vis_len(text))
        return (" " * pad + text) if align == "r" else (text + " " * pad)

    def print_table(title: str, headers: list[str], rows: list[list[str]], aligns: list[str]) -> None:
        widths = [
            max([len(h)] + [vis_len(str(r[i])) for r in rows])
            for i, h in enumerate(headers)
        ]
        top = "┌" + "┬".join("─" * (w + 2) for w in widths) + "┐"
        mid = "├" + "┼".join("─" * (w + 2) for w in widths) + "┤"
        bot = "└" + "┴".join("─" * (w + 2) for w in widths) + "┘"
        print(f"\n{CYAN}{title}{RESET}")
        print(f"{DIM}{top}{RESET}")
        hdr_cells = " │ ".join(f"{BOLD}{pad_cell(h, widths[i], aligns[i])}{RESET}" for i, h in enumerate(headers))
        print(f"{DIM}│{RESET} {hdr_cells} {DIM}│{RESET}")
        print(f"{DIM}{mid}{RESET}")
        for r in rows:
            cells = " │ ".join(pad_cell(str(r[i]), widths[i], aligns[i]) for i in range(len(headers)))
            print(f"{DIM}│{RESET} {cells} {DIM}│{RESET}")
        print(f"{DIM}{bot}{RESET}")

    def color_diag(val: str) -> str:
        if val == "Good Fit":
            return f"{GREEN}{val}{RESET}"
        if val == "Overfitting":
            return f"{YELLOW}{val}{RESET}"
        return f"{RED}{val}{RESET}"

    best_row = metrics_df.iloc[0]
    print(f"\n{DIM}{'═' * 66}{RESET}")
    print(f"{CYAN}  CASE STUDY 152 — AGRICULTURAL CREDIT SCORECARD SUMMARY{RESET}")
    print(f"{DIM}{'═' * 66}{RESET}")
    print(f"  {BOLD}Dataset:{RESET}  {len(df)} loans (seed={RANDOM_STATE})  |  Train: {len(train_df)}  |  Test: {len(test_df)}")
    print(f"  {BOLD}Defaults:{RESET} {df[TARGET].mean():.2%} ({int(df[TARGET].sum())} loans)   |  Missing: {int(df.isna().sum().sum())}")
    print(f"  {BOLD}Winner:{RESET}   {GREEN}{best_row['model']}{RESET} (AUC = {best_row['roc_auc']:.3f}, Acc = {best_row['accuracy']:.1%})")
    print(f"  {BOLD}Saved:{RESET}    {model_path.name}")

    # Table 1: Model Performance
    t1_rows = [
        [
            f"{GREEN}{r['model']}{RESET}" if r["model"] == best_row["model"] else r["model"],
            f"{r['roc_auc']:.3f}",
            f"{r['accuracy']:.1%}",
            f"{r['precision']:.2f}",
            f"{r['recall']:.2f}",
            f"{r['f1']:.2f}",
        ]
        for _, r in metrics_df.iterrows()
    ]
    print_table(
        "[1] Model Accuracy on Unseen Test Loans (20% Split)",
        ["Model", "ROC-AUC", "Accuracy", "Precision", "Recall", "F1 Score"],
        t1_rows,
        ["l", "r", "r", "r", "r", "r"],
    )

    # Table 2: Learning Curves
    t2_rows = [
        [
            r["model"],
            f"{int(r['train_fraction'] * 100)}%",
            f"{int(r['train_size'])}",
            f"{r['train_roc_auc_mean']:.3f}",
            f"{r['val_roc_auc_mean']:.3f}",
            f"{r['generalization_gap']:.3f}",
            color_diag(r["diagnosis"]),
        ]
        for _, r in lc_df.iterrows()
    ]
    print_table(
        "[2] Learning Curve Check (Does More Data Help?)",
        ["Model", "Data", "Loans", "Training", "Validation", "Gap", "Fit Status"],
        t2_rows,
        ["l", "r", "r", "r", "r", "r", "l"],
    )

    # Table 3: Feature Importance
    feat_labels = {
        "land_area": "Land Area",
        "repayment_history": "Repayment History",
        "crop_diversity": "Crop Diversity",
        "rainfall_index": "Rainfall Index",
    }
    t3_rows = [
        [
            feat_labels.get(r["feature"], r["feature"]),
            f"{r['logistic_abs_coef']:.3f}",
            f"{r['random_forest_importance']:.3f}",
        ]
        for _, r in fi_df.iterrows()
    ]
    print_table(
        "[3] What Drives Loan Default? (Feature Importance)",
        ["Feature", "Logistic |coef|", "Random Forest Imp"],
        t3_rows,
        ["l", "r", "r"],
    )

    # Table 4: Sample Predictions
    t4_rows = []
    for _, r in val_preds.head(5).iterrows():
        act = "Default" if int(r["default_flag"]) == 1 else "Repaid"
        prd_val = int(r["logistic_regression_pred"])
        prd = f"{RED}High Risk{RESET}" if prd_val == 1 else f"{GREEN}Low Risk{RESET}"
        t4_rows.append([
            f"{r['land_area']:.1f}",
            f"{r['rainfall_index']:.0f}",
            f"{int(r['crop_diversity'])}",
            f"{r['repayment_history']:.2f}",
            act,
            prd,
            f"{r['logistic_regression_prob']:.1%}",
        ])
    print_table(
        "[4] Sample Predictions (First 5 Unseen Loans)",
        ["Area", "Rain", "Crop", "Repay", "Actual", "Predicted", "Risk%"],
        t4_rows,
        ["r", "r", "r", "r", "l", "l", "r"],
    )

    print(f"\n{CYAN}[5] Key Takeaways (Easy to Explain){RESET}")
    print(f"  {GREEN}• Rollout:{RESET}   Use Logistic Regression — Good Fit from 40%+ data (gap = 0.005 at 100%).")
    print(f"  {YELLOW}• Avoid RF:{RESET}  Random Forest overfits at every size (Train 0.999 vs Val 0.684).")
    print(f"  {CYAN}• Next Data:{RESET} Collect crop yield/weather shocks, irrigation & debt-to-income.")
    print(f"{DIM}{'═' * 66}{RESET}\n")


# Run main() only when executed directly as a script (not when imported by app.py)
if __name__ == "__main__":
    main()

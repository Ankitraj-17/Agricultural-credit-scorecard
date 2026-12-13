"""Agricultural Credit Scorecard — Clean Centered Streamlit App."""

import gc
import io
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from main.agricultural_credit_scorecard import (
    FEATURES,
    TARGET,
    TRAIN_FRACTIONS,
    build_models,
    compute_learning_curves,
    diagnose_fit,
    plot_single_learning_curve,
)

st.set_page_config(
    page_title="Farm Loan Risk Predictor",
    page_icon="🌾",
    layout="wide",
)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "farm_loans.csv"
TRAIN_PATH = PROJECT_DIR / "data" / "train.csv"
MODEL_PATH = PROJECT_DIR / "outputs" / "best_scorecard_model.joblib"
LC_CSV_PATH = PROJECT_DIR / "outputs" / "learning_curve_all_metrics.csv"
CHARTS_DIR = PROJECT_DIR / "outputs" / "charts"


@st.cache_data(max_entries=2)
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data(max_entries=3)
def get_learning_curves(scoring: str):
    # Use precomputed results for instant switching and minimal Streamlit Cloud RAM/CPU
    if LC_CSV_PATH.exists():
        lc_df = pd.read_csv(LC_CSV_PATH)
        sub_metric = lc_df[lc_df["scoring"] == scoring]
        if not sub_metric.empty:
            curves = {}
            for name in ["Logistic Regression", "Random Forest"]:
                sub = sub_metric[sub_metric["model"] == name].sort_values("train_fraction")
                curves[name] = {
                    "train_fractions": sub["train_fraction"].to_numpy(dtype=float),
                    "train_sizes_abs": sub["train_size"].to_numpy(dtype=int),
                    "train_mean": sub["train_mean"].to_numpy(dtype=float),
                    "train_std": sub["train_std"].to_numpy(dtype=float),
                    "val_mean": sub["val_mean"].to_numpy(dtype=float),
                    "val_std": sub["val_std"].to_numpy(dtype=float),
                }
            return curves

    train_df = pd.read_csv(TRAIN_PATH) if TRAIN_PATH.exists() else load_data()
    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    models = build_models(random_state=42)
    return {
        name: compute_learning_curves(
            model, X_train, y_train, train_fractions=TRAIN_FRACTIONS, cv_splits=5, scoring=scoring
        )
        for name, model in models.items()
    }


@st.cache_resource
def get_scorecard_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    df = load_data()
    model = build_models(random_state=42)["Logistic Regression"]
    model.fit(df[FEATURES], df[TARGET])
    return model


def main() -> None:
    st.title("Learning Curve Explorer — Agricultural Credit Scorecard")
    st.write(
        "Compare Logistic Regression vs. Random Forest across 5 training sizes to see whether "
        "the rural bank needs more data or a simpler model."
    )

    k1, k2, k3 = st.columns(3)
    k1.metric("Dataset", "700 Farm Loans", "14.1% default rate", delta_color="off")
    k2.metric("Recommended Model", "Logistic Regression", "0.735 Test ROC-AUC", delta_color="off")
    k3.metric("Test Accuracy", "86.4%", "140 unseen loans", delta_color="off")

    # --- 1. Case Study 152: Learning Curve Explorer (Front & Center) ---
    with st.container(border=True):
        st.subheader("Model Comparison & Fit Diagnosis")
        st.caption(
            "Adjust the training fraction to see whether Logistic Regression or Random Forest "
            "is underfitting, overfitting, or a good fit."
        )

        c1, c2 = st.columns([2, 1])
        with c1:
            train_fraction = st.slider(
                "Training fraction",
                min_value=0.2,
                max_value=1.0,
                value=0.6,
                step=0.2,
            )
        with c2:
            scoring_metric = st.selectbox(
                "Metric",
                options=["roc_auc", "accuracy", "f1"],
                index=0,
                format_func=lambda m: {"roc_auc": "ROC-AUC", "accuracy": "Accuracy", "f1": "F1 Score"}[m],
            )

        curves = get_learning_curves(scoring_metric)
        frac_idx = int(np.argmin(np.abs(TRAIN_FRACTIONS - train_fraction)))
        ylabel = {"roc_auc": "ROC-AUC", "accuracy": "Accuracy", "f1": "F1 Score"}[scoring_metric]

        plt.style.use("dark_background")
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=100, sharey=True)
        fig.patch.set_facecolor("#0E1117")
        for ax, (model_name, curve_data) in zip(axes, curves.items()):
            ax.set_facecolor("#0E1117")
            plot_single_learning_curve(
                ax,
                curve_data,
                title=model_name,
                ylabel=ylabel,
                highlight_idx=frac_idx,
            )
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        gc.collect()

        d1, d2 = st.columns(2)
        for col, model_name in zip([d1, d2], ["Logistic Regression", "Random Forest"]):
            curve = curves[model_name]
            tr_mean = float(curve["train_mean"][frac_idx])
            va_mean = float(curve["val_mean"][frac_idx])
            low_thresh = 0.20 if scoring_metric == "f1" else 0.72
            diagnosis, justification = diagnose_fit(tr_mean, va_mean, low_score_threshold=low_thresh)
            with col:
                st.markdown(f"**{model_name}** (`Train {tr_mean:.3f}` | `Val {va_mean:.3f}`)")
                if diagnosis == "Good Fit":
                    st.success(f"**{diagnosis}**")
                elif diagnosis == "Overfitting":
                    st.warning(f"**{diagnosis}**")
                else:
                    st.error(f"**{diagnosis}**")
                st.write(f"**Diagnosis:** **{diagnosis}** — {justification}")

        st.info(
            "**Rollout Decision:** Prefer **Logistic Regression** (reaches Good Fit from 40%–100% data, `gap = 0.005` at 100%; "
            "Random Forest overfits at every size). **Prototype Limitation:** Test recall on defaults is **15%** (F1 = **24%**, Accuracy = **86.43%**), "
            "so threshold tuning, richer features (crop yield/weather shocks, irrigation/soil quality, debt-to-income), and real-world validation are needed before live lending."
        )

    # --- 2. Farm Loan Risk Predictor ---
    st.write("")
    with st.form("loan_details_form", border=True):
        st.subheader("Farm loan risk predictor")
        st.caption(
            "Input ranges match the synthetic dataset (0.5–25 acres, 20–120 rainfall, 1–6 crops, 0.10–1.00 repayment). "
            "Academic prototype only."
        )

        col1, col2 = st.columns(2)
        with col1:
            land_area = st.number_input(
                "Land area (acres, 0.5–25.0)",
                min_value=0.5,
                max_value=25.0,
                value=3.5,
                step=0.5,
            )
            crop_diversity = st.number_input(
                "Crop diversity (1–6 crops)",
                min_value=1,
                max_value=6,
                value=2,
                step=1,
            )
        with col2:
            rainfall_index = st.number_input(
                "Rainfall index (20–120)",
                min_value=20.0,
                max_value=120.0,
                value=75.0,
                step=1.0,
            )
            repayment_history = st.number_input(
                "Repayment history (0.10–1.00)",
                min_value=0.10,
                max_value=1.00,
                value=0.80,
                step=0.05,
            )

        submitted = st.form_submit_button("Predict loan risk", type="primary")

    model = get_scorecard_model()
    if submitted:
        sample = pd.DataFrame(
            [
                {
                    "land_area": land_area,
                    "rainfall_index": rainfall_index,
                    "crop_diversity": crop_diversity,
                    "repayment_history": repayment_history,
                }
            ]
        )
        prob_default = float(model.predict_proba(sample)[0, 1])
        pred_flag = int(model.predict(sample)[0])

        st.subheader("Predicted risk")
        if pred_flag == 1:
            st.error(f"High Risk — {prob_default:.1%} chance of default (Manual review recommended)")
        else:
            st.info(f"Predicted Low Risk — Further Review Recommended ({prob_default:.1%} chance of default)")

    # --- 3. Saved Evaluation Charts (outputs/charts) ---
    st.write("")
    with st.container(border=True):
        st.subheader("Model Evaluation Charts")
        st.caption("Pre-generated evaluation charts from outputs/charts/.")
        roc_img = CHARTS_DIR / "05_roc_curve_comparison.png"
        fi_img = CHARTS_DIR / "04_feature_importance.png"
        c_left, c_right = st.columns(2)
        if roc_img.exists():
            c_left.image(str(roc_img), caption="Hold-Out ROC Curve Comparison (140 Unseen Loans)", width="stretch")
        if fi_img.exists():
            c_right.image(str(fi_img), caption="Feature Importance — What Drives Farm Loan Default?", width="stretch")

        with st.expander("View Individual Saved Learning Curve Charts"):
            lc1, lc2 = st.columns(2)
            p1 = CHARTS_DIR / "01_logistic_learning_curve.png"
            p2 = CHARTS_DIR / "02_random_forest_learning_curve.png"
            p3 = CHARTS_DIR / "03_model_learning_curve_comparison.png"
            if p1.exists():
                lc1.image(str(p1), caption="Logistic Regression Learning Curve", width="stretch")
            if p2.exists():
                lc2.image(str(p2), caption="Random Forest Learning Curve", width="stretch")
            if p3.exists():
                st.image(str(p3), caption="Side-by-Side Learning Curve Comparison", width="stretch")

    # --- 4. Optional Extras (Rollout Summary & Batch Scoring) ---
    with st.expander("Batch CSV scoring & rollout summary"):
        st.markdown(
            "**Rollout Recommendation:** Use **Logistic Regression** (simpler regularized model). "
            "It reaches a **Good Fit** once 40%+ of the training data (~179+ loans per fold) is available (`gap = 0.005` at 100%), while Random Forest overfits at every size. "
            "Additional data that would help most: **crop yield/weather shocks**, **irrigation/soil quality**, and **debt-to-income ratio**."
        )
        batch_file = st.file_uploader("Upload CSV of farm loans to score", type=["csv"])
        if batch_file is not None:
            batch_df = pd.read_csv(batch_file)
            missing = [c for c in FEATURES if c not in batch_df.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                probs = model.predict_proba(batch_df[FEATURES])[:, 1]
                out_df = batch_df.copy()
                out_df["default_probability"] = np.round(probs, 4)
                out_df["predicted_risk"] = np.where(probs >= 0.5, "High Risk", "Predicted Low Risk — Further Review Recommended")
                st.dataframe(out_df.head(50), width="stretch")
                st.download_button(
                    "Download scored CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="scored_farm_loans.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()

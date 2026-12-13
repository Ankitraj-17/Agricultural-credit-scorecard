#!/usr/bin/env python3
"""Predict farm loan default risk from the saved scorecard model and supplied loan details."""

import argparse
from pathlib import Path
import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "outputs" / "best_scorecard_model.joblib"


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate farm loan default risk using the saved scorecard.")
    parser.add_argument("--land-area", type=float, default=3.5, help="Farm land area in acres (default: 3.5)")
    parser.add_argument("--rainfall-index", type=float, default=75.0, help="Seasonal rainfall index, 20-120 (default: 75.0)")
    parser.add_argument("--crop-diversity", type=int, default=2, help="Number of distinct crops grown, 1-6 (default: 2)")
    parser.add_argument("--repayment-history", type=float, default=0.80, help="On-time repayment score, 0.10-1.00 (default: 0.80)")
    args = parser.parse_args()

    row = pd.DataFrame(
        [
            {
                "land_area": args.land_area,
                "rainfall_index": args.rainfall_index,
                "crop_diversity": args.crop_diversity,
                "repayment_history": args.repayment_history,
            }
        ]
    )

    model = joblib.load(MODEL)
    prob_default = float(model.predict_proba(row)[0, 1])
    pred_flag = int(model.predict(row)[0])
    risk_label = "HIGH RISK — Manual Review / Reject" if pred_flag == 1 else "Predicted Low Risk — Further Review Recommended"

    print(f"Predicted default probability: {prob_default:.1%}")
    print(f"Scorecard decision: {risk_label}")


if __name__ == "__main__":
    main()

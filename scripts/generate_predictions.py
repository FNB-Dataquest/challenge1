"""Generate precomputed predictions CSV for the app presentation mode.

Saves to `data/predictions.csv` with columns:
- applicant_id_hash
- application_date
- set
- y_true
- y_pred

Usage:
    python scripts/generate_predictions.py
"""

from fnb_dataquest.data import load_data
from fnb_dataquest.model import train_model
import pandas as pd
import os

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "loan_book.csv")
OUT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "predictions.csv")


def main():
    df = load_data(DATA_PATH)
    # basic parse
    df = df.copy()
    if "application_date" in df.columns:
        df["application_date"] = pd.to_datetime(
            df["application_date"], errors="coerce"
        ).dt.date.astype(str)

    if "set" not in df.columns:
        raise SystemExit("Dataset missing 'set' column; cannot split train/test")

    train_df = df[df["set"] == "train"].copy()
    test_df = df[df["set"] == "test"].copy()

    # call model training pipeline
    model_v5, X_train_v5, X_test_v5, y_test, y_pred_v5, feats, auc_history = train_model(
        train_df, test_df
    )

    preds = test_df.reset_index(drop=True).copy()
    try:
        preds["y_true"] = pd.Series(y_test).reset_index(drop=True).values
    except Exception:
        preds["y_true"] = list(y_test)
    preds["y_pred"] = list(y_pred_v5)

    # select minimal columns to save
    out = preds[
        [
            c
            for c in ["applicant_id_hash", "application_date", "set", "y_true", "y_pred"]
            if c in preds.columns
        ]
    ]
    out.to_csv(OUT_PATH, index=False)
    print(f"Saved predictions to {OUT_PATH}")


if __name__ == "__main__":
    main()

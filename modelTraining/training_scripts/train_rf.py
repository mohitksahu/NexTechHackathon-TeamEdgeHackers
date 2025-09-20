"""
train_rf.py - Script to train Random Forest on CIC-IDS2017 splits
Saves:
 - random_forest.joblib
 - rf_scaler.joblib
 - rf_label_encoder.joblib
"""

import os
import pandas as pd
from models.rf_model import train_random_forest   # fixed relative import for script execution
from preprocessing.utils import ensure_dir


def main():
    target_col = "Label"   # Adjust if your dataset has a different target column
    splits_dir = os.path.join("data", "splits")
    export_dir = "exports"

    ensure_dir(export_dir)

    # Load training data
    train_path = os.path.join(splits_dir, "train.csv")
    df_train = pd.read_csv(train_path)

    print(f"[INFO] Loaded training data: {df_train.shape}")

    # Train and save model (multi-class RF + scaler + label encoder)
    train_random_forest(df_train, target_col=target_col, out_dir=export_dir)


if __name__ == "__main__":
    main()

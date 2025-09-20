"""
train_autoencoder.py - Script to train Autoencoder on CIC-IDS2017 benign traffic
Saves:
 - autoencoder.h5
 - ae_scaler.joblib
 - thresholds.json
"""

import os
import pandas as pd
from models.autoencoder_model import train_autoencoder
from preprocessing.utils import ensure_dir


def main():
    splits_dir = os.path.join("data", "splits")
    export_dir = "exports"

    ensure_dir(export_dir)

    # Load training data
    train_path = os.path.join(splits_dir, "train.csv")
    df_train = pd.read_csv(train_path)

    print(f"[INFO] Loaded training data: {df_train.shape}")

    # Ensure target column exists and is consistent
    target_col = "Label"
    if target_col not in df_train.columns:
        raise ValueError(f"Target column '{target_col}' not found in training data.")

    # Filter only benign samples
    df_benign = df_train[df_train[target_col] == "BENIGN"].copy()

    # Separate features and label
    X_benign = df_benign.drop(columns=[target_col])
    y_benign = df_benign[target_col]

    # Train autoencoder on features only
    train_autoencoder(X_benign, out_dir=export_dir, epochs=20, batch_size=32)

    print(f"[INFO] Autoencoder training completed. Models saved in: {export_dir}")


if __name__ == "__main__":
    main()

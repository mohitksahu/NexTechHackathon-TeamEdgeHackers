"""
feature_selection.py - Feature reduction, scaling, and encoding
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from .utils import save_joblib, ensure_dir


def encode_labels(df: pd.DataFrame, target_col: str, out_dir: str):
    """
    Encode target labels into numeric values and save encoder.
    """
    ensure_dir(out_dir)

    encoder = LabelEncoder()
    df[target_col] = encoder.fit_transform(df[target_col])

    save_joblib(encoder, f"{out_dir}/rf_label_encoder.joblib")
    print("✅ Label encoder saved")

    return df, encoder


def scale_features(X: pd.DataFrame, out_dir: str, prefix="rf"):
    """
    Scale features using StandardScaler and save scaler.
    """
    ensure_dir(out_dir)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    save_joblib(scaler, f"{out_dir}/{prefix}_scaler.joblib")
    print(f"✅ {prefix} scaler saved")

    return pd.DataFrame(X_scaled, columns=X.columns)


def prepare_features(df: pd.DataFrame, target_col: str, out_dir: str, prefix="rf"):
    """
    Apply encoding and scaling to dataset.
    Returns X_scaled_df, y ready for training.
    """
    # Encode labels
    df, encoder = encode_labels(df, target_col, out_dir)

    # Separate features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Scale features
    X_scaled_df = scale_features(X, out_dir, prefix=prefix)

    return X_scaled_df, y

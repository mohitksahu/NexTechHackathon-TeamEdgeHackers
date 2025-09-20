"""
preprocess.py - Cleans raw CIC-IDS2017 data → feature-engineered CSV
"""

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from .utils import ensure_dir


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform basic cleaning on the dataset:
    - Remove duplicates
    - Replace inf/nan with 0
    - Drop columns with all NaN
    """
    df = df.drop_duplicates()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.fillna(0)
    df = df.dropna(axis=1, how="all")
    return df


def split_and_save(df: pd.DataFrame, target_col: str, out_dir: str, test_size=0.2, val_size=0.1):
    """
    Split the dataset into train, validation, and test sets and save them.
    """
    ensure_dir(out_dir)

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataframe columns.")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Train/test split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    # Validation/test split
    val_ratio = val_size / (1 - test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=42, stratify=y_temp
    )

    # Re-combine and reset index to avoid misalignment
    train_df = pd.concat([X_train.reset_index(drop=True), y_train.reset_index(drop=True)], axis=1)
    val_df = pd.concat([X_val.reset_index(drop=True), y_val.reset_index(drop=True)], axis=1)
    test_df = pd.concat([X_test.reset_index(drop=True), y_test.reset_index(drop=True)], axis=1)

    train_df.to_csv(os.path.join(out_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(out_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(out_dir, "test.csv"), index=False)

    print(f"✅ Data split into train/val/test and saved in {out_dir}")


def preprocess_raw_data(raw_path: str, target_col: str, processed_dir: str, splits_dir: str):
    """
    Main preprocessing pipeline:
    1. Load raw CSV
    2. Clean data
    3. Save cleaned dataset
    4. Split into train/val/test
    """
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw file not found: {raw_path}")

    df = pd.read_csv(raw_path)
    print(f"Loaded raw data: {df.shape}")

    df = clean_data(df)
    print(f"Cleaned data: {df.shape}")

    ensure_dir(processed_dir)
    processed_path = os.path.join(processed_dir, "processed_data.csv")
    df.to_csv(processed_path, index=False)
    print(f"Processed data saved at: {processed_path}")

    ensure_dir(splits_dir)
    split_and_save(df, target_col, splits_dir)


def main():
    """
    Default entry point for module execution.
    Looks for a CSV file at data/raw/*.csv (prefers raw.csv), then runs preprocessing.
    """
    raw_dir = os.path.join("data", "raw")
    processed_dir = os.path.join("data", "processed")
    splits_dir = os.path.join("data", "splits")
    target_col = "Label"

    # find raw csv
    preferred = os.path.join(raw_dir, "raw.csv")
    if os.path.exists(preferred):
        raw_path = preferred
    else:
        # pick first csv in raw_dir
        csv_files = [f for f in os.listdir(raw_dir) if f.lower().endswith(".csv")] if os.path.isdir(raw_dir) else []
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {raw_dir}. Place CIC-IDS2017 CSVs there.")
        raw_path = os.path.join(raw_dir, csv_files[0])

    preprocess_raw_data(raw_path, target_col=target_col, processed_dir=processed_dir, splits_dir=splits_dir)


if __name__ == "__main__":
    main()

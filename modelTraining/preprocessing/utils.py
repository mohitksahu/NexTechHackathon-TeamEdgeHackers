# Helpers for preprocessing
"""
utils.py - Helper functions for preprocessing and training
"""

import os
import json
import joblib
import pandas as pd


def save_json(data: dict, filepath: str):
    """Save dictionary as JSON."""
    with open(filepath, "w") as f:
        json.dump(data, f, indent=4)


def load_json(filepath: str) -> dict:
    """Load JSON file."""
    with open(filepath, "r") as f:
        return json.load(f)


def save_joblib(obj, filepath: str):
    """Save object using joblib."""
    joblib.dump(obj, filepath)


def load_joblib(filepath: str):
    """Load object saved with joblib."""
    return joblib.load(filepath)


def ensure_dir(path: str):
    """Create directory if it doesn’t exist."""
    if not os.path.exists(path):
        os.makedirs(path)


def load_csv(filepath: str) -> pd.DataFrame:
    """Load CSV safely."""
    return pd.read_csv(filepath)

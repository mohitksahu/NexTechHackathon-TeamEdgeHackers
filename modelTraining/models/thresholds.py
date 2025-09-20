# Calculates optimal reconstruction threshold
"""
thresholds.py - Calculate optimal reconstruction threshold for Autoencoder
"""

import os
import numpy as np
from sklearn.metrics import roc_auc_score
from ..preprocessing.utils import save_json, ensure_dir


def calculate_threshold(model, X_scaled, y_true, out_dir: str):
    """
    Calculate reconstruction error threshold.
    - Uses mean + 3*std of reconstruction errors on benign class
    - Saves threshold to JSON
    """
    ensure_dir(out_dir)

    X_pred = model.predict(X_scaled)
    errors = np.mean(np.square(X_scaled - X_pred), axis=1)

    # Assume benign = class 0
    benign_errors = errors[y_true == 0]
    threshold = np.mean(benign_errors) + 3 * np.std(benign_errors)

    threshold_data = {"threshold": float(threshold)}
    save_json(threshold_data, os.path.join(out_dir, "thresholds.json"))

    print(f"✅ Threshold calculated and saved: {threshold:.6f}")

    return threshold

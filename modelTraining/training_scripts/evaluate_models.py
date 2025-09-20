# Evaluation (accuracy, ROC, confusion matrix, etc.)
"""
evaluate_models.py - Evaluate Random Forest and Autoencoder models
"""

import os
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from ..preprocessing.utils import load_joblib, load_json
from tensorflow import keras


def evaluate_random_forest(test_path: str, target_col="Label", export_dir="exports"):
    """
    Evaluate Random Forest classifier
    """
    df_test = pd.read_csv(test_path)
    X = df_test.drop(columns=[target_col])
    y = df_test[target_col]

    model = load_joblib(os.path.join(export_dir, "random_forest.joblib"))
    scaler = load_joblib(os.path.join(export_dir, "rf_scaler.joblib"))
    encoder = load_joblib(os.path.join(export_dir, "rf_label_encoder.joblib"))

    X_scaled = scaler.transform(X)

    y_pred = model.predict(X_scaled)
    print("✅ Random Forest Evaluation")
    print(classification_report(y, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y, y_pred))


def evaluate_autoencoder(test_path: str, target_col="Label", export_dir="exports"):
    """
    Evaluate Autoencoder with reconstruction error
    """
    df_test = pd.read_csv(test_path)
    X = df_test.drop(columns=[target_col])
    y_true = df_test[target_col].values

    model = keras.models.load_model(os.path.join(export_dir, "autoencoder.h5"))
    scaler = load_joblib(os.path.join(export_dir, "ae_scaler.joblib"))
    threshold_data = load_json(os.path.join(export_dir, "thresholds.json"))
    threshold = threshold_data["threshold"]

    X_scaled = scaler.transform(X)
    X_pred = model.predict(X_scaled)
    errors = np.mean(np.square(X_scaled - X_pred), axis=1)

    y_pred = (errors > threshold).astype(int)

    print("✅ Autoencoder Evaluation")
    print(classification_report(y_true, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))
    print("ROC-AUC:", roc_auc_score(y_true, errors))


def main():
    splits_dir = os.path.join("data", "splits")
    test_path = os.path.join(splits_dir, "test.csv")

    evaluate_random_forest(test_path)
    evaluate_autoencoder(test_path)


if __name__ == "__main__":
    main()

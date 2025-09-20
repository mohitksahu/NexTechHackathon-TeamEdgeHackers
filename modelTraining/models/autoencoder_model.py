# Autoencoder training logic
"""
autoencoder_model.py - Autoencoder training and saving
"""

import os
import numpy as np
import pandas as pd
from tensorflow import keras
from sklearn.metrics import mean_squared_error
from preprocessing.feature_selection import scale_features
from preprocessing.utils import ensure_dir, save_joblib


def build_autoencoder(input_dim: int, encoding_dim=32):
    """
    Build a simple dense autoencoder model.
    """
    input_layer = keras.layers.Input(shape=(input_dim,))
    encoded = keras.layers.Dense(encoding_dim, activation="relu")(input_layer)
    decoded = keras.layers.Dense(input_dim, activation="linear")(encoded)

    autoencoder = keras.models.Model(inputs=input_layer, outputs=decoded)
    autoencoder.compile(optimizer="adam", loss="mse")
    return autoencoder


def train_autoencoder(df: pd.DataFrame, out_dir: str, epochs=20, batch_size=32, prefix="ae"):
    """
    Train Autoencoder for anomaly detection.
    """
    ensure_dir(out_dir)

    # Scale features
    X = df.copy()
    X_scaled = scale_features(X, out_dir, prefix=prefix)

    # Build and train model
    input_dim = X_scaled.shape[1]
    model = build_autoencoder(input_dim=input_dim)

    model.fit(
        X_scaled,
        X_scaled,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        validation_split=0.1,
        verbose=1,
    )

    # Save model
    model_path = os.path.join(out_dir, "autoencoder.h5")
    model.save(model_path)
    print(f"✅ Autoencoder saved at {model_path}")

    return model, X_scaled

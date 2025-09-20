import tensorflow as tf
from tensorflow import keras
from keras.models import load_model
import pandas as pd
import joblib
import numpy as np
import warnings
import time
import os
import json

# Suppress harmless warnings from scikit-learn and TensorFlow
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)
np.set_printoptions(suppress=True)

# --- CONFIGURATION ---
# Load the dynamically determined threshold from the training exports
try:
    THRESHOLD_PATH = os.path.join("exports", "thresholds.json")
    with open(THRESHOLD_PATH, "r") as f:
        thresholds = json.load(f)
    RECONSTRUCTION_THRESHOLD = thresholds.get("autoencoder", 0.9)
except FileNotFoundError:
    print("Warning: 'exports/thresholds.json' not found. Using default threshold of 0.9")
    RECONSTRUCTION_THRESHOLD = 0.9

# --- STAGE 1 & 2 PROCESSING FUNCTIONS ---

def process_traffic_flow(flow_data, rf_tools, ae_tools):
    """
    Processes a single traffic flow using the two-stage hybrid model.
    
    Args:
        flow_data (np.array): A single row of network features.
        rf_tools (tuple): A tuple containing the loaded Random Forest model, scaler, and label encoder.
        ae_tools (tuple): A tuple containing the loaded Autoencoder model and its specific scaler.

    Returns:
        str: A string describing the prediction result.
    """
    rf_model, scaler, label_encoder = rf_tools
    autoencoder, autoencoder_scaler = ae_tools

    # --- Stage 1: Fast Classification with Random Forest ---
    try:
        flow_scaled_rf = scaler.transform(flow_data)
        prediction_num = rf_model.predict(flow_scaled_rf)
        prediction_label = label_encoder.inverse_transform(prediction_num)[0]
    except Exception as e:
        return f"Error in Stage 1 processing: {e}"

    # --- Stage 2: Decision Point and Autoencoder Check ---
    if prediction_label != 'BENIGN':
        return f"ALERT! Known threat detected by Random Forest: [ {prediction_label} ]"
    else:
        try:
            flow_scaled_ae = autoencoder_scaler.transform(flow_data)
            reconstructed_flow = autoencoder.predict(flow_scaled_ae, verbose=0)
            error = np.mean(np.square(flow_scaled_ae - reconstructed_flow))
            if error > RECONSTRUCTION_THRESHOLD:
                return f"HIGH-PRIORITY ALERT! Unknown Anomaly Detected by Autoencoder! (Error: {error:.4f})"
            else:
                return f"Traffic is BENIGN (Verified by Autoencoder). (Error: {error:.4f})"
        except Exception as e:
            return f"Error in Stage 2 processing: {e}"

# --- MAIN EXECUTION SCRIPT ---

if __name__ == "__main__":
    print("--- Initializing MIL-SHIELD Hybrid Detection System ---")
    
    # --- Load All Models and Preprocessors (The Toolkit) ---
    try:
        print("[1/3] Loading Random Forest toolkit...")
        rf_model = joblib.load(os.path.join('exports', 'random_forest.joblib'))
        scaler = joblib.load(os.path.join('exports', 'rf_scaler.joblib'))
        label_encoder = joblib.load(os.path.join('exports', 'rf_label_encoder.joblib'))
        rf_toolkit = (rf_model, scaler, label_encoder)
        print("      ...Random Forest toolkit loaded successfully.")

        print("[2/3] Loading Autoencoder toolkit...")
        autoencoder = load_model(os.path.join('exports', 'autoencoder.h5'), compile=False)
        autoencoder_scaler = joblib.load(os.path.join('exports', 'ae_scaler.joblib'))
        ae_toolkit = (autoencoder, autoencoder_scaler)
        print("      ...Autoencoder toolkit loaded successfully.")
        
        n_features_expected = scaler.n_features_in_
        print(f"[INFO] Main scaler expects {n_features_expected} features as input.")

        print("[3/3] Loading network log data for simulation...")

        # Load test log
        log_file = pd.read_csv(os.path.join('data', 'network_log.csv'))
        log_file.columns = log_file.columns.str.strip()

        # Load training feature order from scaler (joblib saves it)
        train_features = scaler.feature_names_in_

        # Ensure test matches training feature order
        if 'Label' in log_file.columns:
            features_df = log_file.drop('Label', axis=1)
            true_labels = log_file['Label']
        else:
            features_df = log_file
            true_labels = pd.Series(["Unknown"] * len(features_df))

        # Reorder test columns to match training
        features_df = features_df[train_features]

        print(f"[INFO] Reordered test features to match training: {features_df.shape[1]} features")
        print(f"      ...Log file with {len(features_df)} flows loaded. Starting simulation.")
        print("-" * 60)
        time.sleep(2)

    except FileNotFoundError as e:
        print(f"\nFATAL ERROR: A model or data file was not found.")
        print("Please ensure the following directory structure and files exist:")
        print("  - 'data/network_log.csv'")
        print("  - 'exports/random_forest.joblib'")
        print("  - 'exports/rf_scaler.joblib'")
        print("  - 'exports/rf_label_encoder.joblib'")
        print("  - 'exports/autoencoder.h5'")
        print("  - 'exports/ae_scaler.joblib'")
        print("  - 'exports/thresholds.json'")
        print(f"Details: {e}")
        exit()
    except Exception as e:
        print(f"\nAn unexpected error occurred during initialization: {e}")
        exit()

    # --- Process each row from the log file to simulate live traffic ---
    for i in range(len(features_df)):
        single_flow_features = features_df.iloc[i].to_numpy().reshape(1, -1)
        true_label = true_labels.iloc[i]
        result = process_traffic_flow(single_flow_features, rf_toolkit, ae_toolkit)
        print(f"Flow #{i+1:<4} (True Label: {true_label:<10}) | Prediction: {result}")
        time.sleep(0.05)

    print("-" * 60)
    print("Simulation finished.")

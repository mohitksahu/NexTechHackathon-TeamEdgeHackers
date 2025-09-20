import numpy as np
import pandas as pd
import joblib
import os

# Load scaler to know the real feature distribution
scaler = joblib.load("exports/rf_scaler.joblib")

# Get scaler mean & std for each feature
means = scaler.mean_
scales = scaler.scale_

# Feature names (77 features exactly in order)
feature_names = scaler.feature_names_in_

# Function to generate benign and attack flows
def generate_flows(num_flows=1000, benign_ratio=0.7):
    data = []
    labels = []
    for i in range(num_flows):
        if np.random.rand() < benign_ratio:
            # BENIGN -> values near mean, small variance
            sample = np.random.normal(loc=means, scale=scales * 0.5)
            labels.append("BENIGN")
        else:
            # ATTACK -> values shifted away from mean
            shift = np.random.choice([2, -2], size=len(means))  # push away in both directions
            sample = np.random.normal(loc=means + shift * scales * 2, scale=scales * 1.5)
            labels.append("ATTACK")
        data.append(sample)
    return pd.DataFrame(data, columns=feature_names), labels

if __name__ == "__main__":
    # Generate dataset
    flows, labels = generate_flows(num_flows=2000, benign_ratio=0.7)

    # Save without labels for testing your pipeline
    flows.to_csv("network_log.csv", index=False)

    # Save with labels for evaluation purposes
    flows_with_labels = flows.copy()
    flows_with_labels["Label"] = labels
    flows_with_labels.to_csv("network_log_with_labels.csv", index=False)

    print("[INFO] Synthetic network log created:")
    print("       - network_log.csv (no labels, for system testing)")
    print("       - network_log_with_labels.csv (with labels, for evaluation)")

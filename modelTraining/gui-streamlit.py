import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import time
from tensorflow.keras.models import load_model

# -----------------------------
# Load models & scaler
# -----------------------------
@st.cache_resource
def load_models():
    rf_model = joblib.load("exports/random_forest.joblib")
    ae_model = load_model("exports/autoencoder.h5")
    scaler = joblib.load("exports/ae_scaler.joblib")
    with open("exports/thresholds.json", "r") as f:
        thresholds = json.load(f)
    return rf_model, ae_model, scaler, thresholds

rf_model, ae_model, scaler, thresholds = load_models()
st.sidebar.success("Models loaded successfully.")

# -----------------------------
# Streamlit Layout
# -----------------------------
st.title("🛡️ MIL-SHIELD: Hybrid IDS Dashboard")
st.markdown("Intrusion Detection System with **Random Forest + Autoencoder**.")

# File uploader
uploaded_file = st.file_uploader("Upload Network Log CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head(20))

    # Process button
    if st.button("🚀 Start Simulation"):
        progress = st.progress(0)
        results = []
        attack_counts = {}

        # Run through flows
        for idx, (i, row) in enumerate(df.iterrows()):
            # Drop label, convert to float, and clean data
            X = row.drop("Label", errors="ignore").values.astype(float)
            # Replace inf/-inf with nan, then nan with 0 (or use mean if you prefer)
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            X = X.reshape(1, -1)

            X_scaled = scaler.transform(X)

            # Random Forest prediction
            rf_pred = rf_model.predict(X_scaled)[0]

            # Autoencoder reconstruction error
            recon = ae_model.predict(X_scaled, verbose=0)
            error = np.mean(np.square(X_scaled - recon))
            threshold = thresholds.get("autoencoder", 0.9)

            # Decision logic
            if rf_pred != "BENIGN":
                verdict = f"ALERT: {rf_pred}"
            else:
                if error <= threshold:
                    verdict = "BENIGN (verified by AE)"
                else:
                    verdict = "ANOMALY (suspicious flow)"

            results.append({
                "Flow": idx + 1,
                "True Label": row.get("Label", "Unknown"),
                "RF Prediction": rf_pred,
                "Reconstruction Error": round(error, 5),
                "Final Verdict": verdict
            })

            # Count attacks
            if verdict.startswith("ALERT"):
                attack_type = rf_pred
                attack_counts[attack_type] = attack_counts.get(attack_type, 0) + 1

            # Update progress
            progress.progress((idx + 1) / len(df))
            time.sleep(0.01)

        results_df = pd.DataFrame(results)

        st.subheader("📝 Detection Results")
        st.dataframe(results_df)

        st.subheader("📈 Attack Statistics")
        if attack_counts:
            stats_df = pd.DataFrame.from_dict(attack_counts, orient="index", columns=["Count"])
            st.bar_chart(stats_df)
        else:
            st.info("No attacks detected.")

        # Option to download results
        csv = results_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Results as CSV",
            data=csv,
            file_name="detection_results.csv",
            mime="text/csv",
        )

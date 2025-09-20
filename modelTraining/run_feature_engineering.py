# File: run_feature_engineering.py
import pandas as pd
from preprocessing.feature_selection import prepare_features
from preprocessing.utils import ensure_dir

# paths
processed_in = "data/processed/processed_data.csv"
processed_out = "data/processed/processed_features.csv"
export_dir = "exports"

ensure_dir(export_dir)

# load processed data
df = pd.read_csv(processed_in)

# prepare features (this will save rf_label_encoder.joblib and rf_scaler.joblib into exports/)
X_scaled, y = prepare_features(df, target_col="Label", out_dir=export_dir, prefix="rf")

# join and save features + label to a CSV for inspection / future use
out_df = pd.concat([X_scaled.reset_index(drop=True), y.reset_index(drop=True)], axis=1)
out_df.to_csv(processed_out, index=False)

print(f"✅ Feature engineering finished. Saved: {processed_out}")
print(f"✅ Encoders/scalers saved in: {export_dir}/ (rf_scaler.joblib, rf_label_encoder.joblib)")

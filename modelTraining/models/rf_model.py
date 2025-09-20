"""
rf_model.py - Random Forest training logic (multi-class)
"""

import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix


def train_random_forest(df, target_col: str, out_dir: str):
    # Features / Labels
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Encode labels (multi-class)
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/test split (to show eval during training)
    X_train, X_val, y_train, y_val = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # Train Random Forest
    print("[INFO] Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=15, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)

    # Evaluate on validation set
    y_pred = rf.predict(X_val)
    print("\n=== Random Forest Validation Report ===")
    print(classification_report(y_val, y_pred, target_names=label_encoder.classes_))
    print("\n=== Confusion Matrix ===")
    print(confusion_matrix(y_val, y_pred))

    # Save models
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(rf, os.path.join(out_dir, "random_forest.joblib"))
    joblib.dump(scaler, os.path.join(out_dir, "rf_scaler.joblib"))
    joblib.dump(label_encoder, os.path.join(out_dir, "rf_label_encoder.joblib"))

    print(f"[SAVED] Random Forest → {out_dir}/random_forest.joblib")
    print(f"[SAVED] Scaler → {out_dir}/rf_scaler.joblib")
    print(f"[SAVED] Label Encoder → {out_dir}/rf_label_encoder.joblib")

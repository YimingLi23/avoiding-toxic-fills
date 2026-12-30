"""
Step 3: Train ridge regression model for short-horizon midpoint prediction.

Trains on seeds 0-7, validates on seeds 8-9.
Saves scaler + model to models/ridge_model.joblib.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import joblib

from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error


# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

FEATURES = ["ofi", "signed_vol", "mid_return", "realized_vol"]
LABEL = "label"

TRAIN_SEEDS = list(range(8))  # seeds 0-7
VAL_SEEDS = [8, 9]            # seeds 8-9

# Candidates for regularization strength — RidgeCV picks the best
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]

FEATURES_PATH = Path("data/processed/features.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "ridge_model.joblib"


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # --- Load data ---
    df = pd.read_csv(FEATURES_PATH)

    train = df[df["seed"].isin(TRAIN_SEEDS)].copy()
    val = df[df["seed"].isin(VAL_SEEDS)].copy()

    print(f"Train: {len(train)} rows (seeds {TRAIN_SEEDS})")
    print(f"Val:   {len(val)} rows (seeds {VAL_SEEDS})")

    X_train = train[FEATURES].values
    y_train = train[LABEL].values
    X_val = val[FEATURES].values
    y_val = val[LABEL].values

    # --- Standardize features ---
    # Fit scaler on training data only.
    # Apply the same scaler to validation — never refit on validation.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    print("\nFeature means (train):", scaler.mean_.round(6))
    print("Feature stds  (train):", scaler.scale_.round(6))

    # --- Train ridge regression ---
    # RidgeCV selects the best alpha via 5-fold cross-validation
    # on the training data only.
    ridge = RidgeCV(alphas=ALPHAS, cv=5)
    ridge.fit(X_train_scaled, y_train)

    print(f"\nBest regularization alpha: {ridge.alpha_}")

    # --- Evaluate ---
    y_pred_train = ridge.predict(X_train_scaled)
    y_pred_val = ridge.predict(X_val_scaled)

    print(f"\nTraining R²:     {r2_score(y_train, y_pred_train):.6f}")
    print(f"Validation R²:   {r2_score(y_val, y_pred_val):.6f}")
    print(f"\nTraining RMSE:   {np.sqrt(mean_squared_error(y_train, y_pred_train)):.4f} cents")
    print(f"Validation RMSE: {np.sqrt(mean_squared_error(y_val, y_pred_val)):.4f} cents")
    print(f"Naive RMSE:      {np.sqrt(mean_squared_error(y_val, np.zeros_like(y_val))):.4f} cents")

    # --- Coefficients ---
    print("\nModel coefficients (after standardization):")
    for feature, coef in zip(FEATURES, ridge.coef_):
        print(f"  {feature:15s}: {coef:+.6f}")
    print(f"  {'intercept':15s}: {ridge.intercept_:+.6f}")

    # --- Save ---
    # Bundle scaler + model + feature names together so the agent
    # can load everything it needs in one file.
    model_bundle = {
        "scaler": scaler,
        "model": ridge,
        "features": FEATURES,
    }
    joblib.dump(model_bundle, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
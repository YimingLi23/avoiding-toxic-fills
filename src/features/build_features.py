"""
Step 2: Feature and label construction.

Reads raw observation CSVs from data/raw/seed_{N}.csv,
computes features and labels, and writes data/processed/features.csv.

Features (all computed at time t using only data available at t):
    ofi          — order flow imbalance: (bid_size - ask_size) / (bid_size + ask_size)
    signed_vol   — aggressive buy minus sell volume: buy_vol - sell_vol
    mid_return   — proportional midpoint change from t-1 to t
    realized_vol — rolling std of last 10 mid_returns

Label (uses future data — only valid for training, never for live features):
    label        — mid_{t+1} - mid_t  (raw midpoint change one second ahead)
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_PATH = OUT_DIR / "features.csv"

SEEDS = range(10)           # development seeds
VOLATILITY_WINDOW = 10      # rolling window for realized volatility
HORIZON = 1                 # steps ahead for label (1 step = 1 second)


# ------------------------------------------------------------------
# Feature construction for a single simulation
# ------------------------------------------------------------------

def build_features_single(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """
    Given raw observations from one simulation, compute features and label.

    Arguments:
        df:   raw DataFrame with columns
              [timestamp, bid, ask, bid_size, ask_size, mid, buy_vol, sell_vol]
        seed: seed number, added as a column for traceability

    Returns:
        DataFrame with columns
        [timestamp, seed, ofi, signed_vol, mid_return, realized_vol, label]
        with invalid rows dropped.
    """
    df = df.copy()

    # --- Feature 1: Order flow imbalance ---
    total_size = df["bid_size"] + df["ask_size"]
    # Avoid division by zero: set OFI to 0 when both sides are empty
    df["ofi"] = np.where(
        total_size > 0,
        (df["bid_size"] - df["ask_size"]) / total_size,
        0.0
    )

    # --- Feature 2: Signed volume ---
    df["signed_vol"] = df["buy_vol"] - df["sell_vol"]

    # --- Feature 3: Midpoint return ---
    # pct_change() computes (mid_t - mid_{t-1}) / mid_{t-1}
    df["mid_return"] = df["mid"].pct_change()

    # --- Feature 4: Realized volatility ---
    # Rolling std of the last VOLATILITY_WINDOW mid_returns
    # min_periods=VOLATILITY_WINDOW ensures we only compute when
    # we have enough history — earlier rows become NaN and get dropped
    df["realized_vol"] = df["mid_return"].rolling(
        window=VOLATILITY_WINDOW,
        min_periods=VOLATILITY_WINDOW
    ).std()

    # --- Label: future midpoint change ---
    # shift(-HORIZON) moves future values into the current row
    # e.g. with HORIZON=1, label at row t = mid at row t+1
    df["label"] = df["mid"].shift(-HORIZON) - df["mid"]

    # --- Add seed column for traceability ---
    df["seed"] = seed

    # --- Drop invalid rows ---
    # - First VOLATILITY_WINDOW rows: not enough history for realized_vol
    # - Last HORIZON rows: no future midpoint available for label
    # - Any remaining NaNs (e.g. mid_return at t=0)
    df = df.dropna(subset=["ofi", "signed_vol", "mid_return", "realized_vol", "label"])

    return df[["timestamp", "seed", "ofi", "signed_vol", "mid_return", "realized_vol", "label"]]


# ------------------------------------------------------------------
# Main: process all seeds and combine
# ------------------------------------------------------------------

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_frames = []

    for seed in SEEDS:
        raw_path = RAW_DIR / f"seed_{seed}.csv"
        df_raw = pd.read_csv(raw_path)
        df_features = build_features_single(df_raw, seed=seed)
        all_frames.append(df_features)
        print(f"Seed {seed}: {len(df_raw)} raw rows → {len(df_features)} feature rows")

    combined = pd.concat(all_frames, ignore_index=True)
    combined.to_csv(OUT_PATH, index=False)

    print(f"\nTotal rows: {len(combined)}")
    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
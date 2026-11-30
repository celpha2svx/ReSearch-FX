import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler

# The exact 22 features we built in Phase 1
FEATURE_COLS = [
    "body_pct", "body_ratio", "upper_wick_ratio", "lower_wick_ratio",
    "close_position", "range_atr", "gap_atr",
    "high_day", "low_day", "high_before_low", "high_session", "low_session",
    "path_efficiency", "vol_ratio", "upside_share",
    "prev_return_z", "momentum_4w_z", "dist_ma20_atr", "consec_dir", "vol_percentile_52w",
    "is_partial_week", "month"
]

def scale_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies RobustScaler to the 22 features.
    Drops NaN rows (which are strictly the warm-up period) before scaling.
    """
    out = df.copy()
    
    # 1. Drop warm-up NaNs (Phase 1 guarantees NaNs are only at the start)
    # We only drop rows where the core features are NaN, leaving targets intact for Phase 3
    initial_len = len(out)
    out = out.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    print(f"Dropped {initial_len - len(out)} warm-up NaN rows before scaling.")

    # 2. Extract features
    X = out[FEATURE_COLS].to_numpy(dtype=np.float64)

    # 3. Scale (Robust to outliers)
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    # 4. Put scaled values back into the DataFrame
    # We rename them to keep track, e.g., "body_pct_scaled"
    for i, col in enumerate(FEATURE_COLS):
        out[f"{col}_scaled"] = X_scaled[:, i]

    return out
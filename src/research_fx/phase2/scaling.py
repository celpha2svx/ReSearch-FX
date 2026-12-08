import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA

FEATURE_COLS = [
    "body_pct", "body_ratio", "upper_wick_ratio", "lower_wick_ratio",
    "close_position", "range_atr", "gap_atr",
    "high_day", "low_day", "high_before_low", "high_session", "low_session",
    "path_efficiency", "vol_ratio", "upside_share",
    "prev_return_z", "momentum_4w_z", "dist_ma20_atr", "consec_dir", "vol_percentile_52w",
    "is_partial_week", "month"
]

def scale_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    X = out[FEATURE_COLS].to_numpy(dtype=np.float64)
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    for i, col in enumerate(FEATURE_COLS):
        out[f"{col}_scaled"] = X_scaled[:, i]
    return out

def apply_pca(df: pd.DataFrame, n_components: int = 6) -> tuple[pd.DataFrame, PCA]:
    """
    Reduces the 22 scaled features down to n_components using PCA.
    Returns the dataframe with PCA columns and the PCA model.
    """
    out = df.copy()
    scaled_cols = [f"{c}_scaled" for c in FEATURE_COLS]
    X = out[scaled_cols].to_numpy(dtype=np.float64)
    
    print(f"Shape before PCA: {X.shape}")
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X)
    
    # Put PCA components back into dataframe
    for i in range(n_components):
        out[f"pca_{i}"] = X_pca[:, i]
        
    print(f"Shape after PCA: {X_pca.shape}")
    print(f"Explained variance ratio: {pca.explained_variance_ratio_.sum():.3f}")
    
    return out, pca
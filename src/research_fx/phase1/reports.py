import pandas as pd
import numpy as np
from pathlib import Path

def generate_validation_report(df: pd.DataFrame, out_dir: Path):
    """Generates feature_validation.csv and feature_correlation_matrix.csv"""
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Feature Validation
    # We only validate the 22 features (exclude targets and metadata)
    meta_cols = ["symbol", "week_id", "week_start_utc", "week_end_utc", "track", "is_warmup", "is_partial_week"]
    feature_cols = [c for c in df.columns if c not in meta_cols and not c.startswith("next_")]
    
    validation_rows = []
    for sym, grp in df.groupby("symbol"):
        for feat in feature_cols:
            col_data = grp[feat].dropna()
            n_nan = grp[feat].isna().sum()
            n_non_nan = len(col_data)
            
            if n_non_nan > 0:
                stats = {
                    "symbol": sym,
                    "feature": feat,
                    "n_non_nan": n_non_nan,
                    "n_nan": n_nan,
                    "mean": float(col_data.mean()),
                    "std": float(col_data.std()),
                    "min": float(col_data.min()),
                    "max": float(col_data.max()),
                    "p01": float(col_data.quantile(0.01)),
                    "p50": float(col_data.quantile(0.50)),
                    "p99": float(col_data.quantile(0.99)),
                }
            else:
                stats = {
                    "symbol": sym, "feature": feat, "n_non_nan": 0, "n_nan": n_nan,
                    "mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan,
                    "p01": np.nan, "p50": np.nan, "p99": np.nan
                }
            validation_rows.append(stats)
            
    val_df = pd.DataFrame(validation_rows)
    val_df.to_csv(out_dir / "feature_validation.csv", index=False)
    
    # 2. Correlation Matrix (Pooled across all symbols)
    # We combine features and targets for the correlation matrix
    target_cols = [c for c in df.columns if c.startswith("next_")]
    corr_cols = feature_cols + target_cols
    
    corr_matrix = df[corr_cols].corr(method="pearson")
    
    # Flag high correlations
    # We don't change the matrix, but we log the flags
    flags = []
    for i in range(len(corr_cols)):
        for j in range(i+1, len(corr_cols)):
            c1, c2 = corr_cols[i], corr_cols[j]
            val = corr_matrix.iloc[i, j]
            if pd.notna(val) and abs(val) > 0.90:
                flags.append(f"REDUNDANT_FLAG: {c1} & {c2} | corr={val:.3f}")
                
    corr_matrix.to_csv(out_dir / "feature_correlation_matrix.csv")
    
    if flags:
        (out_dir / "redundant_flags.log").write_text("\n".join(flags), encoding="utf-8")
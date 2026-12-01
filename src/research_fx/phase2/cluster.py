import pandas as pd
import numpy as np
import hdbscan
from sklearn.metrics import silhouette_score
from research_fx.phase2.scaling import FEATURE_COLS

def apply_pooled_hdbscan(df: pd.DataFrame, min_cluster_size: int = 50, min_samples: int = 10) -> pd.DataFrame:
    """
    Applies HDBSCAN on the POOLED dataset to find universal candle styles.
    """
    out = df.copy()
    scaled_cols = [f"{c}_scaled" for c in FEATURE_COLS]
    X = out[scaled_cols].to_numpy(dtype=np.float64)
    
    # Fit HDBSCAN
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric='euclidean',
        core_dist_n_jobs=-1,
        prediction_data=True
    )
    labels = clusterer.fit_predict(X)
    
    out["cluster_id"] = labels.astype(np.int8)
    
    # Anti-Incongruous Assertions (The Bouncers)
    assert "HDBSCAN" in str(type(clusterer)), f"WRONG ALGO: {type(clusterer)}"
    n_clusters = len(np.unique(labels[labels >= 0]))
    assert n_clusters >= 3, f"Fewer than 3 clusters found (got {n_clusters})"
    
    return out



def evaluate_clusters(df: pd.DataFrame) -> dict:
    """Calculates the gates required by the blueprint."""
    scaled_cols = [f"{c}_scaled" for c in FEATURE_COLS]
    X = df[scaled_cols].to_numpy(dtype=np.float64)
    labels = df["cluster_id"].to_numpy()
    
    # 1. Silhouette (ignoring noise = -1)
    mask = labels >= 0
    if len(np.unique(labels[mask])) > 1:
        sil = silhouette_score(X[mask], labels[mask])
    else:
        sil = 0.0
        
    # 2. Noise %
    noise_pct = (labels == -1).sum() / len(labels)
    
    # 3. Max Symbol Dominance
    # For each cluster, what % is the most common symbol? (Max across clusters)
    max_dominance = 0.0
    if mask.any():
        clustered_df = df[mask]
        for cid, grp in clustered_df.groupby("cluster_id"):
            counts = grp["symbol"].value_counts(normalize=True)
            if len(counts) > 0:
                max_dominance = max(max_dominance, counts.iloc[0])
                
    return {
        "silhouette": float(sil),
        "noise_pct": float(noise_pct),
        "max_symbol_dominance": float(max_dominance)
    }
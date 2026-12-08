import pandas as pd
import numpy as np
import hdbscan
from sklearn.metrics import silhouette_score
from research_fx.phase2.scaling import FEATURE_COLS

def apply_pooled_hdbscan(df: pd.DataFrame, n_components: int = 6, min_cluster_size: int = 30, min_samples: int = 5) -> tuple[pd.DataFrame, int, float]:
    out = df.copy()
    
    # WE USE THE PCA COLUMNS NOW, NOT THE RAW 22 SCALED FEATURES
    pca_cols = [f"pca_{i}" for i in range(n_components)]
    X = out[pca_cols].to_numpy(dtype=np.float64)
    
    model = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric='euclidean',
        core_dist_n_jobs=-1,
        prediction_data=True
    )
    labels = model.fit_predict(X)
    
    # Guards
    assert "HDBSCAN" in str(type(model)), f"WRONG ALGO: {type(model).__name__}"
    assert len(X) > 8000, f"Sample size {len(X)} too small"
    
    noise_pct = (labels == -1).mean()
    assert 0.02 <= noise_pct <= 0.60, f"noise_pct={noise_pct:.3f} outside 2-60%" # Loosened to 60% per feedback
    
    n_clusters = len(np.unique(labels[labels >= 0]))
    assert n_clusters >= 3, f"Fewer than 3 clusters found (got {n_clusters})"
    
    # Max dominance
    for cid in np.unique(labels[labels >= 0]):
        prop = (out.loc[labels == cid, "symbol"].value_counts(normalize=True)).max()
        assert prop < 0.60, f"Cluster {cid} dominated by {prop:.2f}"
        
    out["cluster_id"] = labels.astype(np.int8)
    
    mask = labels >= 0
    if len(np.unique(labels[mask])) > 1:
        sil = silhouette_score(X[mask], labels[mask])
    else:
        sil = 0.0
        
    return out, n_clusters, sil

def evaluate_clusters(df: pd.DataFrame, n_components: int = 6) -> dict:
    pca_cols = [f"pca_{i}" for i in range(n_components)]
    X = df[pca_cols].to_numpy(dtype=np.float64)
    labels = df["cluster_id"].to_numpy()
    
    mask = labels >= 0
    if len(np.unique(labels[mask])) > 1:
        sil = silhouette_score(X[mask], labels[mask])
    else:
        sil = 0.0
        
    noise_pct = (labels == -1).mean()
    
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
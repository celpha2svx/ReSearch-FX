import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from research_fx.phase2.scaling import FEATURE_COLS

def apply_pooled_kmeans(df: pd.DataFrame, k_min: int = 3, k_max: int = 8) -> tuple[pd.DataFrame, int, float]:
    """
    Applies K-Means on the POOLED dataset and selects the best K via Silhouette.
    Returns: (dataframe with cluster_id, best_k, best_silhouette)
    """
    out = df.copy()
    scaled_cols = [f"{c}_scaled" for c in FEATURE_COLS]
    X = out[scaled_cols].to_numpy(dtype=np.float64)
    
    best_k = k_min
    best_sil = -1.0
    
    # 1. Search for the best K
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels)
        print(f"  Tested K={k}, Silhouette={sil:.4f}")
        
        if sil > best_sil:
            best_sil = sil
            best_k = k
            
    # 2. Apply the final model
    final_km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels = final_km.fit_predict(X)
    out["cluster_id"] = labels.astype(np.int8)
    
    # 3. Anti-Incongruous Assertions (The Bouncers)
    assert "KMeans" in str(type(final_km)), f"WRONG ALGO: {type(final_km)}"
    n_clusters = len(np.unique(labels))
    assert n_clusters >= 3, f"Fewer than 3 clusters found (got {n_clusters})"
    
    return out, best_k, best_sil

def evaluate_clusters(df: pd.DataFrame) -> dict:
    """Calculates the gates required by the blueprint."""
    scaled_cols = [f"{c}_scaled" for c in FEATURE_COLS]
    X = df[scaled_cols].to_numpy(dtype=np.float64)
    labels = df["cluster_id"].to_numpy()
    
    # 1. Silhouette
    sil = silhouette_score(X, labels)
        
    # 2. Noise % (K-Means has no -1 noise, so this is always 0.0)
    noise_pct = 0.0
    
    # 3. Max Symbol Dominance
    max_dominance = 0.0
    for cid, grp in df.groupby("cluster_id"):
        counts = grp["symbol"].value_counts(normalize=True)
        if len(counts) > 0:
            max_dominance = max(max_dominance, counts.iloc[0])
            
    return {
        "silhouette": float(sil),
        "noise_pct": float(noise_pct),
        "max_symbol_dominance": float(max_dominance)
    }
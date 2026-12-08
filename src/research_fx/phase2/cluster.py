import pandas as pd
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from research_fx.phase2.scaling import FEATURE_COLS

def apply_pooled_gmm(df: pd.DataFrame, n_components: int = 6, k_min: int = 3, k_max: int = 8) -> tuple[pd.DataFrame, int, float]:
    """
    Applies GMM on the PCA space. Uses BIC to find the best K.
    Outputs soft probabilities for Phase 3.
    """
    out = df.copy()
    pca_cols = [f"pca_{i}" for i in range(n_components)]
    X = out[pca_cols].to_numpy(dtype=np.float64)
    
    # Guard: Confirm we are working with pooled data
    assert len(X) > 8000, f"Sample size {len(X)} too small — pooled should be ~8600"
    
    best_k = k_min
    best_bic = np.inf
    best_model = None
    
    # 1. Find best K via BIC (Lower is better)
    for k in range(k_min, k_max + 1):
        gmm = GaussianMixture(n_components=k, random_state=42, covariance_type='full', n_init=3)
        gmm.fit(X)
        bic = gmm.bic(X)
        print(f"  Tested K={k}, BIC={bic:.1f}")
        
        if bic < best_bic:
            best_bic = bic
            best_k = k
            best_model = gmm
            
    # 2. Predict probabilities and assign labels
    probs = best_model.predict_proba(X)
    max_probs = probs.max(axis=1)
    labels = probs.argmax(axis=1).astype(np.int8)
    
    # 3. Add probability columns for Phase 3 (Soft Clustering)
    for i in range(best_k):
        out[f"prob_cluster_{i}"] = probs[:, i]
        
    # 4. Apply Ambiguity Threshold (Our "Noise" equivalent)
    labels[max_probs < 0.60] = -1
    out["cluster_id"] = labels
    
    # 5. Guards
    assert "GaussianMixture" in str(type(best_model)), f"WRONG ALGO: {type(best_model).__name__}"
    n_clusters = len(np.unique(labels[labels >= 0]))
    assert n_clusters >= 3, f"Fewer than 3 clusters found (got {n_clusters})"
    
    # 6. Calculate silhouette on non-noise points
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
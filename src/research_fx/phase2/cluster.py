import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from research_fx.phase2.scaling import FEATURE_COLS

def find_optimal_k(df: pd.DataFrame, k_range: range = range(3, 11)) -> pd.DataFrame:
    """
    Tests a range of K values and returns inertia and silhouette scores.
    """
    scaled_cols = [f"{c}_scaled" for c in FEATURE_COLS]
    X = df[scaled_cols].to_numpy(dtype=np.float64)
    
    results = []
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        
        inertia = kmeans.inertia_
        # Silhouette requires at least 2 clusters and less than n_samples
        sil_score = silhouette_score(X, labels) if k > 1 else np.nan
        
        results.append({
            "k": k,
            "inertia": inertia,
            "silhouette": sil_score
        })
        
    return pd.DataFrame(results)

def apply_clustering(df: pd.DataFrame, optimal_k: int) -> pd.DataFrame:
    """
    Applies KMeans with the chosen K and returns the dataframe with a 'cluster_id' column.
    """
    out = df.copy()
    scaled_cols = [f"{c}_scaled" for c in FEATURE_COLS]
    X = out[scaled_cols].to_numpy(dtype=np.float64)
    
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    out["cluster_id"] = kmeans.fit_predict(X)
    
    # Cast to int8 to save memory
    out["cluster_id"] = out["cluster_id"].astype(np.int8)
    
    return out
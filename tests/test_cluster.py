import pandas as pd
import numpy as np
from research_fx.phase2.scaling import scale_features, FEATURE_COLS
from research_fx.phase2.cluster import apply_pooled_hdbscan, evaluate_clusters

def test_hdbscan_pooled():
    rows = []
    for _ in range(50):
        # Cluster 0: All features = 2.0
        c0 = {col: 2.0 for col in FEATURE_COLS}
        rows.append(c0)
        
        # Cluster 1: All features = -2.0
        c1 = {col: -2.0 for col in FEATURE_COLS}
        rows.append(c1)
        
        # Cluster 2: All features = 0.0
        c2 = {col: 0.0 for col in FEATURE_COLS}
        rows.append(c2)
        
    df = pd.DataFrame(rows)
    # Add tiny noise to prevent exact duplicates (which can break some distance metrics)
    for col in FEATURE_COLS:
        df[col] += np.random.randn(len(df)) * 0.1
        
    df["symbol"] = np.random.choice(["AUDCAD", "EURUSD", "XAUUSD"], 150)
    
    scaled = scale_features(df)
    
    # We pass min_samples=5 to be more forgiving for the small test size
    clustered = apply_pooled_hdbscan(scaled, min_cluster_size=10, min_samples=5)
    
    assert "cluster_id" in clustered.columns
    assert len(clustered) == 150
    
    metrics = evaluate_clusters(clustered)
    assert "silhouette" in metrics
    assert "noise_pct" in metrics
    assert "max_symbol_dominance" in metrics
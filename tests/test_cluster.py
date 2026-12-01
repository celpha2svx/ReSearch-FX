import pandas as pd
import numpy as np
from research_fx.phase2.scaling import scale_features, FEATURE_COLS
from research_fx.phase2.cluster import apply_pooled_kmeans, evaluate_clusters

def test_pooled_kmeans():
    rows = []
    for _ in range(50):
        rows.append({col: 2.0 for col in FEATURE_COLS})
        rows.append({col: -2.0 for col in FEATURE_COLS})
        rows.append({col: 0.0 for col in FEATURE_COLS})
        
    df = pd.DataFrame(rows)
    for col in FEATURE_COLS:
        df[col] += np.random.randn(len(df)) * 0.1
        
    df["symbol"] = np.random.choice(["AUDCAD", "EURUSD", "XAUUSD"], 150)
    
    scaled = scale_features(df)
    clustered, best_k, best_sil = apply_pooled_kmeans(scaled, k_min=2, k_max=5)
    
    assert "cluster_id" in clustered.columns
    assert len(clustered) == 150
    assert best_k >= 2
    
    metrics = evaluate_clusters(clustered)
    assert "silhouette" in metrics
    assert "max_symbol_dominance" in metrics
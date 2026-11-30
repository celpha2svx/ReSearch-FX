import pandas as pd
import numpy as np
from research_fx.phase2.scaling import scale_features, FEATURE_COLS
from research_fx.phase2.cluster import find_optimal_k, apply_clustering

def test_clustering():
    # Create fake data: 10 rows, all features present
    data = {col: np.random.randn(10) for col in FEATURE_COLS}
    df = pd.DataFrame(data)
    
    # 1. Test scaling first (hierarchy requirement)
    scaled_df = scale_features(df)
    
    # 2. Test finding optimal K
    # We use a small k_range for the test
    k_results = find_optimal_k(scaled_df, k_range=range(2, 5))
    
    assert len(k_results) == 3
    assert "inertia" in k_results.columns
    assert "silhouette" in k_results.columns
    
    # Inertia should decrease as K increases
    assert k_results["inertia"].iloc[0] > k_results["inertia"].iloc[1]
    
    # 3. Test applying clustering
    clustered_df = apply_clustering(scaled_df, optimal_k=3)
    
    assert "cluster_id" in clustered_df.columns
    assert len(clustered_df) == 10
    # Ensure all rows got a cluster
    assert clustered_df["cluster_id"].notna().all()
    # Ensure K=3 was respected
    assert clustered_df["cluster_id"].nunique() == 3
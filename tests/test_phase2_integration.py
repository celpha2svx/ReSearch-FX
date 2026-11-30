import pytest
import pandas as pd
import numpy as np
from research_fx.phase2.scaling import scale_features
from research_fx.phase2.cluster import apply_clustering

def test_phase2_preserves_targets():
    # Create a mock Phase 1 dataframe
    from research_fx.phase2.scaling import FEATURE_COLS
    
    # We need 10 rows (since K-Means needs enough data)
    data = {col: np.random.randn(10) for col in FEATURE_COLS}
    df = pd.DataFrame(data)
    
    # Add fake targets and metadata (What Phase 1 produced)
    df["symbol"] = "TEST"
    df["week_id"] = [f"2020-W{i:02d}" for i in range(10)]
    df["next_return"] = np.random.randn(10)
    df["next_direction"] = np.random.choice([-1, 0, 1], 10)
    
    # 1. Scale
    scaled = scale_features(df)
    
    # 2. Cluster
    clustered = apply_clustering(scaled, optimal_k=3)
    
    # --- THE HIERARCHY CHECK ---
    
    # Did we keep the targets? (Crucial for Phase 3 memory testing)
    assert "next_return" in clustered.columns
    assert "next_direction" in clustered.columns
    
    # Did we keep the metadata?
    assert "week_id" in clustered.columns
    assert "symbol" in clustered.columns
    
    # Did we get a cluster for every row?
    assert len(clustered) == 10
    assert clustered["cluster_id"].notna().all()
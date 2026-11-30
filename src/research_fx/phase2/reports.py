import pandas as pd
from pathlib import Path

def generate_cluster_report(df: pd.DataFrame, out_dir: Path):
    """
    Generates:
    1. cluster_distribution.csv (How many weeks per cluster, per symbol)
    2. cluster_centroids.csv (The average feature value for each cluster)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Cluster Distribution
    dist_rows = []
    for sym, grp in df.groupby("symbol"):
        counts = grp["cluster_id"].value_counts().sort_index()
        total = len(grp)
        for cluster_id, count in counts.items():
            dist_rows.append({
                "symbol": sym,
                "cluster_id": cluster_id,
                "week_count": count,
                "percentage": (count / total) * 100
            })
    pd.DataFrame(dist_rows).to_csv(out_dir / "cluster_distribution.csv", index=False)
    
    # 2. Cluster Centroids (The "Profile" of each cluster)
    # We use the UNSCALED features to make it readable
    from research_fx.phase2.scaling import FEATURE_COLS
    
    # We need to group by both symbol and cluster to see how EURUSD's Cluster 0 compares to XAUUSD's Cluster 0
    # But for a global view, let's just group by symbol and cluster_id
    centroids = df.groupby(["symbol", "cluster_id"])[FEATURE_COLS].mean().reset_index()
    centroids.to_csv(out_dir / "cluster_centroids.csv", index=False)
    
    print(f"📊 Reports saved to {out_dir}")
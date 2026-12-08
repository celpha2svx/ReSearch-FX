import pandas as pd
from pathlib import Path

def generate_cluster_report(df: pd.DataFrame, out_dir: Path):
    """Generates cluster distribution and centroids."""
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
    
    # 2. Cluster Centroids
    from research_fx.phase2.scaling import FEATURE_COLS
    centroids = df.groupby(["symbol", "cluster_id"])[FEATURE_COLS].mean().reset_index()
    centroids.to_csv(out_dir / "cluster_centroids.csv", index=False)
    
    print(f"📊 Cluster reports saved to {out_dir}")

def generate_truth_report(df: pd.DataFrame, n_clusters: int, sil: float, out_dir: Path):
    """Generates the HDBSCAN diagnostic log."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "hdbscan_truth_report.log"
    
    noise_count = (df['cluster_id'] == -1).sum()
    noise_pct = (noise_count / len(df)) * 100
    
    lines = [
        "--- HDBSCAN TRUTH REPORT ---",
        "Model: HDBSCAN",
        f"Sample rows: {len(df)}",
        f"Clusters found: {n_clusters}",
        f"Noise: {noise_count} ({noise_pct:.1f}%)",
        f"Silhouette: {sil:.4f}",
        "\nPer-symbol row counts:",
        df['symbol'].value_counts().to_string(),
        "----------------------------\n"
    ]
    
    log_text = "\n".join(lines)
    log_path.write_text(log_text, encoding="utf-8")
    print(f"📝 Truth report saved to {log_path}")
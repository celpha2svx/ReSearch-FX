import argparse
from pathlib import Path
import pandas as pd
import numpy as np

# Imports from our package
from research_fx.paths import DIR_FEATURES
from research_fx.phase2.scaling import scale_features
from research_fx.phase2.cluster import find_optimal_k, apply_clustering
from research_fx.phase2.reports import generate_cluster_report

def main():
    parser = argparse.ArgumentParser(description="Run Phase 2 Clustering")
    parser.add_argument("--version", type=str, required=True, help="Version tag, e.g., v1.0")
    parser.add_argument("--k_min", type=int, default=3, help="Minimum K to test")
    parser.add_argument("--k_max", type=int, default=8, help="Maximum K to test")
    args = parser.parse_args()

    # 1. Setup directories
    input_dir = DIR_FEATURES / args.version
    output_dir = DIR_FEATURES / f"{args.version}_clustered"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    parquet_path = input_dir / "features.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing {parquet_path}. Run Phase 1 first.")

    print(f"🚀 Starting Phase 2 Clustering: {args.version}")
    
    # 2. Load Data
    df = pd.read_parquet(parquet_path)
    symbols = df["symbol"].unique()
    
    all_clustered = []
    k_report = []
    
    for sym in symbols:
        print(f"\nProcessing {sym}...")
        sym_df = df[df["symbol"] == sym].copy()
        
        # A. Scale Features (Drops warm-up NaNs)
        scaled_df = scale_features(sym_df)
        
        # B. Find Optimal K
        k_results = find_optimal_k(scaled_df, k_range=range(args.k_min, args.k_max + 1))
        
        # Choose K with highest Silhouette score
        best_row = k_results.loc[k_results["silhouette"].idxmax()]
        optimal_k = int(best_row["k"])
        best_sil = best_row["silhouette"]
        
        print(f"  Optimal K={optimal_k} (Silhouette={best_sil:.3f})")
        k_report.append({"symbol": sym, "optimal_k": optimal_k, "silhouette": best_sil})
        
        # C. Apply Clustering
        clustered_df = apply_clustering(scaled_df, optimal_k)
        all_clustered.append(clustered_df)

    # 3. Combine and Save
    final_df = pd.concat(all_clustered, ignore_index=True)
    
    # Save outputs
    final_df.to_parquet(output_dir / "features_clustered.parquet", index=False)
    pd.DataFrame(k_report).to_csv(output_dir / "optimal_k_report.csv", index=False)

    # 4. Generate Reports
    print("📊 Generating Cluster Reports...")
    generate_cluster_report(final_df, output_dir)
    
    print(f"\n✅ Phase 2 Complete. Saved to {output_dir}")
    

if __name__ == "__main__":
    main()
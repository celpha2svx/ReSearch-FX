import argparse
from pathlib import Path
import pandas as pd
import numpy as np

from research_fx.paths import DIR_FEATURES
from research_fx.phase2.scaling import scale_features
from research_fx.phase2.cluster import apply_pooled_hdbscan, evaluate_clusters
from research_fx.phase2.reports import generate_cluster_report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=str, required=True)
    args = parser.parse_args()

    input_dir = DIR_FEATURES / args.version
    output_dir = DIR_FEATURES / f"{args.version}_clustered"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    df = pd.read_parquet(input_dir / "features.parquet")
    print(f"Loaded {len(df)} total rows across {df['symbol'].nunique()} symbols.")
    
    # 1. Scale Pooled
    print("Scaling features...")
    scaled_df = scale_features(df)
    print(f"Rows after warm-up drop: {len(scaled_df)}")
    
    # 2. Pooled HDBSCAN
    print("Running pooled HDBSCAN...")
    clustered_df, n_clusters, sil = apply_pooled_hdbscan(scaled_df, min_cluster_size=40, min_samples=10)
    
    print(f"\n--- HDBSCAN TRUTH REPORT ---")
    print(f"Model: HDBSCAN")
    print(f"Sample rows: {len(scaled_df)}")
    print(f"Clusters found: {n_clusters}")
    print(f"Noise: {(clustered_df['cluster_id'] == -1).sum()} ({(clustered_df['cluster_id'] == -1).mean()*100:.1f}%)")
    print(f"Silhouette: {sil:.4f}")
    print(f"Per-symbol row counts:\n{scaled_df.symbol.value_counts().to_string()}")
    print("----------------------------\n")
    
    # 3. Evaluate Gates
    metrics = evaluate_clusters(clustered_df)
    
    gates_passed = True
    if metrics["silhouette"] < 0.15:
        print(f"❌ GATE FAIL: Silhouette {metrics['silhouette']:.3f} < 0.15")
        gates_passed = False
    if metrics["noise_pct"] > 0.40 or metrics["noise_pct"] < 0.02:
        print(f"❌ GATE FAIL: Noise {metrics['noise_pct']:.1%} outside 2%-40%")
        gates_passed = False
    if metrics["max_symbol_dominance"] > 0.60:
        print(f"❌ GATE FAIL: Symbol dominance {metrics['max_symbol_dominance']:.1%} > 60%")
        gates_passed = False
        
    # 4. Save Outputs
    report = pd.DataFrame([{
        "n_clusters": n_clusters,
        "silhouette": metrics["silhouette"],
        "noise_pct": metrics["noise_pct"],
        "max_symbol_dominance": metrics["max_symbol_dominance"],
        "gate_status": "PASS" if gates_passed else "FAIL"
    }])
    report.to_csv(output_dir / "phase2_validation.csv", index=False)
    
    if gates_passed:
        clustered_df.to_parquet(output_dir / "features_clustered.parquet", index=False)
        generate_cluster_report(clustered_df, output_dir)
        print(f"✅ ALL GATES PASSED. Saved to {output_dir}")
    else:
        print(f"🛑 GATES FAILED. See phase2_validation.csv. Halting before save.")
        raise RuntimeError("Phase 2 gates failed. Do not proceed to Phase 3.")

if __name__ == "__main__":
    main()
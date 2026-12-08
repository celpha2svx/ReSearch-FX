import argparse
from pathlib import Path
import pandas as pd
import numpy as np

from research_fx.paths import DIR_FEATURES
from research_fx.phase2.scaling import scale_features, apply_pca
from research_fx.phase2.cluster import apply_pooled_gmm, evaluate_clusters
from research_fx.phase2.reports import generate_cluster_report, generate_truth_report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=str, required=True)
    args = parser.parse_args()

    input_dir = DIR_FEATURES / args.version
    output_dir = DIR_FEATURES / f"{args.version}_clustered"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"🚀 Starting Phase 2 (PCA + GMM) for {args.version}")
    df = pd.read_parquet(input_dir / "features.parquet")
    
    # 1. Scale Pooled
    scaled_df = scale_features(df)
    
    # 2. PCA Reduction
    n_components = 6
    pca_df, _ = apply_pca(scaled_df, n_components=n_components)
    
    # 3. Pooled GMM (on PCA space)
    print("Running pooled GMM on PCA space...")
    clustered_df, n_clusters, sil = apply_pooled_gmm(pca_df, n_components=n_components, k_min=3, k_max=8)
    
    # 4. Generate Truth Log
    generate_truth_report(clustered_df, n_clusters, sil, output_dir)
    
    # 5. Evaluate Gates
    metrics = evaluate_clusters(clustered_df, n_components=n_components)
    
    gates_passed = True
    if metrics["silhouette"] < 0.15:
        print(f"❌ GATE FAIL: Silhouette {metrics['silhouette']:.3f} < 0.15")
        gates_passed = False
    if metrics["noise_pct"] > 0.40:
        print(f"❌ GATE FAIL: Ambiguity {metrics['noise_pct']:.1%} > 40%")
        gates_passed = False
    if metrics["max_symbol_dominance"] > 0.60:
        print(f"❌ GATE FAIL: Symbol dominance {metrics['max_symbol_dominance']:.1%} > 60%")
        gates_passed = False
        
    # 6. Save Outputs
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
        print(f"✅ ALL GATES PASSED. Outputs saved to {output_dir}")
    else:
        print(f"🛑 GATES FAILED. See {output_dir}/phase2_validation.csv and hdbscan_truth_report.log")
        raise RuntimeError("Phase 2 gates failed. Do not proceed to Phase 3.")

if __name__ == "__main__":
    main()
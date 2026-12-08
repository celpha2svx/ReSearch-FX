import argparse
from pathlib import Path
import pandas as pd
import numpy as np

from research_fx.paths import DIR_FEATURES
from research_fx.phase3.memory import (
    test_h1_direction, test_h2_range, test_h3_timing, test_h4_shape, test_h5_entropy
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=str, required=True)
    args = parser.parse_args()

    # Phase 3 reads from the clustered folder
    input_dir = DIR_FEATURES / f"{args.version}_clustered"
    output_dir = DIR_FEATURES / f"{args.version}_phase3"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"🚀 Starting Phase 3 (Memory Test) for {args.version}")
    df = pd.read_parquet(input_dir / "features_clustered.parquet")
    
    # Apply Phase 3 scope: Primary track, non-partial weeks, valid targets
    df = df[
        (df["track"] == "PRIMARY") & 
        (df["is_partial_week"] == 0) & 
        (df["is_warmup"] == 0) &
        (df["next_return"].notna())
    ].copy()
    
    print(f"Filtered to {len(df)} valid rows for testing.")
    
    # Run Tests
    print("Running H1 (Direction)...")
    h1 = test_h1_direction(df)
    h1.to_csv(output_dir / "phase3_h1_direction.csv", index=False)
    
    print("Running H2 (Range)...")
    h2 = test_h2_range(df)
    h2.to_csv(output_dir / "phase3_h2_range.csv", index=False)
    
    print("Running H3 (Timing)...")
    h3 = test_h3_timing(df)
    h3.to_csv(output_dir / "phase3_h3_timing.csv", index=False)
    
    print("Running H4 (Shape)...")
    h4 = test_h4_shape(df)
    h4.to_csv(output_dir / "phase3_h4_shape.csv", index=False)
    
    print("Running H5 (Entropy)...")
    h5 = test_h5_entropy(df)
    h5.to_csv(output_dir / "phase3_h5_entropy.csv", index=False)
    
    # --- V1 SHUFFLE TEST ---
    print("\nRunning V1 (Shuffle Test)...")
    shuffled_df = df.copy()
    prob_cols = [c for c in shuffled_df.columns if c.startswith("prob_cluster_")]
    for col in prob_cols:
        shuffled_df[col] = np.random.permutation(shuffled_df[col].values)
    
    # We only test H1 on the shuffled data. If it passes, our test is broken.
    h1_shuffle = test_h1_direction(shuffled_df)
    shuffle_passes = h1_shuffle["gate_pass"].sum()
    
    print(f"V1 Shuffle Test: {shuffle_passes} passes out of {len(h1_shuffle)} tests. (Expected: 0)")
    
    v_report = pd.DataFrame([{
        "test": "V1_Shuffle",
        "passes": shuffle_passes,
        "expected": 0,
        "status": "PASS" if shuffle_passes == 0 else "FAIL"
    }])
    v_report.to_csv(output_dir / "phase3_validation.csv", index=False)
    
    # Summary
    print("\n--- PHASE 3 SUMMARY ---")
    print(f"H1 (Direction) Passes: {h1['gate_pass'].sum()} / {len(h1)} tests")
    print(f"H2 (Range) Passes: {h2['gate_pass'].sum()} / {len(h2)} tests")
    print(f"H3 (Timing) Passes: {h3['gate_pass'].sum()} / {len(h3)} tests")
    print(f"H4 (Shape) Passes: {h4['gate_pass'].sum()} / {len(h4)} tests")
    print(f"H5 (Entropy) Pass: {h5['gate_pass'].sum() == 1}")
    print(f"V1 (Shuffle) Status: {v_report['status'].iloc[0]}")
    
    print(f"✅ Phase 3 Complete. Outputs saved to {output_dir}")

if __name__ == "__main__":
    main()
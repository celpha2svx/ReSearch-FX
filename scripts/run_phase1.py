import argparse
from pathlib import Path
import pandas as pd

# Import our new package
from research_fx.paths import DIR_WEEKLY, DIR_4H, DIR_FEATURES
from research_fx.phase1.build import build_all
from research_fx.phase1.guards import run_lookahead_guards
from research_fx.phase1.reports import generate_validation_report

def main():
    parser = argparse.ArgumentParser(description="Run Phase 1 Feature Engineering")
    parser.add_argument("--version", type=str, required=True, help="Version tag for outputs, e.g., v1.0")
    args = parser.parse_args()

    # 1. Setup Versioned Output Directory
    version_dir = DIR_FEATURES / args.version
    version_dir.mkdir(parents=True, exist_ok=True)
    print(f"🚀 Starting Phase 1 Build: {args.version}")
    print(f"📁 Output directory: {version_dir}")

    # 2. Load Data
    weekly_files = sorted(DIR_WEEKLY.glob("*_weekly.parquet"))
    if not weekly_files:
        raise FileNotFoundError(f"No weekly parquet files found in {DIR_WEEKLY}")

    symbols_data = {}
    for w_path in weekly_files:
        sym = w_path.stem.replace("_weekly", "")
        h4_path = DIR_4H / f"{sym}_4h.parquet"
        
        if not h4_path.exists():
            print(f"⚠️ Skipping {sym}: Missing 4H file")
            continue
            
        w_df = pd.read_parquet(w_path)
        h4_df = pd.read_parquet(h4_path)

        # Standardize column names to match our internal engine
        if 'timestamp' in h4_df.columns:
             h4_df = h4_df.rename(columns={'timestamp': 'timestamp_utc'})
        track = "SUPPLEMENTARY_XAU" if sym == "XAUUSD" else "PRIMARY"
        
        symbols_data[sym] = (w_df, h4_df, track)
        
    print(f"Loaded {len(symbols_data)} symbols.")

    # 3. Build Features & Targets
    pooled_df = build_all(symbols_data)

    # 4. Run Look-Ahead Guards
    print("\n🛡️ Running Look-Ahead Guards...")
    # We pass the per_symbol_inputs to Guard 1 & 6
    run_lookahead_guards(pooled_df, symbols_data, version_dir)

    # 5. Save Parquet
    parquet_path = version_dir / "features.parquet"
    pooled_df.to_parquet(parquet_path, index=False)
    print(f"\n💾 Saved features matrix to {parquet_path}")

    # 6. Generate Reports
    print("📊 Generating Validation Reports...")
    generate_validation_report(pooled_df, version_dir)
    print(f"✅ Phase 1 Build Complete: {args.version}")

if __name__ == "__main__":
    main()
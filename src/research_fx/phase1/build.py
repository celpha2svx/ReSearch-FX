import pandas as pd
from research_fx.phase1.features import build_features
from research_fx.phase1.targets import build_targets
from research_fx.phase1.week_path import compute_4h_path_metrics

def build_symbol(symbol: str, weekly_df: pd.DataFrame, h4_df: pd.DataFrame, track: str) -> pd.DataFrame:
    """Builds features and targets for a single symbol."""
    
    # 1. Build the 22 features
    feats = build_features(symbol, weekly_df, h4_df, track)
    
    # 2. We need the path metrics to shift them for Week N+1 targets.
    # (This exact logic is inside features.py, we replicate it here to feed the target builder)
    w = weekly_df.sort_values("week_start_utc").reset_index(drop=True).copy()
    w["week_start_utc"] = pd.to_datetime(w["week_start_utc"], utc=True)
    w["week_end_utc"] = pd.to_datetime(w["week_end_utc"], utc=True)
    
    h4_sorted = h4_df.sort_values("timestamp_utc").copy()
    h4_sorted["timestamp_utc"] = pd.to_datetime(h4_sorted["timestamp_utc"], utc=True)
    h4_ts = h4_sorted["timestamp_utc"]
    
    path_rows = []
    for i in range(len(w)):
        mask = (h4_ts >= w["week_start_utc"].iloc[i]) & (h4_ts < w["week_end_utc"].iloc[i])
        path_rows.append(compute_4h_path_metrics(
            h4_sorted.loc[mask], w["open"].iloc[i], w["high"].iloc[i], w["low"].iloc[i], w["close"].iloc[i]
        ))
    path_df = pd.DataFrame(path_rows)

    # 3. Build targets (which appends N+1 logic and drops the last row)
    final_df = build_targets(feats, weekly_df, path_df)
    
    return final_df

def build_all(symbols_data: dict) -> pd.DataFrame:
    """
    Loops through all symbols and concatenates into the final matrix.
    symbols_data format: { "AUDCAD": (weekly_df, h4_df, "PRIMARY"), ... }
    """
    all_dfs = []
    for sym, (w_df, h4_df, track) in symbols_data.items():
        print(f"Building {sym}...")
        df = build_symbol(sym, w_df, h4_df, track)
        all_dfs.append(df)
        
    if not all_dfs:
        raise ValueError("No symbols provided to build_all")
        
    pooled = pd.concat(all_dfs, ignore_index=True)
    
    # Sort exactly as the spec demands
    pooled = pooled.sort_values(["symbol", "week_start_utc"]).reset_index(drop=True)
    
    return pooled
import numpy as np
import pandas as pd

def build_targets(features_df: pd.DataFrame, weekly_df: pd.DataFrame, path_df: pd.DataFrame) -> pd.DataFrame:
    """Appends N+1 targets and drops invalid rows."""
    out = features_df.copy()
    w = weekly_df.sort_values("week_start_utc").reset_index(drop=True)
    
    close_arr = w["close"].to_numpy(dtype=np.float64)
    high_arr = w["high"].to_numpy(dtype=np.float64)
    low_arr = w["low"].to_numpy(dtype=np.float64)
    n = len(w)
    
    # We need to re-derive std20 and atr20 for targets, OR we can pass them.
    # To keep targets self-contained, we'll recompute the minimal rolling stats needed.
    from research_fx.phase1.primitives import rolling_mean, rolling_std, true_range
    
    log_ret = np.full(n, np.nan, dtype=np.float64)
    log_ret[1:] = np.log(close_arr[1:] / close_arr[:-1])
    std20 = rolling_std(log_ret, 20)
    atr20 = rolling_mean(true_range(high_arr, low_arr, close_arr), 20)
    
    next_ret = np.full(n, np.nan, dtype=np.float64)
    next_ret[:-1] = (close_arr[1:] - close_arr[:-1]) / close_arr[:-1]
    
    next_ret_z = np.full(n, np.nan, dtype=np.float64)
    next_ret_z[:-1] = np.where(
        np.isnan(std20[:-1]) | (std20[:-1] == 0.0), np.nan, 
        next_ret[:-1] / std20[:-1]
    )
    
    next_dir = np.full(n, np.nan, dtype=np.float64)
    next_dir[:-1] = np.sign(next_ret[:-1])
    
    next_range_atr = np.full(n, np.nan, dtype=np.float64)
    next_range_atr[:-1] = np.where(
        np.isnan(atr20[:-1]) | (atr20[:-1] == 0.0), np.nan, 
        (high_arr[1:] - low_arr[1:]) / atr20[:-1]
    )
    
    next_vol = np.full(n, np.nan, dtype=np.float64)
    next_vol[:-1] = path_df["week_vol"].to_numpy()[1:] # 1 week shift
    
    # Re-calc vol_median20 for next_vol_ratio
    from research_fx.phase1.primitives import rolling_median
    vol_med20 = rolling_median(path_df["week_vol"].to_numpy(dtype=np.float64), 20)
    next_vol_ratio = np.full(n, np.nan, dtype=np.float64)
    next_vol_ratio[:-1] = np.where(
        np.isnan(vol_med20[:-1]) | (vol_med20[:-1] == 0.0), np.nan,
        next_vol[:-1] / vol_med20[:-1]
    )
    
    next_range = high_arr[1:] - low_arr[1:]
    next_close_pos = np.full(n, np.nan, dtype=np.float64)
    next_close_pos[:-1] = np.where(
        next_range > 0.0, 
        (close_arr[1:] - low_arr[1:]) / next_range, 
        0.5
    )
    
    next_high_day = np.full(n, np.nan, dtype=np.float64)
    next_high_day[:-1] = path_df["high_day"].to_numpy(dtype=np.float64)[1:]
    
    next_low_day = np.full(n, np.nan, dtype=np.float64)
    next_low_day[:-1] = path_df["low_day"].to_numpy(dtype=np.float64)[1:]
    
    next_hbl = np.full(n, np.nan, dtype=np.float64)
    next_hbl[:-1] = path_df["high_before_low"].to_numpy(dtype=np.float64)[1:]

    out["next_return"] = next_ret
    out["next_return_z"] = next_ret_z
    out["next_direction"] = next_dir
    out["next_range_atr"] = next_range_atr
    out["next_vol"] = next_vol
    out["next_vol_ratio"] = next_vol_ratio
    out["next_close_position"] = next_close_pos
    out["next_high_day"] = next_high_day
    out["next_low_day"] = next_low_day
    out["next_high_before_low"] = next_hbl

    # Drop the final row (no N+1 target exists)
    out = out.iloc[:-1].copy()

    # Drop targets that leak into 2026
    target_cols = [
        "next_return", "next_return_z", "next_direction", "next_range_atr",
        "next_vol", "next_vol_ratio", "next_close_position", 
        "next_high_day", "next_low_day", "next_high_before_low"
    ]
    is_2026_target = (out["week_id"] >= "2026-W01") | (out["week_end_utc"] > pd.Timestamp("2026-01-01", tz="UTC"))
    out.loc[is_2026_target, target_cols] = np.nan
    
    return out
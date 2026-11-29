import numpy as np
import pandas as pd
from research_fx.phase1.primitives import (
    rolling_mean, rolling_std, rolling_median, 
    rolling_percentile_rank, true_range, consecutive_sign, rolling_sum
)
from research_fx.phase1.week_path import compute_4h_path_metrics

def build_features(symbol: str, weekly_df: pd.DataFrame, h4_df: pd.DataFrame, track: str, cap: int = 6) -> pd.DataFrame:
    """Build features (N) without look-ahead."""
    w = weekly_df.sort_values("week_start_utc").reset_index(drop=True).copy()
    w["week_start_utc"] = pd.to_datetime(w["week_start_utc"], utc=True)
    w["week_end_utc"] = pd.to_datetime(w["week_end_utc"], utc=True)
    
    open_arr = w["open"].to_numpy(dtype=np.float64)
    high_arr = w["high"].to_numpy(dtype=np.float64)
    low_arr = w["low"].to_numpy(dtype=np.float64)
    close_arr = w["close"].to_numpy(dtype=np.float64)
    n = len(w)

    # --- Log returns & rolling statistics ---
    log_ret = np.full(n, np.nan, dtype=np.float64)
    log_ret[1:] = np.log(close_arr[1:] / close_arr[:-1])
    
    tr_arr = true_range(high_arr, low_arr, close_arr)
    atr20 = rolling_mean(tr_arr, 20)
    ma20 = rolling_mean(close_arr, 20)
    std20 = rolling_std(log_ret, 20)
    consec_dir = consecutive_sign(log_ret, cap)

    # --- Momentum 4w & z-score (THE FIX) ---
    momentum_4w = rolling_sum(log_ret, 4) # Strictly backward sum
    momentum_4w_z = np.where(
        np.isnan(std20) | (std20 == 0.0), 
        np.nan, 
        momentum_4w / (std20 * np.sqrt(4.0))
    )

    # --- Geometry features ---
    range_arr = high_arr - low_arr
    body_pct = np.where(open_arr != 0.0, (close_arr - open_arr) / open_arr, np.nan)
    body_ratio = np.where(range_arr > 0.0, np.abs(close_arr - open_arr) / range_arr, 0.0)
    upper_wick = np.where(range_arr > 0.0, (high_arr - np.maximum(open_arr, close_arr)) / range_arr, 0.0)
    lower_wick = np.where(range_arr > 0.0, (np.minimum(open_arr, close_arr) - low_arr) / range_arr, 0.0)
    close_pos = np.where(range_arr > 0.0, (close_arr - low_arr) / range_arr, 0.5)
    range_atr = np.where(np.isnan(atr20) | (atr20 == 0.0), np.nan, range_arr / atr20)
    
    gap_arr = np.full(n, np.nan, dtype=np.float64)
    gap_arr[1:] = np.abs(open_arr[1:] - close_arr[:-1])
    gap_atr = np.where(np.isnan(atr20) | (atr20 == 0.0), np.nan, gap_arr / atr20)
    
    dist_ma20_atr = np.where(
        np.isnan(atr20) | (atr20 == 0.0) | np.isnan(ma20), 
        np.nan, 
        (close_arr - ma20) / atr20
    )
    
    ret_z = np.where(np.isnan(std20) | (std20 == 0.0), np.nan, log_ret / std20)
    prev_return_z = np.full(n, np.nan, dtype=np.float64)
    prev_return_z[1:] = ret_z[:-1]

    # --- Path features (4H slicing) ---
    h4_sorted = h4_df.sort_values("timestamp_utc").copy()
    h4_sorted["timestamp_utc"] = pd.to_datetime(h4_sorted["timestamp_utc"], utc=True)
    h4_ts = h4_sorted["timestamp_utc"]
    
    path_rows = []
    for i in range(n):
        t_start = w["week_start_utc"].iloc[i]
        t_end = w["week_end_utc"].iloc[i]
        mask = (h4_ts >= t_start) & (h4_ts < t_end)
        path_rows.append(compute_4h_path_metrics(
            h4_sorted.loc[mask], open_arr[i], high_arr[i], low_arr[i], close_arr[i]
        ))
        
    path_df = pd.DataFrame(path_rows)
    week_vol = path_df["week_vol"].to_numpy(dtype=np.float64)
    
    week_vol_med20 = rolling_median(week_vol, 20)
    vol_pct_52w = rolling_percentile_rank(week_vol, 52)
    vol_ratio = np.where(
        np.isnan(week_vol_med20) | (week_vol_med20 == 0.0), 
        np.nan, 
        week_vol / week_vol_med20
    )

    is_partial = w["is_partial_week"].to_numpy(dtype=np.int8) if "is_partial_week" in w.columns else np.zeros(n, dtype=np.int8)
    month_arr = w["week_start_utc"].dt.month.to_numpy(dtype=np.int16)
    week_id_series = w["week_id"] if "week_id" in w.columns else w["week_start_utc"].dt.strftime("%G-W%V")
    is_warmup = np.where(week_id_series < "2015-W01", np.int8(1), np.int8(0))

    out = pd.DataFrame({
        "symbol": symbol,
        "week_id": week_id_series.astype(str),
        "week_start_utc": w["week_start_utc"],
        "week_end_utc": w["week_end_utc"],
        "track": track,
        "is_warmup": is_warmup,
        "is_partial_week": is_partial,
        "body_pct": body_pct,
        "body_ratio": body_ratio,
        "upper_wick_ratio": upper_wick,
        "lower_wick_ratio": lower_wick,
        "close_position": close_pos,
        "range_atr": range_atr,
        "gap_atr": gap_atr,
        "high_day": path_df["high_day"].to_numpy(dtype=np.int16),
        "low_day": path_df["low_day"].to_numpy(dtype=np.int16),
        "high_before_low": path_df["high_before_low"].to_numpy(dtype=np.int16),
        "high_session": path_df["high_session"].to_numpy(dtype=np.int16),
        "low_session": path_df["low_session"].to_numpy(dtype=np.int16),
        "path_efficiency": path_df["path_efficiency"].to_numpy(dtype=np.float64),
        "vol_ratio": vol_ratio,
        "upside_share": path_df["upside_share"].to_numpy(dtype=np.float64),
        "prev_return_z": prev_return_z,
        "momentum_4w_z": momentum_4w_z,
        "dist_ma20_atr": dist_ma20_atr,
        "consec_dir": consec_dir,
        "vol_percentile_52w": vol_pct_52w,
        "month": month_arr,
    })

    # THE GATE: Catch silent failures before they leave this function
    if out["momentum_4w_z"].notna().sum() == 0:
        raise ValueError(f"FATAL: momentum_4w_z is entirely NaN for {symbol}. Halting.")
        
    return out
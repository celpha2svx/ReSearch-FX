import numpy as np
import pandas as pd

def utc_hour_to_session(hour: int) -> int:
    """0-7 -> Asian (0), 8-11 -> London (1), 12-15 -> Overlap (2), 16-23 -> NY (3)."""
    if 0 <= hour <= 7: return 0
    if 8 <= hour <= 11: return 1
    if 12 <= hour <= 15: return 2
    return 3

def compute_4h_path_metrics(bars_4h: pd.DataFrame, week_open: float, week_high: float, week_low: float, week_close: float) -> dict:
    """Compute intra-week 4H path metrics strictly within the week's UTC window."""
    
    # Fallback if no 4H data exists for this week
    if bars_4h is None or len(bars_4h) == 0:
        week_range = week_high - week_low
        upside_share = (week_high - week_open) / week_range if week_range > 0 else 0.5
        return {
            "week_vol": np.nan, "high_day": 1, "low_day": 1,
            "high_session": 0, "low_session": 0, "high_before_low": 0,
            "path_efficiency": 0.0, "upside_share": float(np.clip(upside_share, 0.0, 1.0)),
        }

    h4 = bars_4h["high"].to_numpy(dtype=np.float64)
    l4 = bars_4h["low"].to_numpy(dtype=np.float64)
    c4 = bars_4h["close"].to_numpy(dtype=np.float64)
    
    # Ensure timestamp is timezone-aware
    ts4 = pd.to_datetime(bars_4h["timestamp_utc"], utc=True)

    # 1. Intra-week volatility
    if len(c4) > 1:
        lr4 = np.diff(np.log(c4))
        week_vol = float(np.std(lr4, ddof=0)) if len(lr4) > 0 else np.nan
    else:
        week_vol = np.nan

    # 2. High/Low indices (argmax/argmin return first occurrence in ties)
    high_idx = int(np.argmax(h4))
    low_idx = int(np.argmin(l4))
    
    high_ts = ts4.iloc[high_idx]
    low_ts = ts4.iloc[low_idx]

    # 3. Day of week (1=Mon ... 5=Fri, clamped)
    high_day = int(np.clip(high_ts.isoweekday(), 1, 5))
    low_day = int(np.clip(low_ts.isoweekday(), 1, 5))

    # 4. Sessions
    high_session = utc_hour_to_session(int(high_ts.hour))
    low_session = utc_hour_to_session(int(low_ts.hour))

    # 5. Sequence
    if high_idx == low_idx:
        high_before_low = 0  # Same bar
    else:
        high_before_low = 1 if high_idx < low_idx else 0

    # 6. Path efficiency
    if len(c4) > 1:
        denom = float(np.sum(np.abs(np.diff(c4))))
    else:
        denom = 0.0
    path_eff = abs(week_close - week_open) / denom if denom > 0.0 else 0.0

    # 7. Upside Share
    week_range = week_high - week_low
    upside_share = (week_high - week_open) / week_range if week_range > 0.0 else 0.5

    return {
        "week_vol": week_vol,
        "high_day": high_day,
        "low_day": low_day,
        "high_session": high_session,
        "low_session": low_session,
        "high_before_low": int(high_before_low),
        "path_efficiency": float(path_eff),
        "upside_share": float(upside_share),
    }
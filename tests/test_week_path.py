import pandas as pd
import numpy as np
from research_fx.phase1.week_path import compute_4h_path_metrics, utc_hour_to_session

def test_session_mapping():
    assert utc_hour_to_session(3) == 0   # Asian
    assert utc_hour_to_session(9) == 1   # London
    assert utc_hour_to_session(13) == 2  # Overlap
    assert utc_hour_to_session(18) == 3  # NY

def test_path_metrics_logic():
    # Fake 4H week: Monday, Wednesday (high), Friday (low)
    data = {
        "timestamp_utc": [
            "2024-01-01 08:00:00", # Mon London
            "2024-01-03 14:00:00", # Wed Overlap (HIGH)
            "2024-01-05 18:00:00", # Fri NY (LOW)
        ],
        "high": [1.1000, 1.1100, 1.0950],
        "low":  [1.0900, 1.1000, 1.0800],
        "close":[1.0950, 1.1050, 1.0850]
    }
    df = pd.DataFrame(data)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    
    # Fake weekly OHLC
    w_open, w_high, w_low, w_close = 1.0950, 1.1100, 1.0800, 1.0850
    
    res = compute_4h_path_metrics(df, w_open, w_high, w_low, w_close)
    
    assert res["high_day"] == 3          # Wednesday
    assert res["low_day"] == 5           # Friday
    assert res["high_session"] == 2      # Overlap
    assert res["low_session"] == 3       # NY
    assert res["high_before_low"] == 1   # High happened before Low
    assert res["upside_share"] > 0.0
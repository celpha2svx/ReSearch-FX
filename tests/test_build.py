import pytest
import pandas as pd
import numpy as np
from research_fx.phase1.build import build_symbol, build_all

@pytest.fixture
def mock_data():
    # Generate 30 weeks of dummy data
    weeks = pd.date_range(start="2020-01-05", periods=30, freq="W-SUN", tz="UTC")
    weekly = pd.DataFrame({
        "week_id": weeks.strftime("%G-W%V"),
        "week_start_utc": weeks - pd.Timedelta(days=7),
        "week_end_utc": weeks,
        "open": 1.0 + np.random.randn(30) * 0.01,
        "high": 1.02 + np.random.randn(30) * 0.01,
        "low": 0.98 + np.random.randn(30) * 0.01,
        "close": 1.0 + np.random.randn(30) * 0.01,
        "is_partial_week": 0
    })
    
    h4_dates = []
    for w in weeks:
        for d in range(6):
            h4_dates.append(w - pd.Timedelta(days=6) + pd.Timedelta(hours=d*4))
    
    h4 = pd.DataFrame({
        "timestamp_utc": h4_dates,
        "high": 1.02 + np.random.randn(len(h4_dates)) * 0.01,
        "low": 0.98 + np.random.randn(len(h4_dates)) * 0.01,
        "close": 1.0 + np.random.randn(len(h4_dates)) * 0.01
    })
    h4["timestamp_utc"] = pd.to_datetime(h4["timestamp_utc"], utc=True)
    return weekly, h4

def test_build_symbol(mock_data):
    weekly, h4 = mock_data
    df = build_symbol("TEST", weekly, h4, "PRIMARY")
    
    # Should be 29 rows (one dropped for target)
    assert len(df) == 29
    # Should contain all 22 features + 10 targets (plus metadata)
    assert "momentum_4w_z" in df.columns
    assert "next_return" in df.columns
    assert "next_high_before_low" in df.columns

def test_build_all(mock_data):
    weekly, h4 = mock_data
    symbols_data = {
        "TEST1": (weekly, h4, "PRIMARY"),
        "TEST2": (weekly, h4, "PRIMARY")
    }
    
    pooled = build_all(symbols_data)
    
    # 2 symbols * 29 rows each = 58 rows
    assert len(pooled) == 58
    # Verify sort order
    assert pooled["symbol"].iloc[0] == "TEST1"
    assert pooled["symbol"].iloc[-1] == "TEST2"
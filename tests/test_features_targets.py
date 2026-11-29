import numpy as np
import pandas as pd
import pytest
from research_fx.phase1.features import build_features
from research_fx.phase1.targets import build_targets

@pytest.fixture
def mock_data():
    # 30 weeks of fake weekly data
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
    
    # 4H data: 6 bars per week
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

def test_features_and_targets(mock_data):
    weekly, h4 = mock_data
    feats = build_features("TEST", weekly, h4, "PRIMARY")
    
    # 1. Test the Gemini bug fix
    assert feats["momentum_4w_z"].notna().sum() > 0, "momentum_4w_z is empty!"
    
    # 2. Test target alignment
    # Need to mock path_df for targets
    from research_fx.phase1.week_path import compute_4h_path_metrics
    
    path_rows = []
    for i in range(len(weekly)):
        mask = (h4["timestamp_utc"] >= weekly["week_start_utc"].iloc[i]) & (h4["timestamp_utc"] < weekly["week_end_utc"].iloc[i])
        path_rows.append(compute_4h_path_metrics(
            h4.loc[mask], weekly["open"].iloc[i], weekly["high"].iloc[i], weekly["low"].iloc[i], weekly["close"].iloc[i]
        ))
    path_df = pd.DataFrame(path_rows)
    
    final = build_targets(feats, weekly, path_df)
    
    # 3. Ensure last week was dropped (29 rows remain)
    assert len(final) == 29
    
    # 4. Ensure targets exist
    assert final["next_return"].notna().sum() == 29
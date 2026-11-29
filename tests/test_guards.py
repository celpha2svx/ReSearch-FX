import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from research_fx.phase1.guards import run_lookahead_guards

def test_guards_fire_on_leak(tmp_path):
    # Create a fake pooled df with a 2026 target
    df = pd.DataFrame({
        "symbol": ["TEST", "TEST"],
        "week_id": ["2025-W52", "2026-W01"],
        "week_start_utc": pd.to_datetime(["2025-12-28", "2026-01-04"], utc=True),
        "week_end_utc": pd.to_datetime(["2026-01-03", "2026-01-10"], utc=True),
        "track": ["PRIMARY", "PRIMARY"],
        "is_warmup": [0, 0],
        "is_partial_week": [0, 0],
        # 22 features (just dummy data)
        **{f"feat_{i}": [1.0, 2.0] for i in range(22)},
        # Targets
        "next_return": [0.01, 0.02],
        "next_return_z": [1.0, 2.0],
        "next_direction": [1, 1],
        "next_range_atr": [1.0, 1.0],
        "next_vol": [0.01, 0.01],
        "next_vol_ratio": [1.0, 1.0],
        "next_close_position": [0.5, 0.5],
        "next_high_day": [3, 3],
        "next_low_day": [5, 5],
        "next_high_before_low": [1, 1],
    })
    
    # We pass empty dicts for inputs to skip Guard 1 & 6 (or mock them)
    # We expect Guard 4 to FAIL because of 2026-W01
    with pytest.raises(RuntimeError, match="One or more look-ahead guards FAILED"):
        run_lookahead_guards(df, per_symbol_inputs={}, out_dir=tmp_path)
    
    # Verify the log was written
    assert (tmp_path / "lookahead_audit.log").exists()
import pandas as pd
import numpy as np
from research_fx.phase2.scaling import scale_features, FEATURE_COLS

def test_scaling():
    # Create a dummy dataframe with 3 rows. 
    # Row 1 & 2 have data, Row 0 has a NaN (simulating warm-up)
    data = {col: [np.nan, 1.0, 2.0] for col in FEATURE_COLS}
    df = pd.DataFrame(data)
    
    scaled_df = scale_features(df)
    
    # 1. Check if the NaN row was dropped
    assert len(scaled_df) == 2, "Warm-up row was not dropped!"
    
    # 2. Check if the scaled columns exist
    assert "body_pct_scaled" in scaled_df.columns
    assert "month_scaled" in scaled_df.columns
    
    # 3. Check math: RobustScaler centers the median. 
    # For [1.0, 2.0], the median is 1.5. 
    # (1.0 - 1.5) / IQR = (1.0 - 1.5) / 1.0 = -0.5
    assert np.isclose(scaled_df["body_pct_scaled"].iloc[0], -1.0)
    assert np.isclose(scaled_df["body_pct_scaled"].iloc[1], 1.0)
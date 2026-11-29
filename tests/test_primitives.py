import numpy as np
import pytest
from research_fx.phase1.primitives import rolling_sum, rolling_mean, consecutive_sign

def test_rolling_sum_no_nan_poisoning():
    # The classic Gemini bug scenario: A NaN in the first element
    arr = np.array([np.nan, 1.0, 2.0, 3.0, 4.0])
    out = rolling_sum(arr, window=2)
    
    # Window 2: [nan, 1], [1, 2], [2, 3], [3, 4]
    assert np.isnan(out[0])
    assert np.isnan(out[1]) # Because nan + 1.0 = nan
    assert out[2] == 3.0    # 1 + 2
    assert out[3] == 5.0    # 2 + 3

def test_rolling_sum_clean_data():
    arr = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    out = rolling_sum(arr, window=3)
    
    assert np.isnan(out[0])
    assert np.isnan(out[1])
    assert out[2] == 3.0
    assert out[3] == 3.0

def test_consecutive_sign():
    arr = np.array([1.0, 2.0, -1.0, -2.0, -3.0, 1.0])
    out = consecutive_sign(arr, cap=2)
    
    assert out[0] == 1
    assert out[1] == 2
    assert out[2] == -1
    assert out[3] == -2
    assert out[4] == -2 # Capped at -2
    assert out[5] == 1
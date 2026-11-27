import numpy as np
import pytest

from research_fx.numba_primitives import (
    consecutive_sign,
    rolling_mean,
    rolling_std,
    rolling_sum,
    true_range,
)


def test_rolling_sum_not_poisoned_by_leading_nan():
    """The momentum_4w_z all-NaN regression guard."""
    arr = np.array([np.nan, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    out = rolling_sum(arr, 4)
    assert np.isnan(out[3])                 # window 0..3 includes the NaN
    assert out[4] == pytest.approx(10.0)    # 1+2+3+4
    assert out[5] == pytest.approx(14.0)    # 2+3+4+5
    assert not np.all(np.isnan(out))        # NOT the all-NaN bug


def test_rolling_mean_is_backward_only():
    """No look-ahead at the primitive level: index i never sees i+1."""
    arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    out = rolling_mean(arr, 3)
    assert np.isnan(out[0]) and np.isnan(out[1])
    assert out[2] == pytest.approx(2.0)     # mean(1,2,3)
    assert out[3] == pytest.approx(3.0)     # mean(2,3,4)
    assert out[4] == pytest.approx(4.0)     # mean(3,4,5)


def test_momentum_zscore_is_populated_and_unit_scale():
    rng = np.random.default_rng(0)
    n = 400
    log_ret = rng.normal(0.0, 1.0, size=n)
    log_ret[0] = np.nan
    std20 = rolling_std(log_ret, 20)
    mom4 = rolling_sum(log_ret, 4)
    z = np.where(
        np.isnan(std20) | (std20 == 0.0) | np.isnan(mom4),
        np.nan,
        mom4 / (std20 * np.sqrt(4.0)),
    )
    valid = z[~np.isnan(z)]
    assert valid.size > 0
    assert valid.size == pytest.approx(n - 20, abs=2)   # gated by std20 warm-up
    assert abs(valid.std() - 1.0) < 0.3                 # z-scored -> std ~1


def test_consecutive_sign_caps_at_plus_minus_cap():
    r = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0], dtype=np.float64)
    out = consecutive_sign(r, 6)
    assert out[-2] == 6      # capped at +6
    assert out[-1] == -1     # sign flips


def test_true_range_first_row_is_high_minus_low():
    h = np.array([10.0, 12.0], dtype=np.float64)
    l = np.array([8.0, 9.0], dtype=np.float64)
    c = np.array([9.0, 11.0], dtype=np.float64)
    tr = true_range(h, l, c)
    assert tr[0] == pytest.approx(2.0)      # 10-8
    assert tr[1] == pytest.approx(3.0)      # max(12-9, |12-9|, |9-9|)
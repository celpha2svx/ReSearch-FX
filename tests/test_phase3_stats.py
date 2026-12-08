import numpy as np
from research_fx.phase3.stats import binomial_z_test, mann_whitney_test, chi_square_test, total_variation_distance

def test_binomial():
    # 60% win rate vs 50% baseline on 100 trades
    z = binomial_z_test(p_hat=0.60, p_null=0.50, n=100)
    assert np.isclose(z, 2.0)

def test_mann_whitney():
    g1 = np.array([1.0, 2.0, 3.0, 4.0])
    g2 = np.array([10.0, 11.0, 12.0, 13.0])
    stat, p = mann_whitney_test(g1, g2)
    assert p < 0.05

def test_chi_square():
    # Observed: 30 A, 20 B. Expected: 50/50 (25, 25)
    observed = np.array([30, 20])
    expected = np.array([0.5, 0.5])
    stat, p = chi_square_test(observed, expected)
    assert np.isclose(stat, 2.0) # (30-25)^2/25 + (20-25)^2/25 = 1 + 1 = 2
    assert p > 0.05

def test_tvd():
    d1 = np.array([0.5, 0.5])
    d2 = np.array([1.0, 0.0])
    tvd = total_variation_distance(d1, d2)
    assert np.isclose(tvd, 0.5) # |0.5-1| + |0.5-0| = 0.5 + 0.5 = 1.0. Half of that is 0.5
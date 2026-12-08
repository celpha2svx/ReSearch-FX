import numpy as np
from scipy import stats

def binomial_z_test(p_hat: float, p_null: float, n: int) -> float:
    """Calculates the z-score for a proportion test against a null baseline."""
    if n == 0:
        return 0.0
    se = np.sqrt(p_null * (1 - p_null) / n)
    if se == 0:
        return 0.0
    return (p_hat - p_null) / se

def mann_whitney_test(group1: np.ndarray, group2: np.ndarray) -> tuple[float, float]:
    """Returns U-statistic and p-value."""
    if len(group1) == 0 or len(group2) == 0:
        return 0.0, 1.0
    stat, p = stats.mannwhitneyu(group1, group2, alternative='two-sided')
    return float(stat), float(p)

def chi_square_test(observed: np.ndarray, expected: np.ndarray) -> tuple[float, float]:
    """Returns Chi-Square statistic and p-value."""
    # scipy's chisquare requires observed and expected to have the same sum
    # We scale expected to match observed sum
    expected_scaled = expected * (observed.sum() / expected.sum())
    stat, p = stats.chisquare(f_obs=observed, f_exp=expected_scaled)
    return float(stat), float(p)

def total_variation_distance(dist1: np.ndarray, dist2: np.ndarray) -> float:
    """Calculates TVD between two probability distributions."""
    return 0.5 * np.sum(np.abs(dist1 - dist2))
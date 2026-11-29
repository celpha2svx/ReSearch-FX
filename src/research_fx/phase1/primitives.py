import numpy as np
from numba import njit
import logging

logger = logging.getLogger(__name__)

def safe_njit(**njit_kwargs):
    """
    Wraps @njit to catch cache=True errors (common on some cloud/Colab setups).
    If cache=True fails, it logs a warning and falls back to cache=False.
    """
    def decorator(func):
        use_cache = njit_kwargs.get("cache", True)
        compiled = njit(**njit_kwargs)(func)
        
        def wrapper(*args, **kwargs):
            try:
                return compiled(*args, **kwargs)
            except Exception as exc:
                if use_cache:
                    logger.warning(
                        "cache=True failed for %s (%s). Retrying without cache.",
                        func.__name__, exc
                    )
                    fallback_kwargs = dict(njit_kwargs)
                    fallback_kwargs["cache"] = False
                    fallback_fn = njit(**fallback_kwargs)(func)
                    # Cache the fallback so it doesn't try to compile the broken one again
                    globals()[func.__name__] = fallback_fn
                    return fallback_fn(*args, **kwargs)
                raise
        wrapper.__name__ = func.__name__
        return wrapper
    return decorator

@safe_njit(cache=True)
def rolling_mean(arr, window):
    """Value at i = mean(arr[i-window+1 : i+1]). NaN where i < window-1."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if window <= 0 or n < window:
        return out
    cumsum = 0.0
    for i in range(n):
        cumsum += arr[i]
        if i >= window:
            cumsum -= arr[i - window]
        if i >= window - 1:
            out[i] = cumsum / window
    return out

@safe_njit(cache=True)
def rolling_sum(arr, window):
    """
    Naive backward loop. Immune to NaN poisoning from cumulative sums.
    This is the fix for the momentum_4w_z bug.
    """
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if window <= 0 or n < window:
        return out
    for i in range(window - 1, n):
        s = 0.0
        for j in range(i - window + 1, i + 1):
            s += arr[j]
        out[i] = s
    return out

@safe_njit(cache=True)
def rolling_std(arr, window):
    """Population std over the same backward window."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if window <= 0 or n < window:
        return out
    for i in range(window - 1, n):
        s = 0.0
        for j in range(i - window + 1, i + 1):
            s += arr[j]
        mu = s / window
        ss = 0.0
        for j in range(i - window + 1, i + 1):
            d = arr[j] - mu
            ss += d * d
        out[i] = np.sqrt(ss / window)
    return out

@safe_njit(cache=True)
def rolling_median(arr, window):
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if window <= 0 or n < window:
        return out
    for i in range(window - 1, n):
        buf = np.empty(window, dtype=np.float64)
        for j in range(window):
            buf[j] = arr[i - window + 1 + j]
        out[i] = np.median(buf)
    return out

@safe_njit(cache=True)
def rolling_percentile_rank(arr, window):
    """Rank of arr[i] within arr[i-window+1 : i+1], 0..1. Ties get 0.5."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if window <= 0 or n < window:
        return out
    for i in range(window - 1, n):
        cur = arr[i]
        lo = 0
        eq = 0
        for j in range(i - window + 1, i + 1):
            if arr[j] < cur:
                lo += 1
            elif arr[j] == cur:
                eq += 1
        out[i] = (lo + 0.5 * eq) / window
    return out

@safe_njit(cache=True)
def true_range(high, low, close):
    n = len(high)
    tr = np.empty(n, dtype=np.float64)
    if n == 0:
        return tr
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        m = hl if hl > hc else hc
        tr[i] = m if m > lc else lc
    return tr

@safe_njit(cache=True)
def consecutive_sign(returns, cap):
    """Signed count of consecutive same-sign returns, capped at ±cap."""
    n = len(returns)
    out = np.zeros(n, dtype=np.int32)
    for i in range(n):
        r = returns[i]
        if np.isnan(r) or r == 0.0:
            out[i] = 0
            continue
        sign = 1 if r > 0.0 else -1
        if i == 0:
            out[i] = sign
            continue
        prev = out[i - 1]
        if prev == 0:
            out[i] = sign
        elif prev > 0 and sign > 0:
            out[i] = min(prev + 1, cap)
        elif prev < 0 and sign < 0:
            out[i] = max(prev - 1, -cap)
        else:
            out[i] = sign
    return out
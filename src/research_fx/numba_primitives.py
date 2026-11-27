"""Backward-looking Numba primitives for ReSearch-FX Phase 1.

Contract (read before adding features):
  * Every function at index i uses arr[i-window+1 : i+1] ONLY. Never arr[i+1].
  * rolling_mean uses a running cumsum -> NOT NaN-safe. Feed it NaN-free arrays
    (true_range, close). For log_ret-derived features use rolling_sum instead.
  * rolling_sum / rolling_std / rolling_median / rolling_percentile_rank reset
    their accumulator each window, so a NaN only NaNs that window, not the tail.
    This is what keeps momentum_4w_z populated (the old all-NaN bug).
"""
import logging
from functools import wraps

import numpy as np
from numba import njit

logger = logging.getLogger("research_fx.numba")


def njit_safe(*dargs, **dkwargs):
    """@njit(cache=True) with auto-fallback to cache=False on first-call failure.

    Faithful to spec Section A: cache=True required; if it errors (e.g. unwritable
    cache dir under proot), recompile that one function without cache and LOG it.
    Never silences the original error.
    """
    def _decorator(func):
        use_cache = dkwargs.get("cache", True)
        compiled = njit(*dargs, **dkwargs)(func)
        holder = {"fallback": None}

        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return compiled(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - we re-raise after fallback
                if use_cache and holder["fallback"] is None:
                    logger.warning(
                        "cache=True failed for %s (%s); recompiling without cache.",
                        func.__name__, exc,
                    )
                    fb = dict(dkwargs)
                    fb["cache"] = False
                    holder["fallback"] = njit(*dargs, **fb)(func)
                    return holder["fallback"](*args, **kwargs)
                raise

        return wrapper

    # support both @njit_safe and @njit_safe(cache=True)
    if dargs and callable(dargs[0]) and not dkwargs:
        return _decorator(dargs[0])
    return _decorator


@njit_safe(cache=True)
def rolling_mean(arr, window):
    """mean(arr[i-window+1 : i+1]). NaN where i < window-1. NOT NaN-safe."""
    n = arr.shape[0]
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


@njit_safe(cache=True)
def rolling_sum(arr, window):
    """sum(arr[i-window+1 : i+1]). NaN if ANY value in that window is NaN.
    NaN-free per window -> safe for log_ret-based features (the momentum fix)."""
    n = arr.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if window <= 0 or n < window:
        return out
    for i in range(window - 1, n):
        s = 0.0
        bad = False
        for j in range(i - window + 1, i + 1):
            v = arr[j]
            if np.isnan(v):
                bad = True
                break
            s += v
        if not bad:
            out[i] = s
    return out


@njit_safe(cache=True)
def rolling_std(arr, window):
    """Population std over the same backward window."""
    n = arr.shape[0]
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


@njit_safe(cache=True)
def rolling_median(arr, window):
    n = arr.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if window <= 0 or n < window:
        return out
    for i in range(window - 1, n):
        buf = np.empty(window, dtype=np.float64)
        for j in range(window):
            buf[j] = arr[i - window + 1 + j]
        out[i] = np.median(buf)
    return out


@njit_safe(cache=True)
def rolling_percentile_rank(arr, window):
    """Rank of arr[i] within arr[i-window+1 : i+1], 0..1. Ties get 0.5."""
    n = arr.shape[0]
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


@njit_safe(cache=True)
def true_range(high, low, close):
    n = high.shape[0]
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


@njit_safe(cache=True)
def consecutive_sign(returns, cap):
    """Signed count of consecutive same-sign returns, capped at +/-cap."""
    n = returns.shape[0]
    out = np.zeros(n, dtype=np.int32)
    for i in range(n):
        r = returns[i]
        if np.isnan(r):
            out[i] = 0
            continue
        sign = 1 if r > 0 else (-1 if r < 0 else 0)
        if i == 0 or sign == 0:
            out[i] = sign
            continue
        prev = out[i - 1]
        if prev == 0:
            out[i] = sign
        elif prev > 0 and sign > 0:
            out[i] = prev + 1 if prev + 1 < cap else cap
        elif prev < 0 and sign < 0:
            out[i] = prev - 1 if prev - 1 > -cap else -cap
        else:
            out[i] = sign
    return out
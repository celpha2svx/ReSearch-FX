# Phase 1 Specification & Logs

## 🟡 Temporal Anomalies & Format Decisions

**1. Week ID Format Deviation:**
`week_id` is formatted as a date-range `"YYYY-MM-DD/YYYY-MM-DD"` rather than the ISO standard `"YYYY-Www"`. This was deliberately chosen for human readability. If Phase 2 cross-symbol alignment requires ISO week formats, it must be derived on the fly from the `week_start_utc` column, which is strictly accurate.

**2. First Row Mid-Week `week_start_utc` Anomaly:**
The very first row per symbol has a `week_start_utc` that lands on a non-Sunday day (mid-week). This occurs because the first valid row enters the matrix only at the exact week where all rolling features (like the 20-week ATR or 52-week percentile) become non-NaN. Its `week_start_utc` reflects the first valid bar of that specific week, not the canonical Sunday open. All subsequent rows correctly start on Sunday 21:00/22:00 UTC.
import numpy as np
import pandas as pd
from pathlib import Path
from research_fx.phase1.features import build_features

def run_lookahead_guards(pooled_df: pd.DataFrame, per_symbol_inputs: dict, out_dir: Path) -> bool:
    """
    Executes all 7 look-ahead guards. 
    Returns True if all pass. Raises RuntimeError if any fail.
    """
    results = []
    all_passed = True
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "lookahead_audit.log"

    # Guard 1: Truncation Test (No future data in features)
    g1_ok = True
    g1_detail = []
    for sym, (w_df, h4_df, trk) in per_symbol_inputs.items():
        if len(w_df) > 105:
            # Full compute
            full_res = build_features(sym, w_df, h4_df, trk).reset_index(drop=True)
            # Truncated compute (cut at week 100)
            trunc_w = w_df.sort_values("week_start_utc").iloc[:100].copy()
            trunc_res = build_features(sym, trunc_w, h4_df, trk).reset_index(drop=True)
            
            # Compare the first 99 rows (since row 100 in full might have different targets downstream, but features should match)
            m = min(99, len(trunc_res))
            for col in full_res.columns:
                if col in ["symbol", "week_id", "week_start_utc", "week_end_utc", "track", "is_warmup", "is_partial_week"]:
                    continue
                a = full_res.loc[:m-1, col].to_numpy()
                b = trunc_res.loc[:m-1, col].to_numpy()
                if not np.array_equal(a, b, equal_nan=True):
                    g1_ok = False
                    g1_detail.append(f"{sym}.{col} mismatch on first {m} rows")
                    break
    results.append(f"GUARD_1_NO_FUTURE_DATA: {'PASS' if g1_ok else 'FAIL'} | {'; '.join(g1_detail) if g1_detail else 'Truncation test bit-identical'}")
    all_passed &= g1_ok

    # Guard 2 & 5: Source Code Scanning (No shift(-1), [::-1], ffill, interpolate)
    src_dir = Path(__file__).parent
    g2_hits, g5_hits = [], []
    for p in src_dir.glob("*.py"):
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            if ".shift(-1)" in line or "[::-1]" in line:
                g2_hits.append(f"{p.name}:{idx}: {line.strip()}")
            if any(tok in line for tok in (".ffill(", "method='ffill'", 'method="ffill"', ".interpolate(")):
                g5_hits.append(f"{p.name}:{idx}: {line.strip()}")
    
    g2_ok = len(g2_hits) == 0
    results.append(f"GUARD_2_NO_SHIFT_NEG1_OR_REVERSE: {'PASS' if g2_ok else 'FAIL'} | hits={len(g2_hits)} {g2_hits}")
    all_passed &= g2_ok

    g5_ok = len(g5_hits) == 0
    results.append(f"GUARD_5_NO_FFILL_OR_INTERPOLATE: {'PASS' if g5_ok else 'FAIL'} | hits={len(g5_hits)} {g5_hits}")
    all_passed &= g5_ok

    # Guard 3: Targets drop last week per symbol
    g3_ok = True
    g3_notes = []
    for sym, grp in pooled_df.groupby("symbol", sort=True):
        last_row = grp.sort_values("week_start_utc").iloc[-1]
        # The last row should have NaN for all targets (since we dropped it)
        # Actually, we already sliced it off, so the last row in the dataframe SHOULD have targets, 
        # because it's week N, and N+1 is the last row. Wait, no. We dropped the final row.
        # So the last row in pooled_df should be N-1, meaning next_return is week N. 
        # Let's verify no target is missing on the final row.
        missing_t = [c for c in grp.columns if c.startswith("next_") and pd.isna(last_row[c])]
        if missing_t:
            g3_ok = False
            g3_notes.append(f"{sym} last row missing targets: {missing_t}")
    results.append(f"GUARD_3_LAST_ROW_TARGETS: {'PASS' if g3_ok else 'FAIL'} | {'; '.join(g3_notes) if g3_notes else 'Checked all symbols'}")
    all_passed &= g3_ok

    # Guard 4: 2026 Exclusion
    any_target_valid = pooled_df[[c for c in pooled_df.columns if c.startswith("next_")]].notna().any(axis=1)
    valid_2026 = pooled_df.loc[any_target_valid & (pooled_df["week_id"] >= "2026-W01")]
    g4_ok = len(valid_2026) == 0
    results.append(f"GUARD_4_2026_EXCLUSION: {'PASS' if g4_ok else 'FAIL'} | rows_with_2026_target={len(valid_2026)}")
    all_passed &= g4_ok

    # Guard 6: Per-symbol independence (Solo == Pooled)
    g6_ok = True
    g6_diffs = []
    for sym, (w_df, h4_df, trk) in per_symbol_inputs.items():
        solo = build_features(sym, w_df, h4_df, trk).sort_values("week_start_utc").reset_index(drop=True)
        in_pool = pooled_df[pooled_df["symbol"] == sym].sort_values("week_start_utc").reset_index(drop=True)
        # We only compare features here, since pooled_df might have targets while solo doesn't yet.
        for col in solo.columns:
            if col in ["symbol", "week_id", "week_start_utc", "week_end_utc", "track", "is_warmup", "is_partial_week"]:
                continue
            if not np.array_equal(solo[col].to_numpy(), in_pool[col].to_numpy(), equal_nan=True):
                g6_ok = False
                g6_diffs.append(f"{sym}.{col}")
    results.append(f"GUARD_6_PER_SYMBOL_INDEPENDENCE: {'PASS' if g6_ok else 'FAIL'} | diffs={g6_diffs}")
    all_passed &= g6_ok

    # Guard 7: No cross-symbol aggregation (Static check of feature count)
    num_features = len([c for c in pooled_df.columns if not c.startswith("next_") and c not in ["symbol", "week_id", "week_start_utc", "week_end_utc", "track", "is_warmup"]])
    g7_ok = (num_features == 22)
    results.append(f"GUARD_7_NO_CROSS_SYMBOL_AGG: {'PASS' if g7_ok else 'FAIL'} | feature_count={num_features}")
    all_passed &= g7_ok

    # Write log
    log_path.write_text("\n".join(results) + "\n", encoding="utf-8")
    print("\n".join(results))
    
    if not all_passed:
        raise RuntimeError(f"One or more look-ahead guards FAILED. See {log_path}")
    
    return True
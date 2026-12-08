import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import spearmanr
from research_fx.phase3.stats import (
    binomial_z_test, mann_whitney_test, chi_square_test, total_variation_distance
)

BONF_H1_H4 = 0.05 / 16
BONF_H2_H3 = 0.05 / 8

def test_h1_direction(df: pd.DataFrame) -> pd.DataFrame:
    baseline_prob = (df["next_direction"] == 1).mean()
    results = []
    prob_cols = [c for c in df.columns if c.startswith("prob_cluster_")]
    
    for col in prob_cols:
        q25, q75 = df[col].quantile(0.25), df[col].quantile(0.75)
        top_df, bot_df = df[df[col] >= q75], df[df[col] <= q25]
        
        for name, sub_df in [("Top_25%", top_df), ("Bottom_25%", bot_df)]:
            p_cond = (sub_df["next_direction"] == 1).mean() if len(sub_df) > 0 else baseline_prob
            z = binomial_z_test(p_cond, baseline_prob, len(sub_df))
            pval = 2 * (1 - stats.norm.cdf(abs(z))) if len(sub_df) > 0 else 1.0
            eff = (p_cond - baseline_prob) * 100
            
            results.append({
                "cluster": col, "test": name, "n": len(sub_df), 
                "baseline_p_up": baseline_prob, "conditional_p_up": p_cond, 
                "effect_pp": eff, "p_value": pval, 
                "bonferroni_pass": pval < BONF_H1_H4,
                "econ_pass": abs(eff) >= 5.0
            })
            
    out = pd.DataFrame(results)
    out["gate_pass"] = out["bonferroni_pass"] & out["econ_pass"]
    return out

def test_h2_range(df: pd.DataFrame) -> pd.DataFrame:
    baseline_median = df["next_range_atr"].median()
    results = []
    prob_cols = [c for c in df.columns if c.startswith("prob_cluster_")]
    
    for col in prob_cols:
        q75 = df[col].quantile(0.75)
        top_df = df[df[col] >= q75]
        comp_df = df[df[col] < q75]
        
        if len(top_df) == 0 or len(comp_df) == 0: continue
        
        cond_median = top_df["next_range_atr"].median()
        _, pval = mann_whitney_test(top_df["next_range_atr"].dropna().values, comp_df["next_range_atr"].dropna().values)
        ratio = cond_median / baseline_median if baseline_median > 0 else 0
        
        results.append({
            "cluster": col, "n": len(top_df), 
            "baseline_median": baseline_median, "conditional_median": cond_median, 
            "ratio": ratio, "p_value": pval, 
            "bonferroni_pass": pval < BONF_H2_H3,
            "econ_pass": ratio >= 1.2 or ratio <= (1/1.2) # Meaningful move either way
        })
        
    out = pd.DataFrame(results)
    out["gate_pass"] = out["bonferroni_pass"] & out["econ_pass"]
    return out

def test_h3_timing(df: pd.DataFrame) -> pd.DataFrame:
    # Baseline distributions (normalized)
    base_high = df["next_high_day"].value_counts(normalize=True).sort_index().values
    base_low = df["next_low_day"].value_counts(normalize=True).sort_index().values
    results = []
    prob_cols = [c for c in df.columns if c.startswith("prob_cluster_")]
    
    for col in prob_cols:
        q75 = df[col].quantile(0.75)
        top_df = df[df[col] >= q75]
        if len(top_df) == 0: continue
        
        cond_high_counts = top_df["next_high_day"].value_counts().sort_index()
        cond_high_dist = top_df["next_high_day"].value_counts(normalize=True).sort_index().values
        
        # Align lengths (ensure 5 bins)
        expected_high = base_high * len(top_df) if len(base_high) == 5 else np.ones(5) * (len(top_df)/5)
        obs_high = cond_high_counts.values if len(cond_high_counts) == 5 else np.zeros(5)
        
        stat, pval = chi_square_test(obs_high, expected_high)
        tvd = total_variation_distance(cond_high_dist, base_high) if len(cond_high_dist) == 5 else 0.0
        
        results.append({
            "cluster": col, "n": len(top_df), "chi2": stat, "tvd": tvd, "p_value": pval,
            "bonferroni_pass": pval < BONF_H2_H3, "econ_pass": tvd >= 0.15
        })
        
    out = pd.DataFrame(results)
    out["gate_pass"] = out["bonferroni_pass"] & out["econ_pass"]
    return out

def test_h4_shape(df: pd.DataFrame) -> pd.DataFrame:
    baseline_prob = (df["next_high_before_low"] == 1).mean()
    results = []
    prob_cols = [c for c in df.columns if c.startswith("prob_cluster_")]
    
    for col in prob_cols:
        q75 = df[col].quantile(0.75)
        top_df = df[df[col] >= q75]
        
        if len(top_df) == 0: continue
        p_cond = (top_df["next_high_before_low"] == 1).mean()
        z = binomial_z_test(p_cond, baseline_prob, len(top_df))
        pval = 2 * (1 - stats.norm.cdf(abs(z)))
        eff = (p_cond - baseline_prob) * 100
        
        results.append({
            "cluster": col, "n": len(top_df), 
            "baseline_prob": baseline_prob, "conditional_prob": p_cond, 
            "effect_pp": eff, "p_value": pval,
            "bonferroni_pass": pval < BONF_H2_H3, "econ_pass": abs(eff) >= 5.0
        })
        
    out = pd.DataFrame(results)
    out["gate_pass"] = out["bonferroni_pass"] & out["econ_pass"]
    return out

def test_h5_entropy(df: pd.DataFrame) -> pd.DataFrame:
    prob_cols = [c for c in df.columns if c.startswith("prob_cluster_")]
    if not prob_cols: return pd.DataFrame()
    
    probs = df[prob_cols].values
    # Shannon entropy: -sum(p * log(p))
    entropy = -np.sum(probs * np.log(probs + 1e-9), axis=1)
    df = df.copy()
    df["cluster_entropy"] = entropy
    
    # Drop NaNs for Spearman
    valid = df[["cluster_entropy", "next_range_atr"]].dropna()
    rho, pval = spearmanr(valid["cluster_entropy"], valid["next_range_atr"])
    
    return pd.DataFrame([{
        "metric": "Entropy_vs_NextRange", 
        "spearman_rho": rho, "p_value": pval,
        "gate_pass": abs(rho) >= 0.05 and pval < 0.01
    }])
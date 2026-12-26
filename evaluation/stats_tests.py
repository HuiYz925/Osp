"""Statistical testing framework for OSP experiments.

Section 4.1 of Jeon et al. 2022.
Implements the full statistical pipeline:
  1. Normality test (Shapiro-Wilk)
  2. Homogeneity of variance (Brown-Forsythe / Levene)
  3. Parametric: N-way ANOVA + Tukey's HSD post-hoc
  4. Non-parametric: Friedman test + Wilcoxon signed-rank post-hoc
  5. Multiple linear regression
  6. Bonferroni correction on all post-hoc p-values
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats as scipy_stats

try:
    import statsmodels.api as sm
    from statsmodels.stats.multicomp import pairwise_tukeyhsd
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

logger = logging.getLogger(__name__)


# ============================================================================
# Normality & Variance
# ============================================================================

def test_normality(data: np.ndarray, alpha: float = 0.05) -> Tuple[float, bool]:
    """Shapiro-Wilk normality test.  p > 0.05 → normally distributed."""
    stat, p = scipy_stats.shapiro(data)
    return float(p), p > alpha


def test_equal_variance(*groups: np.ndarray, center: str = "median") -> Tuple[float, bool]:
    """Brown-Forsythe (Levene with median centre).  p > 0.05 → equal variance."""
    stat, p = scipy_stats.levene(*groups, center=center)
    return float(p), p > alpha


# ============================================================================
# Parametric tests
# ============================================================================

def nway_anova(data_dict: Dict[str, np.ndarray]) -> Dict[str, float]:
    """N-way ANOVA via statsmodels OLS.

    Parameters
    ----------
    data_dict: {label: values} mapping for the categorical variable.

    Returns
    -------
    dict with F-statistic, p-value, and effect size η².
    """
    if not HAS_STATSMODELS:
        return {"F": float("nan"), "p": float("nan"), "eta_sq": float("nan")}

    # Build design matrix: one categorical variable
    all_data = []
    groups = []
    for label, vals in data_dict.items():
        all_data.extend(vals)
        groups.extend([label] * len(vals))

    # Create dummy variables
    unique_groups = sorted(set(groups))
    group_to_int = {g: i for i, g in enumerate(unique_groups)}
    X = np.array([group_to_int[g] for g in groups], dtype=float)
    X = sm.add_constant(X)
    y = np.array(all_data, dtype=float)

    try:
        model = sm.OLS(y, X).fit()
        f_val = float(model.fvalue)
        p_val = float(model.f_pvalue)
        rsq = float(model.rsquared)
    except Exception:
        f_val, p_val, rsq = float("nan"), float("nan"), float("nan")

    return {"F": f_val, "p": p_val, "eta_sq": rsq}


def tukey_hsd(data_dict: Dict[str, np.ndarray],
              alpha: float = 0.05) -> Dict[Tuple[str, str], float]:
    """Tukey's HSD post-hoc test with Bonferroni correction."""
    all_data = []
    groups = []
    for label, vals in data_dict.items():
        all_data.extend(vals)
        groups.extend([label] * len(vals))

    try:
        tukey = pairwise_tukeyhsd(all_data, groups, alpha=alpha)
    except Exception:
        return {}

    results = {}
    # Parse Tukey results into (group1, group2) → p-value dict
    # The TukeyHSD result is a SimpleTable; extract the data
    try:
        df = pd.DataFrame(data=tukey.summary().data[1:],
                          columns=tukey.summary().data[0])
        for _, row in df.iterrows():
            g1, g2 = row["group1"], row["group2"]
            p = float(row["p-adj"])
            results[(g1, g2)] = p
    except Exception:
        # Manual Bonferroni correction on pairwise t-tests
        import itertools
        from scipy import stats
        unique_groups = sorted(set(groups))
        n_comparisons = len(unique_groups) * (len(unique_groups) - 1) // 2
        for g1, g2 in itertools.combinations(unique_groups, 2):
            d1 = np.array([v for v, g in zip(all_data, groups) if g == g1])
            d2 = np.array([v for v, g in zip(all_data, groups) if g == g2])
            try:
                t_stat, p_raw = scipy_stats.ttest_ind(d1, d2)
                p_corrected = min(p_raw * n_comparisons, 1.0)  # Bonferroni
                results[(g1, g2)] = float(p_corrected)
            except Exception:
                results[(g1, g2)] = 1.0

    return results


# ============================================================================
# Non-parametric tests
# ============================================================================

def friedman_test(*groups: np.ndarray) -> Tuple[float, float]:
    """Friedman test for repeated measures.  Non-parametric alternative to ANOVA."""
    stat, p = scipy_stats.friedmanchisquare(*groups)
    return float(stat), float(p)


def wilcoxon_posthoc(
    data_dict: Dict[str, np.ndarray],
    alpha: float = 0.05,
) -> Dict[Tuple[str, str], float]:
    """Wilcoxon signed-rank post-hoc with Bonferroni correction."""
    import itertools
    results = {}
    unique_groups = sorted(data_dict.keys())
    n_comparisons = len(unique_groups) * (len(unique_groups) - 1) // 2

    for g1, g2 in itertools.combinations(unique_groups, 2):
        d1 = data_dict[g1]
        d2 = data_dict[g2]
        # Trim to equal length
        min_len = min(len(d1), len(d2))
        try:
            stat, p_raw = scipy_stats.wilcoxon(d1[:min_len], d2[:min_len])
            p_corrected = min(p_raw * n_comparisons, 1.0)
            results[(g1, g2)] = float(p_corrected)
        except Exception:
            results[(g1, g2)] = 1.0

    return results


# ============================================================================
# Statistical decision pipeline
# ============================================================================

def run_statistical_pipeline(
    data_dict: Dict[str, np.ndarray],
    alpha: float = 0.05,
) -> Dict[str, any]:
    """Run the full statistical pipeline for one experiment.

    Steps:
      1. Test normality for each group.
      2. If all normal → parametric ANOVA + Tukey.
      3. Otherwise → Friedman + Wilcoxon post-hoc.

    Returns
    -------
    dict with test results and recommendations.
    """
    results = {
        "normality": {},
        "all_normal": True,
        "test_type": "parametric",
        "omnibus_test": {},
        "posthoc": {},
    }

    # Step 1: Normality
    for label, vals in data_dict.items():
        p, is_normal = test_normality(np.array(vals), alpha)
        results["normality"][label] = {"p": p, "is_normal": is_normal}
        if not is_normal:
            results["all_normal"] = False

    # Step 2: Select test
    if results["all_normal"]:
        results["test_type"] = "parametric"
        results["omnibus_test"] = nway_anova(data_dict)
        results["posthoc"] = tukey_hsd(data_dict, alpha)
    else:
        results["test_type"] = "non_parametric"
        groups = [np.array(v) for v in data_dict.values()]
        # Friedman requires equal-length groups
        min_len = min(len(g) for g in groups)
        trimmed = tuple(g[:min_len] for g in groups)
        stat, p = friedman_test(*trimmed)
        results["omnibus_test"] = {"statistic": stat, "p": p}
        results["posthoc"] = wilcoxon_posthoc(data_dict, alpha)

    return results


# ============================================================================
# Multiple linear regression
# ============================================================================

def multiple_linear_regression(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Optional[List[str]] = None,
) -> Dict[str, any]:
    """Multiple linear regression to quantify factor importance.

    Section 4.1 — analyses the effect of number of users, method type,
    and room size on performance.
    """
    if not HAS_STATSMODELS or len(X) < 4:
        return {"R2": float("nan"), "coeffs": {}, "p_values": {}}

    try:
        X_sm = sm.add_constant(X)
        model = sm.OLS(y, X_sm).fit()
        names = (feature_names or [f"x{i}" for i in range(X.shape[1])])
        coeffs = {"const": float(model.params[0])}
        p_vals = {"const": float(model.pvalues[0])}
        for i, name in enumerate(names):
            coeffs[name] = float(model.params[i + 1])
            p_vals[name] = float(model.pvalues[i + 1])
        return {
            "R2": float(model.rsquared),
            "R2_adj": float(model.rsquared_adj),
            "F": float(model.fvalue),
            "F_p": float(model.f_pvalue),
            "coeffs": coeffs,
            "p_values": p_vals,
        }
    except Exception:
        return {"R2": float("nan"), "coeffs": {}, "p_values": {}}

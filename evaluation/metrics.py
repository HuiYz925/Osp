"""Evaluation metrics for OSP experiments.

Section 4.1 of Jeon et al. 2022.
Primary metrics:
  - T:  Total number of resets per episode
  - MDbR: Mean Distance between Resets = total virtual walk distance / T
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def total_resets(reset_counts: List[int]) -> int:
    """Total reset count T across all users in one episode.

    Section 4.1 — T = sum of all reset events.
    """
    return int(sum(reset_counts))


def mean_distance_between_resets(
    total_virtual_walk: float, total_reset_count: int,
) -> float:
    """MDbR = total virtual walking distance / number of resets.

    Section 4.1 — greater MDbR means the user walked longer
    between resets, indicating better redirection performance.

    Parameters
    ----------
    total_virtual_walk: float
        Sum of virtual walking distances across all users (m).
    total_reset_count: int
        Total reset count T.  If 0, returns inf.

    Returns
    -------
    MDbR: float
    """
    if total_reset_count <= 0:
        return float("inf")
    return total_virtual_walk / total_reset_count


def compute_episode_metrics(
    per_user_resets: List[int],
    per_user_boundary_resets: List[int],
    per_user_shutter_resets: List[int],
    per_user_virtual_walk: List[float],
    per_user_user_resets: List[int] = None,
) -> Dict[str, float]:
    """Compute all metrics for a single episode.

    ``per_user_user_resets`` is optional so existing callers keep working;
    when given it is reported separately (T already includes it, since the
    counter lives in ``UserAgent.cumulative_resets`` too).

    Returns
    -------
    dict with keys:
        total_resets, boundary_resets, shutter_resets, user_resets,
        total_virtual_walk, MDbR
    """
    T = total_resets(per_user_resets)
    total_walk = float(np.sum(per_user_virtual_walk))
    mdbr = mean_distance_between_resets(total_walk, T)
    user_resets = (float(np.sum(per_user_user_resets))
                   if per_user_user_resets is not None else 0.0)

    return {
        "total_resets": float(T),
        "boundary_resets": float(np.sum(per_user_boundary_resets)),
        "shutter_resets": float(np.sum(per_user_shutter_resets)),
        "user_resets": user_resets,
        "total_virtual_walk": total_walk,
        "MDbR": mdbr,
    }


def compute_aggregate_metrics(
    all_episode_metrics: List[Dict[str, float]],
) -> Dict[str, Dict[str, float]]:
    """Compute mean and std across multiple episode runs.

    Section 4.1 — each configuration is run 100 times; report mean ± std.
    """
    keys = ["total_resets", "boundary_resets", "shutter_resets",
            "user_resets", "total_virtual_walk", "MDbR"]
    result = {}
    for key in keys:
        values = [m[key] for m in all_episode_metrics if m[key] != float("inf")]
        if values:
            result[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
        else:
            result[key] = {"mean": float("nan"), "std": float("nan"),
                            "min": float("nan"), "max": float("nan")}
    return result


def jains_fairness_index(reset_counts: List[float]) -> float:
    """Jain's fairness index for reset distribution across users.

    F = (Σ x_i)² / (n · Σ x_i²)
    1.0 = perfectly fair; 1/n = maximally unfair.
    """
    n = len(reset_counts)
    if n == 0:
        return float("nan")
    x = np.array(reset_counts, dtype=np.float64)
    sum_x = float(np.sum(x))
    sum_x2 = float(np.sum(x ** 2))
    if sum_x2 < 1e-9:
        return 1.0
    return (sum_x ** 2) / (n * sum_x2)

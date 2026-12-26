"""Paper-style result plotting for OSP experiments.

Section 4.1 / Figure 8 of Jeon et al. 2022.
Produces publication-quality line plots comparing OSP variants against
baselines across room sizes and user counts.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

logger = logging.getLogger(__name__)


# Paper colour palette (OSPs in warm colours, baselines in cool)
METHOD_COLORS = {
    "OSP-S2C":    "#e74c3c",   # red
    "OSP-APF-SC": "#e67e22",   # orange
    "OSP-ARC":    "#f39c12",   # gold
    "UP-S2C":     "#3498db",   # blue
    "UP-APF-SC":  "#2980b9",   # dark blue
    "S2C":        "#2ecc71",   # green
    "APF-SC":     "#27ae60",   # dark green
    "ARC-M":      "#9b59b6",   # purple
}

METHOD_MARKERS = {
    "OSP-S2C":    "o",
    "OSP-APF-SC": "s",
    "OSP-ARC":    "D",
    "UP-S2C":     "^",
    "UP-APF-SC":  "v",
    "S2C":        "<",
    "APF-SC":     ">",
    "ARC-M":      "p",
}


# ============================================================================
# Main plotting function
# ============================================================================

def plot_total_resets_vs_users(
    results: Dict[str, Dict[int, Dict[str, float]]],
    title: str = "Total Resets vs. Number of Users",
    save_path: str = "results_plot.png",
    figsize: Tuple[int, int] = (10, 6),
):
    """Paper Figure 8 style: x = num_users, y = total resets.

    Parameters
    ----------
    results: {method: {num_users: {"mean": float, "std": float}, ...}, ...}
    title: str
    save_path: str
    figsize: (width, height)
    """
    if not HAS_MPL:
        logger.warning("matplotlib not available, skipping plot")
        return

    fig, ax = plt.subplots(figsize=figsize)

    for method, user_data in results.items():
        if not user_data:
            continue
        users = sorted(user_data.keys())
        means = [user_data[u]["mean"] for u in users]
        stds = [user_data[u]["std"] for u in users]

        color = METHOD_COLORS.get(method, "#333333")
        marker = METHOD_MARKERS.get(method, "x")

        ax.errorbar(
            users, means, yerr=stds,
            color=color, marker=marker, markersize=8,
            linewidth=2, capsize=5, capthick=2,
            label=method,
        )

    ax.set_xlabel("Number of Concurrent Users", fontsize=13)
    ax.set_ylabel("Total Number of Resets (T)", fontsize=13)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="upper left", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(sorted(set.union(*(set(d.keys()) for d in results.values() if d))))

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved plot to %s", save_path)


def plot_mdbr_vs_users(
    results: Dict[str, Dict[int, Dict[str, float]]],
    save_path: str = "mdbr_plot.png",
):
    """Paper Figure 8 (MDbR variant): x = num_users, y = MDbR."""
    if not HAS_MPL:
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    for method, user_data in results.items():
        users = sorted(user_data.keys())
        means = [user_data[u]["mean"] for u in users]
        stds = [user_data[u]["std"] for u in users]

        color = METHOD_COLORS.get(method, "#333333")
        marker = METHOD_MARKERS.get(method, "x")

        ax.errorbar(
            users, means, yerr=stds,
            color=color, marker=marker, markersize=8,
            linewidth=2, capsize=5, capthick=2,
            label=method,
        )

    ax.set_xlabel("Number of Concurrent Users", fontsize=13)
    ax.set_ylabel("MDbR (m)", fontsize=13)
    ax.set_title("Mean Distance between Resets vs. Users", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved plot to %s", save_path)


def plot_bar_comparison(
    data: Dict[str, float],
    xlabel: str = "Method",
    ylabel: str = "Total Resets",
    title: str = "Method Comparison",
    save_path: str = "bar_comparison.png",
):
    """Simple bar chart comparing methods."""
    if not HAS_MPL:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    methods = list(data.keys())
    values = list(data.values())
    colors = [METHOD_COLORS.get(m, "#3498db") for m in methods]

    bars = ax.bar(methods, values, color=colors, edgecolor="white", linewidth=0.8)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel(xlabel, fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.tick_params(axis="x", rotation=30)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved bar chart to %s", save_path)

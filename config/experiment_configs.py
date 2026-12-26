"""Exact experiment configurations for E1, E2, and E3.

Based on Section 4.1 of Jeon et al. 2022.
Every configuration dict is self-contained so batch runners can
simply unpack it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from config.constants import (
    TINY_ROOM_SIZE, TINY_ROOM_MAX_USERS,
    SMALL_ROOM_SIZE, SMALL_ROOM_MAX_USERS,
    MEDIUM_ROOM_SIZE, MEDIUM_ROOM_MAX_USERS,
    LARGE_ROOM_SIZE, LARGE_ROOM_MAX_USERS,
    VIRTUAL_ROOM_SIZE,
    COMPARISON_METHODS,
    E3_OBSTACLES,
    EXPERIMENT_RUNS,
)


# ============================================================================
# Room × User-count grid  (Section 4.1)
# ============================================================================

#: (room_size_m, max_users, label)
ROOM_CONFIGS: List[Tuple[float, int, str]] = [
    (TINY_ROOM_SIZE, TINY_ROOM_MAX_USERS, "tiny"),
    (SMALL_ROOM_SIZE, SMALL_ROOM_MAX_USERS, "small"),
    (MEDIUM_ROOM_SIZE, MEDIUM_ROOM_MAX_USERS, "medium"),
    (LARGE_ROOM_SIZE, LARGE_ROOM_MAX_USERS, "large"),
]


# ============================================================================
# Experiment E1  (Section 4.1)
# ============================================================================

@dataclass
class E1Config:
    """E1: Large exploration performance."""
    name: str = "E1_LargeExploration"
    path_mode: str = "large_exploration"   # fixed large-exploration paths
    room_configs: List[Tuple[float, int, str]] = field(
        default_factory=lambda: ROOM_CONFIGS.copy()
    )
    user_counts: Tuple[int, ...] = (2, 3, 5, 7, 10)
    comparison_methods: List[str] = field(
        default_factory=lambda: COMPARISON_METHODS.copy()
    )
    runs_per_config: int = EXPERIMENT_RUNS
    include_obstacles: bool = False
    episode_steps: int = 16200  # 3 min @ 90 Hz


# ============================================================================
# Experiment E2  (Section 4.1)
# ============================================================================

@dataclass
class E2Config:
    """E2: Mixed exploration performance."""
    name: str = "E2_MixedExploration"
    path_mode: str = "mixed_exploration"   # mixed (small + large + idling)
    room_configs: List[Tuple[float, int, str]] = field(
        default_factory=lambda: ROOM_CONFIGS.copy()
    )
    user_counts: Tuple[int, ...] = (2, 3, 5, 7, 10)
    comparison_methods: List[str] = field(
        default_factory=lambda: COMPARISON_METHODS.copy()
    )
    runs_per_config: int = EXPERIMENT_RUNS
    include_obstacles: bool = False
    episode_steps: int = 16200


# ============================================================================
# Experiment E3  (Section 4.1)
# ============================================================================

@dataclass
class E3Config:
    """E3: Obstacle environment performance."""
    name: str = "E3_Obstacle"
    path_mode: str = "mixed_exploration"
    # E3 only tested on 20×20 m room with obstacles (Section 4.1)
    room_configs: List[Tuple[float, int, str]] = field(
        default_factory=lambda: [(MEDIUM_ROOM_SIZE, MEDIUM_ROOM_MAX_USERS, "medium")]
    )
    user_counts: Tuple[int, ...] = (2, 3, 5, 7, 10)
    comparison_methods: List[str] = field(
        default_factory=lambda: COMPARISON_METHODS.copy()
    )
    runs_per_config: int = EXPERIMENT_RUNS
    include_obstacles: bool = True
    obstacles: List[Tuple[float, float, float, float]] = field(
        default_factory=lambda: E3_OBSTACLES.copy()
    )
    episode_steps: int = 16200
    # S2C-based methods switch to 2:1-Turn resetter in E3  (Williams 2007)
    s2c_use_21turn: bool = True


# ============================================================================
# Convenience aggregator
# ============================================================================

EXPERIMENT_CONFIGS = {
    "E1": E1Config(),
    "E2": E2Config(),
    "E3": E3Config(),
}

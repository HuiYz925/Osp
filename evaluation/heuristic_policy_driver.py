"""Hand-crafted seed-offset rules — the "ceiling" test for OSP training.

Why this exists
---------------
The learned OSP policy has exactly one lever: a per-user 2-D offset applied
to the Voronoi seed (``seed = position + offset``).  Before spending more GPU
hours on training it is worth knowing how much a *hand-crafted* offset rule
can move the reset count in this simulator:

* if a simple rule clearly beats the zero-offset baseline, the action space
  has leverage and more training is worthwhile;
* if even a tuned rule cannot get below the baseline, the bottleneck is
  structural (users reset for reasons offsets cannot fix) and more training
  will not produce the paper's margin.

Modes
-----
zero      no offset — seeds are the user positions.  This isolates the effect
          of re-partitioning *every step* from the effect of the offset itself.
forward   along the user's physical heading: the Voronoi cell is pushed ahead
          of the walker, giving more room in the direction of travel.
backward  opposite the heading.
center    toward the room centroid.
away      away from the room centroid (toward the nearest wall).
random    random unit direction, fixed magnitude (control: should not help).

Usage
-----
``--policy-checkpoint heuristic:<mode>:<magnitude_m>``, e.g.
``--policy-checkpoint heuristic:forward:1.5``.  ``zero`` ignores the
magnitude.  Same ``reset`` / ``get_offsets`` interface as
:class:`~evaluation.osp_policy_driver.OSPPolicyDriver`, so the partitioner,
shutters, controllers, reset executors and metrics are untouched.
"""

from __future__ import annotations

import logging

import numpy as np

from evaluation.offset_constraint import (
    apply_containment_guard,
    apply_inter_user_constraint,
)

logger = logging.getLogger(__name__)

MODES = ("zero", "forward", "backward", "center", "away", "random")


class HeuristicPolicyDriver:
    """Produces deterministic (or random) seed offsets from a hand rule."""

    def __init__(
        self,
        num_users: int,
        mode: str = "zero",
        magnitude: float = 1.0,
        seed: int = 0,
    ):
        if mode not in MODES:
            raise ValueError(
                f"Unknown heuristic mode {mode!r}; expected one of {MODES}"
            )
        self.num_users = int(num_users)
        self.mode = mode
        self.magnitude = float(magnitude)
        self._seed = int(seed)
        self._rng = np.random.RandomState(self._seed)

    # ------------------------------------------------------------------
    def reset(self, users, phy, vir, subspaces, centroids) -> None:
        # Reproducible randomness per episode (batch_simulator creates the
        # driver once per configuration and calls reset once per episode).
        self._rng = np.random.RandomState(self._seed)

    # ------------------------------------------------------------------
    def get_offsets(self, users, phy, vir, subspaces, centroids) -> np.ndarray:
        """Return (num_users, 2) seed offsets in metres."""
        offsets = np.zeros((self.num_users, 2), dtype=float)
        if self.mode == "zero":
            return offsets

        room = phy.walkable_area
        centroid = np.array([room.centroid.x, room.centroid.y], dtype=float)
        user_list = list(users.values())

        for i, user in enumerate(user_list):
            if self.mode == "forward":
                direction = np.asarray(user.phy_fwd, dtype=float)
            elif self.mode == "backward":
                direction = -np.asarray(user.phy_fwd, dtype=float)
            elif self.mode == "center":
                direction = centroid - user.phy_pos
            elif self.mode == "away":
                direction = user.phy_pos - centroid
            else:  # random
                direction = self._rng.randn(2)

            norm = float(np.linalg.norm(direction))
            if norm > 1e-9:
                offsets[i] = direction / norm * self.magnitude

        # Same two guards as PredictionPolicyDriver: keep each user inside
        # their own cell, then respect the inter-user separation margin.
        offsets = apply_containment_guard(offsets, users, self.num_users)
        return apply_inter_user_constraint(offsets, users, self.num_users)

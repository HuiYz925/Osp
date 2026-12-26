"""Seed-offset driver backed by the Hirt et al. 2022 short-term predictor.

Drop-in replacement for :class:`~evaluation.osp_policy_driver.OSPPolicyDriver`:
same ``reset`` / ``get_offsets`` interface, same offset units, same inter-user
distance constraint.  The only difference is WHERE the offset comes from:

    OSPPolicyDriver        seed = position + SAC/LSTM-learned offset
    PredictionPolicyDriver seed = position + short-term predicted displacement

Because the partitioner, shutters, reset executors, controllers and metrics are
untouched, an ``OSP-*`` vs ``PRED-*`` comparison is a same-conditions A/B test
of "learned offset" versus "predicted offset"; ``OSP-*`` run without a
checkpoint is the zero-prediction geometric placeholder.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Dict

import numpy as np

from evaluation.offset_constraint import (
    apply_containment_guard,
    apply_inter_user_constraint,
)
from prediction.hirt_model import HirtModelConfig, predict_offset

logger = logging.getLogger(__name__)

#: How much of the already walked path (metres) is fed to the bundle fit.
HISTORY_METRES: float = 1.0

#: Hard cap on stored samples per user (keeps memory bounded at 90 Hz).
HISTORY_SAMPLES: int = 240


class PredictionPolicyDriver:
    """Produces seed offsets from short-term path prediction (no training)."""

    def __init__(
        self,
        num_users: int,
        shape: str = "lemniscate",
        trajectory: str = "linear",
        horizon: float = 1.5,
        history_metres: float = HISTORY_METRES,
    ):
        self.num_users = num_users
        self.cfg = HirtModelConfig(shape=shape, trajectory=trajectory, horizon=horizon)
        self.history_metres = float(history_metres)
        self._hist: Dict[str, deque] = {}

    # ------------------------------------------------------------------
    def reset(self, users, phy, vir, subspaces, centroids) -> None:
        """Start a fresh history from the current positions."""
        self._hist = {name: deque(maxlen=HISTORY_SAMPLES) for name in users}
        for name, user in users.items():
            self._hist[name].append(np.array(user.phy_pos, dtype=float))

    # ------------------------------------------------------------------
    def _push_and_trim(self, name: str, p: np.ndarray) -> np.ndarray:
        """Append a position and keep only the trailing ``history_metres``."""
        buf = self._hist.setdefault(name, deque(maxlen=HISTORY_SAMPLES))
        buf.append(np.asarray(p, dtype=float).copy())
        pts = np.asarray(list(buf), dtype=float)
        if len(pts) < 2:
            return pts
        d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(d)])
        total = float(s[-1])
        if total <= self.history_metres:
            return pts
        cut = int(np.searchsorted(s, total - self.history_metres))
        cut = max(0, min(cut, len(pts) - 1))
        return pts[cut:]

    # ------------------------------------------------------------------
    def get_offsets(self, users, phy, vir, subspaces, centroids) -> np.ndarray:
        """Return (num_users, 2) predicted seed offsets in metres."""
        offsets = np.zeros((self.num_users, 2), dtype=float)
        for i, (name, user) in enumerate(users.items()):
            recent = self._push_and_trim(name, np.asarray(user.phy_pos, dtype=float))
            if getattr(user, "is_resetting", False):
                # rotating in place: there is no walking direction to extend
                continue
            offsets[i] = predict_offset(
                np.asarray(user.phy_pos, dtype=float),
                float(user.phy_heading),
                recent,
                self.cfg,
            )
        offsets = apply_containment_guard(offsets, users, self.num_users)
        return apply_inter_user_constraint(offsets, users, self.num_users)

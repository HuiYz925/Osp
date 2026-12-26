"""Trained-policy driver for OSP evaluation methods.

Replaces the geometric Voronoi placeholder in batch_simulator's OSP-* methods
with the learned SAC policy: seed = user position + policy offset, re-partition
every step — matching the training loop of OSPGymEnv exactly.

Usage (from main_eval.py):
    python main_eval.py --experiment E1 --runs 10 \
        --policy-checkpoint checkpoints/osp_final.pt
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

from config.constants import (
    ACTION_DIM_PER_USER,
    LSTM_SEQ_LEN,
    STATE_DIM_PER_USER,
)
from evaluation.offset_constraint import OFFSET_SCALE, apply_inter_user_constraint
from rl.networks import create_osp_policy
from rl.sac_agent import SACAgent

logger = logging.getLogger(__name__)


class OSPPolicyDriver:
    """Wraps a trained SAC policy and produces seed-point offsets for a
    batch_simulator episode.  Mirrors OSPGymEnv's state construction and
    action scaling so the policy sees the same inputs as in training."""

    def __init__(self, checkpoint_path: str, num_users: int, device: str = "cpu"):
        self.num_users = num_users
        self.state_dim = STATE_DIM_PER_USER * num_users
        self.action_dim = ACTION_DIM_PER_USER * num_users

        policy = create_osp_policy(num_users)
        self.agent = SACAgent(
            policy=policy,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            device=device,
        )
        try:
            self.agent.load(checkpoint_path)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Failed to load {checkpoint_path}: state-dim mismatch — "
                f"the policy was probably trained for a different num_users "
                f"(this run: {num_users}). Original error: {exc}"
            ) from exc

        self._window: deque = deque(maxlen=LSTM_SEQ_LEN)
        self._hidden = None

    # ------------------------------------------------------------------
    def reset(self, users, phy, vir, subspaces, centroids) -> None:
        """Fill the state window with the current state (episode start)."""
        state = self._build_state(users, phy, vir, subspaces, centroids)
        self._window.clear()
        for _ in range(LSTM_SEQ_LEN):
            self._window.append(state.copy())
        self._hidden = None

    def get_offsets(self, users, phy, vir, subspaces, centroids) -> np.ndarray:
        """Return (num_users, 2) seed offsets in metres for the current step."""
        state = self._build_state(users, phy, vir, subspaces, centroids)
        self._window.append(state)
        obs = np.stack(list(self._window), axis=0).astype(np.float64)

        action_np, self._hidden = self.agent.select_action(
            obs, hidden=self._hidden, deterministic=True,
        )
        return self._apply_constraint(action_np, users)

    # ------------------------------------------------------------------
    def _build_state(self, users, phy, vir, subspaces, centroids) -> np.ndarray:
        """Concatenate full per-user state vectors (same as OSPGymEnv)."""
        vectors = []
        user_list = list(users.values())
        for i, user in enumerate(user_list):
            phy_eight = phy.compute_eight_way_distances(user.phy_point)
            vir_eight = vir.compute_eight_way_distances(user.vir_point)
            area = (float(subspaces[i].area) if i < len(subspaces)
                    else float(phy.walkable_area.area))
            vectors.append(user.full_state_vector(
                subspace_area=area,
                phy_eight=phy_eight,
                vir_eight=vir_eight,
            ))
        state = np.concatenate(vectors).astype(np.float64)
        # Apply the same observation normalisation used during training
        # (identity for legacy checkpoints without stored statistics).
        return self.agent.normalize_obs(state)

    def _apply_constraint(self, raw_action: np.ndarray, users) -> np.ndarray:
        """Scale [-1, 1] actions to metre offsets, then apply the inter-user
        distance hard constraint (Section 3.3), mirroring OSPGymEnv."""
        offsets = np.asarray(raw_action, dtype=float).reshape(
            self.num_users, 2) * OFFSET_SCALE
        return apply_inter_user_constraint(offsets, users, self.num_users)

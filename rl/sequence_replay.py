"""Sequence experience replay buffer for OSP training.

Section 3.5 of Jeon et al. 2022.
Stores full episode trajectories and samples contiguous sub-sequences
of length LSTM_SEQ_LEN for LSTM training.

Capacity: 1 million steps (Table 1).
Uses circular buffer overwriting oldest data when full.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Deque, List, Optional, Tuple

import numpy as np

from config.constants import (
    LSTM_SEQ_LEN,
    RL_BATCH_SIZE,
    REPLAY_BUFFER_CAPACITY,
    REPLAY_MIN_SIZE,
)

logger = logging.getLogger(__name__)


class SequenceReplayBuffer:
    """Stores transitions as sequences of ``(s, a, r, s', done)`` tuples.

    Table 1 — 1M step capacity, samples contiguous 64-step sequences.

    The buffer operates at two levels:
      1. Raw transition storage (circular buffer of individual steps).
      2. Sequence sampling (random starting positions → 64-step windows).
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        capacity: int = REPLAY_BUFFER_CAPACITY,
        seq_len: int = LSTM_SEQ_LEN,
    ):
        self.capacity = capacity
        self.seq_len = seq_len
        self.state_dim = state_dim
        self.action_dim = action_dim

        # Circular buffers
        self._states: np.ndarray = np.zeros((capacity, state_dim), dtype=np.float64)
        self._actions: np.ndarray = np.zeros((capacity, action_dim), dtype=np.float64)
        self._rewards: np.ndarray = np.zeros(capacity, dtype=np.float64)
        self._next_states: np.ndarray = np.zeros((capacity, state_dim), dtype=np.float64)
        self._dones: np.ndarray = np.zeros(capacity, dtype=bool)

        # Episode boundaries (for avoiding cross-episode sequences)
        self._episode_ends: List[int] = []  # indices where episodes end

        self._ptr: int = 0      # next write position
        self._size: int = 0     # current number of stored transitions

    # ------------------------------------------------------------------
    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        episode_end: bool = False,
    ) -> None:
        """Store a single transition.

        Parameters
        ----------
        state: (state_dim,) — the LAST frame of the current window.
        action: (action_dim,)
        reward: float
        next_state: (state_dim,)
        done: bool
        episode_end: bool — True if this transition is the last of an episode.
        """
        idx = self._ptr

        self._states[idx] = state
        self._actions[idx] = action
        self._rewards[idx] = reward
        self._next_states[idx] = next_state
        self._dones[idx] = done

        if episode_end:
            self._episode_ends.append(idx)

        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

        # Clean up old episode ends past the buffer window
        while self._episode_ends and self._episode_ends[0] < self._ptr - self._size:
            self._episode_ends.pop(0)

    # ------------------------------------------------------------------
    def sample(
        self, batch_size: int = RL_BATCH_SIZE, rng: np.random.RandomState = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample a batch of contiguous sequences.

        Each sample is a contiguous block of ``seq_len`` transitions.
        We avoid sampling across episode boundaries.

        Returns
        -------
        (obs_seq, actions_seq, rewards_seq, next_obs_seq, dones_seq)
            obs_seq: (batch_size, seq_len, state_dim)
            actions_seq: (batch_size, seq_len, action_dim)
            rewards_seq: (batch_size, seq_len, 1)
            next_obs_seq: (batch_size, seq_len, state_dim)
            dones_seq: (batch_size, seq_len, 1)
        """
        if rng is None:
            rng = np.random.RandomState()

        batch_obs = np.zeros((batch_size, self.seq_len, self.state_dim), dtype=np.float64)
        batch_act = np.zeros((batch_size, self.seq_len, self.action_dim), dtype=np.float64)
        batch_rew = np.zeros((batch_size, self.seq_len, 1), dtype=np.float64)
        batch_nxt = np.zeros((batch_size, self.seq_len, self.state_dim), dtype=np.float64)
        batch_don = np.zeros((batch_size, self.seq_len, 1), dtype=np.float64)

        # Pick a valid start index per sample (seq_len consecutive steps,
        # not crossing an episode boundary)
        starts = np.empty(batch_size, dtype=np.int64)
        for b in range(batch_size):
            max_start = self._size - self.seq_len
            for _retry in range(100):
                start = rng.randint(0, max_start + 1) if max_start > 0 else 0
                end = start + self.seq_len
                # Check if this interval crosses an episode boundary
                crosses_boundary = False
                for ep_end in self._episode_ends:
                    if start <= ep_end < end - 1:
                        crosses_boundary = True
                        break
                if not crosses_boundary or max_start <= 0:
                    break
            starts[b] = start

        # Vectorized gather: identical semantics to the per-step loop above.
        idx = (starts[:, None] + np.arange(self.seq_len)[None, :]) % self.capacity

        batch_obs = self._states[idx]
        batch_act = self._actions[idx]
        batch_rew = self._rewards[idx][:, :, None]
        batch_nxt = self._next_states[idx]
        batch_don = self._dones[idx][:, :, None].astype(np.float64)

        return batch_obs, batch_act, batch_rew, batch_nxt, batch_don

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self._size

    @property
    def is_ready(self) -> bool:
        """Can we start training?  Need >= REPLAY_MIN_SIZE transitions."""
        return self._size >= REPLAY_MIN_SIZE

    @property
    def n_episodes(self) -> int:
        return len(self._episode_ends)

    def stats(self) -> dict:
        return {
            "size": self._size,
            "capacity": self.capacity,
            "episodes_stored": len(self._episode_ends),
            "ready": self.is_ready,
        }

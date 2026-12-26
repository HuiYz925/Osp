"""Curriculum learning scheduler for OSP training.

Section 3.5 of Jeon et al. 2022.
Four phases, each 2500 episodes (total 10,000), progressively introducing
more diverse exploration patterns.

Phase mapping (Section 3.5):
  Phase 1 (0–2499):  All users fixed large exploration
  Phase 2 (2500–4999): Mixed (small + large), switch every 3–5 targets
  Phase 3 (5000–7499): Mixed (small + large + idling), switch every 3–5 targets
  Phase 4 (7500–9999): Mixed (small + large + idling), switch every 2–6 targets
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from config.constants import (
    TOTAL_TRAIN_EPISODES,
    CURRICULUM_PHASE_EPISODES,
    MIXED_SWITCH_TARGETS_MIN,
    MIXED_SWITCH_TARGETS_MAX,
    MIXED_SWITCH_TARGETS_MIN_P4,
    MIXED_SWITCH_TARGETS_MAX_P4,
)

logger = logging.getLogger(__name__)


@dataclass
class PhaseConfig:
    """Configuration for a single curriculum phase."""
    phase_id: int
    episode_start: int
    episode_end: int   # exclusive
    path_mode: str      # "large_exploration" | "mixed_exploration"
    # For mixed exploration
    include_idling: bool = False
    switch_targets_min: int = 3
    switch_targets_max: int = 5


class CurriculumScheduler:
    """Manages the 4-phase curriculum learning schedule.

    Section 3.5 / Table 2 — progressively increases exploration difficulty
    to prevent reward divergence during early training.
    """

    def __init__(self, total_episodes: int = TOTAL_TRAIN_EPISODES):
        self.current_episode: int = 0
        self._current_phase_idx: int = 0
        self.total_episodes = total_episodes

        # Scale the original phase boundaries (2500 episodes each) proportionally
        # to the requested training length.  Each phase gets at least 1 episode
        # (int truncation would otherwise empty early phases for tiny totals).
        scale = total_episodes / TOTAL_TRAIN_EPISODES
        b1 = max(1, int(2500 * scale))
        b2 = max(b1 + 1, int(5000 * scale))
        b3 = max(b2 + 1, int(7500 * scale))

        self.PHASE_CONFIGS = [
            PhaseConfig(
                phase_id=1, episode_start=0, episode_end=b1,
                path_mode="large_exploration",
            ),
            PhaseConfig(
                phase_id=2, episode_start=b1, episode_end=b2,
                path_mode="mixed_exploration",
                include_idling=False,
                switch_targets_min=MIXED_SWITCH_TARGETS_MIN,
                switch_targets_max=MIXED_SWITCH_TARGETS_MAX,
            ),
            PhaseConfig(
                phase_id=3, episode_start=b2, episode_end=b3,
                path_mode="mixed_exploration",
                include_idling=True,
                switch_targets_min=MIXED_SWITCH_TARGETS_MIN,
                switch_targets_max=MIXED_SWITCH_TARGETS_MAX,
            ),
            PhaseConfig(
                phase_id=4, episode_start=b3, episode_end=total_episodes,
                path_mode="mixed_exploration",
                include_idling=True,
                switch_targets_min=MIXED_SWITCH_TARGETS_MIN_P4,
                switch_targets_max=MIXED_SWITCH_TARGETS_MAX_P4,
            ),
        ]

    def step(self) -> Optional[int]:
        """Advance one episode. Returns new phase_id if phase changed, else None."""
        self.current_episode += 1
        new_idx = self._phase_index(self.current_episode)
        if new_idx != self._current_phase_idx:
            old = self._current_phase_idx
            self._current_phase_idx = new_idx
            logger.info(
                "Curriculum: episode %d → Phase %d (path_mode=%s)",
                self.current_episode,
                self.phase.phase_id,
                self.phase.path_mode,
            )
            return self.phase.phase_id
        return None

    def _phase_index(self, episode: int) -> int:
        """Return the phase config index for a given episode number."""
        for i, pc in enumerate(self.PHASE_CONFIGS):
            if pc.episode_start <= episode < pc.episode_end:
                return i
        return len(self.PHASE_CONFIGS) - 1

    @property
    def phase(self) -> PhaseConfig:
        """Current phase configuration."""
        return self.PHASE_CONFIGS[self._current_phase_idx]

    @property
    def path_mode(self) -> str:
        return self.phase.path_mode

    def reset(self) -> None:
        """Reset to episode 0, Phase 1."""
        self.current_episode = 0
        self._current_phase_idx = 0

    def total_episodes(self) -> int:
        return self.total_episodes

    def is_finished(self) -> bool:
        return self.current_episode >= self.total_episodes

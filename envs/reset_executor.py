"""Reset executors: R2C and 2:1-Turn.

Based on:
  - Williams et al. 2007 — 2:1-Turn reset
  - Jeon et al. 2022, Section 3.4 — R2C (Reset-to-Center)
"""

from __future__ import annotations

import math
import logging
from typing import Optional, Tuple

import numpy as np
from shapely.geometry import Point, Polygon

from config.constants import USER_TURN_SPEED

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# R2C — Reset-to-Center  (Section 3.4)
# ---------------------------------------------------------------------------

class R2CResetExecutor:
    """Reset-to-Center: rotate user toward the centroid of their sub-space.

    Section 3.4 — when a boundary or shutter reset is triggered, R2C
    calculates the heading from the user's current position to the
    centroid of their assigned sub-space, then rotates the user
    in-place at ``USER_TURN_SPEED`` until aligned.

    Each reset event increments the per-user reset counter by 1.
    """

    def __init__(self):
        self._reset_duration_acc: float = 0.0

    def compute_target_heading(
        self,
        user_pos: np.ndarray,
        subspace_centroid: np.ndarray,
    ) -> float:
        """Return the heading (rad) from *user_pos* toward *subspace_centroid*.

        Section 3.4 — target heading is the direction to the sub-space centre.
        """
        dx = float(subspace_centroid[0] - user_pos[0])
        dy = float(subspace_centroid[1] - user_pos[1])
        return math.atan2(dy, dx)

    def trigger(self, user, subspace_centroid: np.ndarray,
                reset_type: str = "boundary") -> None:
        """Initiate an R2C reset on *user*.

        Parameters
        ----------
        user: UserAgent
            The user to reset.
        subspace_centroid: (x, y)
            Centroid of the user's assigned sub-space.
        reset_type: str
            ``'boundary'`` or ``'shutter'``.
        """
        target_h = self.compute_target_heading(user.phy_pos, subspace_centroid)
        user.trigger_reset(target_h, reset_type)

    @property
    def reset_duration(self) -> float:
        return self._reset_duration_acc


# ---------------------------------------------------------------------------
# 2:1-Turn  (Williams 2007)
# ---------------------------------------------------------------------------

class TwoOneTurnResetExecutor:
    """2:1-Turn reset — apply 2× rotation gain to reorient user.

    Williams 2007 — when physical rotation reaches 90°, the virtual
    rotation reaches 180°, thereby redirecting the user.  Used with
    S2C controller in obstacle-rich environments (Section 4.1, E3).

    Key difference from R2C: instead of rotating toward a specific
    centroid, 2:1-Turn applies a fixed 2× rot_gain and monitors the
    physical rotation until it completes 90°.
    """

    def __init__(self):
        self._reset_rotation_acc: float = 0.0
        self._target_rotation: float = math.pi / 2.0  # 90°

    def compute_target_heading(
        self,
        current_heading: float,
        turn_direction: float = 1.0,
    ) -> float:
        """Return target heading after 90° physical rotation.

        Parameters
        ----------
        current_heading: float
            Current physical heading (rad).
        turn_direction: float
            +1 for counter-clockwise, -1 for clockwise.
        """
        return (current_heading + turn_direction * self._target_rotation) % (2.0 * math.pi)

    def trigger(self, user, turn_direction: float = 1.0,
                reset_type: str = "2:1-turn") -> None:
        """Initiate a 2:1-Turn reset on *user*.

        Parameters
        ----------
        user: UserAgent
        turn_direction: float
            +1 CCW, -1 CW.
        reset_type: str
        """
        target_h = self.compute_target_heading(user.phy_heading, turn_direction)
        # Override rot_gain to 2.0 during reset
        user.rot_gain = 2.0
        user.trigger_reset(target_h, reset_type)

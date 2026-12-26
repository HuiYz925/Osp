"""Abstract base class for redirected walking controllers.

All controllers share the same interface: given a UserAgent and
(sub-)space context, they set the agent's curvature / translation /
rotation gains for the upcoming step.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np
from shapely.geometry import Point, Polygon

from envs.user_kinematics import UserAgent


class BaseRDController(ABC):
    """Interface for RDW controllers.  Section 3.4."""

    def __init__(self, name: str = "base"):
        self.name = name

    @abstractmethod
    def compute_gains(
        self,
        user: UserAgent,
        subspace: Polygon,
        subspace_centroid: np.ndarray,
        **kwargs,
    ) -> Tuple[float, float, float]:
        """Return (curvature_radius, trans_gain, rot_gain) for this step.

        Parameters
        ----------
        user: UserAgent
            Current state of the user.
        subspace: Polygon
            The sub-space polygon assigned to this user (OSP or global).
        subspace_centroid: (x, y)
            Centroid of *subspace*.

        Returns
        -------
        (curvature_radius_m, trans_gain, rot_gain)
        """
        ...

    def apply(self, user: UserAgent, subspace: Polygon,
              subspace_centroid: np.ndarray, **kwargs) -> None:
        """Compute gains and set them on *user*."""
        curv, trans, rot = self.compute_gains(
            user, subspace, subspace_centroid, **kwargs
        )
        user.curvature_gain = curv
        user.trans_gain = trans
        user.rot_gain = rot

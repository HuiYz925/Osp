"""ARC: Alignment-based Redirection Controller.

Based on Williams et al. 2021a, as cited in Jeon et al. 2022, Section 3.4.
Two variants:
  - **ARC-M** (space-sharing): treats other users as dynamic obstacles.
  - **OSP-ARC**: only considers sub-space boundaries (no inter-user avoidance).
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from config.constants import (
    CURVATURE_GAIN_THRESHOLD,
    TRANS_GAIN_MIN,
    TRANS_GAIN_MAX,
    ROT_GAIN_MIN,
    ROT_GAIN_MAX,
    USER_RADIUS,
)
from envs.rd_controllers.base_controller import BaseRDController
from envs.user_kinematics import UserAgent, _angle_diff, _unit


class ARCController(BaseRDController):
    """Alignment-based Redirection Controller (ARC).

    Williams et al. 2021a — aligns the user's heading with the
    sub-space boundary tangent when near a wall, minimizing the
    probability of boundary resets.

    Two modes:
      - ``osp_mode=True``  → OSP-ARC variant (only sub-space boundaries)
      - ``osp_mode=False`` → ARC-M variant (other users as dynamic obstacles)
    """

    def __init__(self, osp_mode: bool = True, alignment_distance: float = 3.0):
        """
        Parameters
        ----------
        osp_mode: bool
            True = OSP-ARC (sub-space only), False = ARC-M (with inter-user avoidance).
        alignment_distance: float
            Distance threshold (m) within which alignment is applied.
        """
        name = "OSP-ARC" if osp_mode else "ARC-M"
        super().__init__(name=name)
        self.osp_mode = osp_mode
        self.alignment_distance = alignment_distance

    # ------------------------------------------------------------------
    def compute_gains(
        self,
        user: UserAgent,
        subspace: Polygon,
        subspace_centroid: np.ndarray,
        other_users: Optional[List[UserAgent]] = None,
        shutter_edges: Optional[List[LineString]] = None,
        **kwargs,
    ) -> Tuple[float, float, float]:
        """Compute ARC gains.

        Returns (curvature_radius, trans_gain, rot_gain).
        """
        if other_users is None:
            other_users = []
        if shutter_edges is None:
            shutter_edges = []

        user_pos = user.phy_pos
        user_point = user.phy_point
        user_fwd = user.phy_fwd

        # --- Alignment: steer heading parallel to nearest boundary ---
        boundary = subspace.exterior
        dist_to_boundary = float(boundary.distance(user_point))

        curvature = float("inf")
        trans_gain = 1.0
        rot_gain = 1.0

        if dist_to_boundary < self.alignment_distance:
            # Nearest boundary segment
            nearest_pt = boundary.interpolate(boundary.project(user_point))

            # Get the tangent direction of boundary at nearest point
            # by sampling two nearby points along the boundary
            proj_dist = boundary.project(user_point)
            total_len = float(boundary.length)
            eps = 0.5
            p_before = boundary.interpolate(max(0, proj_dist - eps) % total_len)
            p_after = boundary.interpolate(min(total_len, proj_dist + eps) % total_len)
            tangent = np.array(
                [float(p_after.x - p_before.x), float(p_after.y - p_before.y)],
                dtype=np.float64,
            )
            tangent_norm = float(np.linalg.norm(tangent))
            if tangent_norm < 1e-6:
                tangent = np.array([1.0, 0.0], dtype=np.float64)
            else:
                tangent /= tangent_norm

            # Align heading with tangent
            target_heading = math.atan2(float(tangent[1]), float(tangent[0]))

            # Pick the tangent direction closest to current heading
            alt_heading = (target_heading + math.pi) % (2.0 * math.pi)
            diff1 = abs(_angle_diff(user.phy_heading, target_heading))
            diff2 = abs(_angle_diff(user.phy_heading, alt_heading))
            if diff2 < diff1:
                target_heading = alt_heading

            angle_error = _angle_diff(user.phy_heading, target_heading)

            if abs(angle_error) > 0.02:
                curvature = CURVATURE_GAIN_THRESHOLD
                if angle_error < 0:
                    curvature = -curvature

            # Scale curvature urgency with proximity
            proximity_factor = 1.0 - dist_to_boundary / self.alignment_distance
            if curvature != float("inf") and proximity_factor > 0:
                # Tighter curvature as we get closer to the wall
                curvature = curvature / max(proximity_factor, 0.1)

        # --- Inter-user avoidance (ARC-M only) ---
        if not self.osp_mode and other_users:
            for other in other_users:
                if other is user:
                    continue
                dist = float(np.linalg.norm(user_pos - other.phy_pos))
                min_dist = USER_RADIUS * 2 + 0.3  # 2 * radius + buffer

                if dist < min_dist:
                    # Emergency: steer away from other user
                    away_dir = _unit(user_pos - other.phy_pos)
                    away_heading = math.atan2(float(away_dir[1]), float(away_dir[0]))
                    angle_error = _angle_diff(user.phy_heading, away_heading)
                    if abs(angle_error) > 0.05:
                        curvature = CURVATURE_GAIN_THRESHOLD * 0.5  # tighter steer
                        if angle_error < 0:
                            curvature = -curvature
                    break

        return (float(curvature), float(trans_gain), float(rot_gain))

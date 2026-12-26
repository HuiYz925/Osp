"""User kinematics and redirection gain application.

Based on Jeon et al. 2022, Section 3.4.
Each user is modelled as a point with heading, walking at a constant
linear speed.  Redirection gains warp the mapping from physical motion
to virtual motion within imperceptibility thresholds.
"""

from __future__ import annotations

import math
import logging
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from shapely.geometry import Point

from config.constants import (
    USER_WALK_SPEED,
    USER_TURN_SPEED,
    USER_RADIUS,
    SIM_DT,
    CURVATURE_GAIN_THRESHOLD,
    TRANS_GAIN_MIN,
    TRANS_GAIN_MAX,
    ROT_GAIN_MIN,
    ROT_GAIN_MAX,
)

logger = logging.getLogger(__name__)

EPS = 1e-8

#: Collision-check immunity after a reset completes (0.5 s @ 90 Hz).
#: Without it, a user who reset within USER_RADIUS of a wall is checked
#: again the very frame the reset ends (having never walked away) and is
#: re-triggered every frame — pinning them at the wall forever.
RESET_GRACE_FRAMES: int = 45


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v))


def _unit(v: np.ndarray) -> np.ndarray:
    n = _norm(v)
    if n < EPS:
        return np.array([0.0, 1.0], dtype=np.float64)
    return v / n


def _heading_vec(heading_rad: float) -> np.ndarray:
    """Return the unit forward vector for a given heading in radians."""
    return np.array([math.cos(heading_rad), math.sin(heading_rad)], dtype=np.float64)


def _vec_to_heading(v: np.ndarray) -> float:
    """Convert a 2-D vector to heading angle (radians, [0, 2π))."""
    return math.atan2(float(v[1]), float(v[0]))


def _angle_diff(a: float, b: float) -> float:
    """Shortest signed angular difference (rad).  Positive = b is CCW from a."""
    d = b - a
    d = (d + math.pi) % (2.0 * math.pi) - math.pi
    return d


# ---------------------------------------------------------------------------
# UserAgent
# ---------------------------------------------------------------------------

@dataclass
class UserAgent:
    """A single user with independent physical and virtual state.

    Section 3.4 — each user has:
      - Physical position & heading (actual walking)
      - Virtual position & heading (perceived motion after gains)
      - Per-step walk distance and rotation
      - Reset state

    Parameters
    ----------
    name: str
        User identifier (e.g. "user_0").
    init_phy_pos: (x, y)
        Initial physical position (m).
    init_phy_heading: float
        Initial physical heading (radians, 0 = +x axis).
    init_vir_pos: (x, y)
        Initial virtual position (m).
    init_vir_heading: float
        Initial virtual heading (radians).
    walk_speed: float
        Linear walking speed (m/s).  Default ``USER_WALK_SPEED`` = 1.0.
    turn_speed: float
        Angular rotation speed (deg/s).  Default ``USER_TURN_SPEED`` = 90.0.
    """

    name: str
    init_phy_pos: Tuple[float, float]
    init_phy_heading: float
    init_vir_pos: Tuple[float, float]
    init_vir_heading: float
    walk_speed: float = USER_WALK_SPEED
    turn_speed: float = USER_TURN_SPEED

    # --- Current state ---
    phy_pos: np.ndarray = field(init=False)
    phy_heading: float = field(init=False)  # radians
    vir_pos: np.ndarray = field(init=False)
    vir_heading: float = field(init=False)  # radians

    # --- Gains applied this step (set by controller) ---
    curvature_gain: float = 0.0   # curvature radius (m) → rotation amount
    trans_gain: float = 1.0
    rot_gain: float = 1.0
    #: Emergency steer (M3): allow radii below the 7.5 m imperceptibility
    #: threshold this step.  Default False — normal behaviour unchanged.
    bypass_curvature_clamp: bool = False

    # --- Reset state ---
    is_resetting: bool = False
    reset_timer: float = 0.0
    reset_duration: float = 0.0
    reset_target_heading: float = 0.0
    reset_type: str = "boundary"
    cumulative_resets: int = 0
    cumulative_boundary_resets: int = 0
    cumulative_shutter_resets: int = 0
    #: User resets (two users' bodies overlapping).  The paper's T counts
    #: boundary + shutter + user resets; partitioning makes user resets
    #: impossible, which is the whole point of the shutters.
    cumulative_user_resets: int = 0

    # --- Per-step metrics ---
    phy_walk_distance: float = 0.0    # physical distance walked this step (m)
    vir_walk_distance: float = 0.0    # virtual distance covered this step (m)
    phy_rotation: float = 0.0         # physical rotation this step (rad)

    # --- Target tracking ---
    current_target: Optional[Point] = None
    targets_collected: int = 0

    def __post_init__(self):
        self.phy_pos = np.array(self.init_phy_pos, dtype=np.float64)
        self.phy_heading = float(self.init_phy_heading)
        self.vir_pos = np.array(self.init_vir_pos, dtype=np.float64)
        self.vir_heading = float(self.init_vir_heading)

    # ------------------------------------------------------------------
    # Forward direction properties
    # ------------------------------------------------------------------

    @property
    def phy_fwd(self) -> np.ndarray:
        """Physical forward unit vector."""
        return _heading_vec(self.phy_heading)

    @property
    def vir_fwd(self) -> np.ndarray:
        """Virtual forward unit vector."""
        return _heading_vec(self.vir_heading)

    @property
    def phy_point(self) -> Point:
        """Shapely Point for physical position."""
        return Point(float(self.phy_pos[0]), float(self.phy_pos[1]))

    @property
    def vir_point(self) -> Point:
        """Shapely Point for virtual position."""
        return Point(float(self.vir_pos[0]), float(self.vir_pos[1]))

    # ------------------------------------------------------------------
    # Gain clamping  (Section 3.4)
    # ------------------------------------------------------------------

    @staticmethod
    def clamp_trans_gain(g: float) -> float:
        """Clamp translation gain to [0.86, 1.26].  Section 3.4."""
        return max(TRANS_GAIN_MIN, min(TRANS_GAIN_MAX, g))

    @staticmethod
    def clamp_rot_gain(g: float) -> float:
        """Clamp rotation gain to [0.67, 1.24].  Section 3.4."""
        return max(ROT_GAIN_MIN, min(ROT_GAIN_MAX, g))

    @staticmethod
    def clamp_curvature_radius(radius_m: float) -> float:
        """Ensure curvature radius ≥ 7.5 m.  Section 3.4."""
        return max(CURVATURE_GAIN_THRESHOLD, abs(radius_m))

    # ------------------------------------------------------------------
    # Per-step update  (Section 3.4)
    # ------------------------------------------------------------------

    def step(self) -> None:
        """Advance user state by one simulation frame (dt = 1/90 s).

        This is the core kinematics update.  When resetting, the user rotates
        in place without applying redirection gains.  Otherwise, the user
        walks forward and gains are applied.
        """
        dt = SIM_DT

        if self.is_resetting:
            self._step_reset(dt)
        else:
            self._step_walk(dt)

    def _step_walk(self, dt: float) -> None:
        """Normal walking step — apply controller gains.

        Section 3.4:
          - Physical linear displacement = walk_speed × dt
          - Curvature gain rotates physical heading during forward motion
          - Translation gain scales virtual displacement
          - Rotation gain scales virtual rotation from curvature
        """
        walk_dist = self.walk_speed * dt          # physical step distance
        self.phy_walk_distance = walk_dist

        # --- Curvature gain: rotation applied to physical heading ---
        # Curvature radius R → angular velocity = v / R.  The SIGN of the
        # radius encodes the turn direction (positive → CCW, per S2C/APF-SC/
        # ARC), so the imperceptibility clamp applies to the magnitude only
        # and the sign is preserved.  (Pre-2026-11-11 the clamp took abs()
        # and the sign was silently dropped — users could only ever turn
        # CCW, which fed the controller-driven wall resets the probe found.)
        if self.curvature_gain != 0 and abs(self.curvature_gain) < 1e9:
            if self.bypass_curvature_clamp:
                # Emergency steer (M3): allow sub-threshold radii on demand.
                curv_radius = abs(self.curvature_gain)
            else:
                curv_radius = self.clamp_curvature_radius(self.curvature_gain)
            angular_velocity = walk_dist / math.copysign(
                curv_radius, self.curvature_gain)  # radians
        else:
            angular_velocity = 0.0

        # Clamp rotation to achievable turn speed  (Section 3.4)
        max_turn_rad = math.radians(self.turn_speed) * dt
        angular_velocity = max(-max_turn_rad, min(max_turn_rad, angular_velocity))

        self.phy_rotation = angular_velocity
        self.phy_heading = (self.phy_heading + angular_velocity) % (2.0 * math.pi)

        # --- Physical position update ---
        self.phy_pos = self.phy_pos + self.phy_fwd * walk_dist

        # --- Virtual displacement via gain ---
        tg = self.clamp_trans_gain(self.trans_gain)
        vir_step = walk_dist * tg
        rg = self.clamp_rot_gain(self.rot_gain)
        vir_rot = angular_velocity * rg

        self.vir_heading = (self.vir_heading + vir_rot) % (2.0 * math.pi)
        self.vir_pos = self.vir_pos + self.vir_fwd * vir_step
        self.vir_walk_distance = vir_step

    def _step_reset(self, dt: float) -> None:
        """Execute a reset — rotate in place toward target heading.

        Section 3.4 — during a reset the user rotates at ``turn_speed``
        without any redirection gain.
        """
        turn_amount = math.radians(self.turn_speed) * dt
        diff = _angle_diff(self.phy_heading, self.reset_target_heading)

        if abs(diff) <= turn_amount + EPS:
            # Reset complete
            self.phy_heading = self.reset_target_heading % (2.0 * math.pi)
            if self.reset_type == "2:1-turn":
                # 2:1-Turn (Williams 2007): virtual rotation = 2× physical.
                self.vir_heading = (self.vir_heading + diff * 2.0) % (2.0 * math.pi)
            self.is_resetting = False
            self.reset_duration += abs(diff) / math.radians(self.turn_speed)
        else:
            # Rotate toward target
            direction = 1.0 if diff > 0 else -1.0
            self.phy_heading = (self.phy_heading + direction * turn_amount) % (2.0 * math.pi)
            if self.reset_type == "2:1-turn":
                self.vir_heading = (self.vir_heading + direction * turn_amount * 2.0) % (2.0 * math.pi)
            self.reset_duration += dt

        # No walking during reset
        self.phy_walk_distance = 0.0
        self.phy_rotation = 0.0
        self.vir_walk_distance = 0.0

    # ------------------------------------------------------------------
    # Trigger reset  (called by reset executor)
    # ------------------------------------------------------------------

    def trigger_reset(self, target_heading: float, reset_type: str = "boundary") -> None:
        """Begin a reset event.  Section 3.4.

        Parameters
        ----------
        target_heading: float
            Physical heading (rad) to rotate toward.
        reset_type: str
            ``'boundary'``, ``'shutter'``, or ``'2:1-turn'``.
        """
        self.is_resetting = True
        self.reset_timer = 0.0
        self.reset_duration = 0.0
        self.reset_target_heading = target_heading % (2.0 * math.pi)
        self.reset_type = reset_type
        self.cumulative_resets += 1
        if reset_type == "boundary":
            self.cumulative_boundary_resets += 1
        elif reset_type == "shutter":
            self.cumulative_shutter_resets += 1
        elif reset_type == "user":
            self.cumulative_user_resets += 1

    # ------------------------------------------------------------------
    # Reset / reinitialize
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset user to initial state (for new episode)."""
        self.phy_pos = np.array(self.init_phy_pos, dtype=np.float64)
        self.phy_heading = float(self.init_phy_heading)
        self.vir_pos = np.array(self.init_vir_pos, dtype=np.float64)
        self.vir_heading = float(self.init_vir_heading)
        self.is_resetting = False
        self.reset_timer = 0.0
        self.reset_duration = 0.0
        self.reset_type = "boundary"
        self.cumulative_resets = 0
        self.cumulative_boundary_resets = 0
        self.cumulative_shutter_resets = 0
        self.cumulative_user_resets = 0
        self.curvature_gain = 0.0
        self.trans_gain = 1.0
        self.rot_gain = 1.0
        self.bypass_curvature_clamp = False
        self.current_target = None
        self.targets_collected = 0

    # ------------------------------------------------------------------
    # Observation vector
    # ------------------------------------------------------------------

    def physical_state_vector(self, subspace_area: float = 0.0,
                               eight_way_distances: Optional[np.ndarray] = None) -> np.ndarray:
        """Return the 12-dim physical state vector.

        Components (Section 3.3):
          pos(2) + heading(1) + 8-way distances(8) + sub-space area(1)
        """
        if eight_way_distances is None:
            eight_way_distances = np.zeros(8, dtype=np.float64)
        return np.concatenate([
            self.phy_pos,                        # (2,)  position
            np.array([self.phy_heading]),        # (1,)  heading
            eight_way_distances,                 # (8,)  8-direction distances
            np.array([subspace_area]),           # (1,)  sub-space area
        ]).astype(np.float64)

    def virtual_state_vector(self,
                              eight_way_distances: Optional[np.ndarray] = None) -> np.ndarray:
        """Return the 11-dim virtual state vector.

        Components (Section 3.3):
          pos(2) + heading(1) + 8-way distances(8)
        """
        if eight_way_distances is None:
            eight_way_distances = np.zeros(8, dtype=np.float64)
        return np.concatenate([
            self.vir_pos,                         # (2,)  position
            np.array([self.vir_heading]),         # (1,)  heading
            eight_way_distances,                  # (8,)
        ]).astype(np.float64)

    def full_state_vector(self, subspace_area: float = 0.0,
                          phy_eight: Optional[np.ndarray] = None,
                          vir_eight: Optional[np.ndarray] = None) -> np.ndarray:
        """Return the 23-dim concatenated full state vector.  Section 3.3."""
        return np.concatenate([
            self.physical_state_vector(subspace_area, phy_eight),
            self.virtual_state_vector(vir_eight),
        ]).astype(np.float64)

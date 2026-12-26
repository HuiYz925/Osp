"""Virtual-space modelling and path-pattern generation.

Based on Jeon et al. 2022, Section 3.4.
Three exploration modes are defined following the Azmandian 2016 RDW Toolkit:
  - Small Exploration  (targets 2–4 m away)
  - Large Exploration  (targets 5–15 m away)
  - Mixed Exploration  (switches between small / large / idling)
  - Idling             (target 0.5 m straight ahead)
"""

from __future__ import annotations

import math
import logging
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box as shapely_box

from config.constants import (
    VIRTUAL_ROOM_SIZE,
    SMALL_EXPLORE_DIST_MIN,
    SMALL_EXPLORE_DIST_MAX,
    LARGE_EXPLORE_DIST_MIN,
    LARGE_EXPLORE_DIST_MAX,
    IDLING_TARGET_DIST,
    TARGET_BOUNDARY_MARGIN,
    TARGET_REACHED_THRESHOLD,
    MIXED_SWITCH_TARGETS_MIN,
    MIXED_SWITCH_TARGETS_MAX,
    MIXED_SWITCH_TARGETS_MIN_P4,
    MIXED_SWITCH_TARGETS_MAX_P4,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exploration mode enum
# ---------------------------------------------------------------------------

class ExploreMode(Enum):
    """Path modes from Azmandian 2016 RDW Toolkit.  Section 3.4."""
    SMALL_EXPLORATION = "small_exploration"
    LARGE_EXPLORATION = "large_exploration"
    MIXED_EXPLORATION = "mixed_exploration"
    IDLING = "idling"


# ---------------------------------------------------------------------------
# VirtualSpace
# ---------------------------------------------------------------------------

class VirtualSpace:
    """A large open virtual room that generates exploration targets.

    Section 3.4 — the virtual space is 100×100 m with optional obstacles.
    Users navigate by reaching randomly-placed target points in sequence.

    Parameters
    ----------
    width: float
        Virtual room width (m).  Default 100.
    height: float
        Virtual room height (m).  Default 100.
    obstacles: list of ``(minx, miny, maxx, maxy)`` or None.
    """

    def __init__(
        self,
        width: float = VIRTUAL_ROOM_SIZE,
        height: float = VIRTUAL_ROOM_SIZE,
        obstacles: Optional[List[Tuple[float, float, float, float]]] = None,
    ):
        self.width = float(width)
        self.height = float(height)
        self._boundary = shapely_box(0.0, 0.0, self.width, self.height)

        # Subtract obstacles from traversable area  (Section 4.1, E3)
        self._traversable = Polygon(self._boundary)
        self._obstacles: List[Polygon] = []
        if obstacles:
            for ox, oy, ow, oh in obstacles:
                obs = shapely_box(ox, oy, ow, oh)
                self._obstacles.append(obs)
                self._traversable = self._traversable.difference(obs)
            # Keep only largest polygon
            try:
                if not isinstance(self._traversable, Polygon):
                    polys = list(self._traversable.geoms)
                    self._traversable = max(polys, key=lambda p: p.area)
            except Exception:
                pass

        logger.info("VirtualSpace %g×%g m, traversable area %.0f m²",
                     width, height, self._traversable.area)

    # ------------------------------------------------------------------
    # Target generation
    # ------------------------------------------------------------------

    def generate_next_target(
        self,
        current_pos: Point,
        current_fwd: Tuple[float, float],
        mode: str = "large_exploration",
        rng: Optional[np.random.RandomState] = None,
    ) -> Point:
        """Generate the next way-point target based on the exploration *mode*.

        Section 3.4 — targets are placed in the virtual room.
        For idling, the target is placed directly ahead of the user.

        Parameters
        ----------
        current_pos: Point
            Current virtual position (x, y).
        current_fwd: (fx, fy)
            Current forward direction (unit vector).
        mode: str
            One of ``small_exploration``, ``large_exploration``, ``idling``.
        rng: RandomState or None.

        Returns
        -------
        target: Point
        """
        if rng is None:
            rng = np.random.RandomState()

        cx, cy = current_pos.x, current_pos.y

        if mode == "idling":
            # Idling target 0.5 m straight ahead  (Azmandian 2016)
            fx, fy = current_fwd
            norm = math.hypot(fx, fy)
            if norm < 1e-9:
                fx, fy = 0.0, 1.0
            else:
                fx /= norm
                fy /= norm
            tx = cx + fx * IDLING_TARGET_DIST
            ty = cy + fy * IDLING_TARGET_DIST
            return Point(tx, ty)

        elif mode == "small_exploration":
            dist_min, dist_max = SMALL_EXPLORE_DIST_MIN, SMALL_EXPLORE_DIST_MAX
        elif mode == "large_exploration":
            dist_min, dist_max = LARGE_EXPLORE_DIST_MIN, LARGE_EXPLORE_DIST_MAX
        else:
            # Fallback
            dist_min, dist_max = SMALL_EXPLORE_DIST_MIN, SMALL_EXPLORE_DIST_MAX

        margin = TARGET_BOUNDARY_MARGIN

        for _attempt in range(100):
            angle = rng.uniform(0.0, 2.0 * math.pi)
            distance = rng.uniform(dist_min, dist_max)
            tx = cx + math.cos(angle) * distance
            ty = cy + math.sin(angle) * distance

            # Target must be within boundary margin
            if (margin <= tx <= self.width - margin and
                    margin <= ty <= self.height - margin):
                pt = Point(tx, ty)
                if self._traversable.contains(pt):
                    return pt

        # Fallback: use centroid
        logger.warning("Target generation fallback to centroid after 100 attempts")
        return Point(self._traversable.centroid)

    def is_target_reached(self, virtual_pos: Point, target: Point) -> bool:
        """Return True when the user is within the target-reached threshold.

        Azmandian 2016 — distance < 0.3 m.
        """
        return virtual_pos.distance(target) < TARGET_REACHED_THRESHOLD

    # ------------------------------------------------------------------
    # Mixed exploration scheduling
    # ------------------------------------------------------------------

    def sample_mode_sequence(
        self,
        phase: str = "phase4",
        cycle_targets: Optional[int] = None,
        rng: Optional[np.random.RandomState] = None,
    ) -> List[ExploreMode]:
        """Generate a sequence of exploration modes for mixed exploration.

        Parameters
        ----------
        phase: str
            Curriculum phase: ``phase2``, ``phase3``, ``phase4``.
        cycle_targets: int or None
            Number of targets before switching mode.  If None, sampled
            from the paper-defined range for *phase*.
        rng: RandomState or None.

        Returns
        -------
        mode_sequence: list of ExploreMode
        """
        if rng is None:
            rng = np.random.RandomState()

        # Determine cycle length
        if phase == "phase2":
            # small + large only
            mode_pool = [ExploreMode.SMALL_EXPLORATION, ExploreMode.LARGE_EXPLORATION]
            if cycle_targets is None:
                cycle_targets = rng.randint(
                    MIXED_SWITCH_TARGETS_MIN, MIXED_SWITCH_TARGETS_MAX + 1
                )
        elif phase in ("phase3", "phase4"):
            # small + large + idling
            mode_pool = [
                ExploreMode.SMALL_EXPLORATION,
                ExploreMode.LARGE_EXPLORATION,
                ExploreMode.IDLING,
            ]
            if cycle_targets is None:
                lo = (MIXED_SWITCH_TARGETS_MIN_P4 if phase == "phase4"
                      else MIXED_SWITCH_TARGETS_MIN)
                hi = (MIXED_SWITCH_TARGETS_MAX_P4 if phase == "phase4"
                      else MIXED_SWITCH_TARGETS_MAX)
                cycle_targets = rng.randint(lo, hi + 1)
        else:
            # phase1 — always large exploration
            mode_pool = [ExploreMode.LARGE_EXPLORATION]
            cycle_targets = 1000  # effectively no switching

        # Generate sequence of *cycle_targets* identical modes
        chosen_mode: ExploreMode = mode_pool[rng.randint(0, len(mode_pool))]
        return [chosen_mode] * cycle_targets

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def boundary(self) -> Polygon:
        """Return the full virtual room boundary polygon."""
        return self._boundary

    @property
    def traversable_area(self) -> Polygon:
        """Return the traversable region (boundary minus obstacles)."""
        return self._traversable

    def contains(self, pos: Point) -> bool:
        """Check whether *pos* is inside the traversable area."""
        return self._traversable.contains(pos)

    def random_interior_point(self, rng: Optional[np.random.RandomState] = None) -> Point:
        """Return a random point inside the traversable area."""
        if rng is None:
            rng = np.random.RandomState()
        minx, miny, maxx, maxy = self._traversable.bounds
        for _ in range(1000):
            x = rng.uniform(minx, maxx)
            y = rng.uniform(miny, maxy)
            pt = Point(x, y)
            if self._traversable.contains(pt):
                return pt
        c = self._traversable.centroid
        return Point(c.x, c.y)

    # ------------------------------------------------------------------
    # 8-direction distances  (Section 3.2)
    # ------------------------------------------------------------------

    def compute_eight_way_distances(self, user_pos: Point) -> np.ndarray:
        """Cast 8 rays from *user_pos* and return distance to nearest boundary.

        Reuses the same 8-direction geometry as PhysicalSpace.
        Section 3.2.
        """
        import math
        from envs.physical_space import _DIRECTION_VECTORS

        px, py = user_pos.x, user_pos.y
        boundary_exterior = self._traversable.exterior
        distances = np.empty(8, dtype=np.float64)

        for i, (dx, dy) in enumerate(_DIRECTION_VECTORS):
            ray_end = (px + dx * 1e6, py + dy * 1e6)
            ray = LineString([(px, py), ray_end])

            intersection = ray.intersection(boundary_exterior)

            if intersection.is_empty:
                distances[i] = 1e6
                continue

            if isinstance(intersection, Point):
                dist = math.hypot(intersection.x - px, intersection.y - py)
            else:
                min_d = 1e6
                try:
                    for geom in intersection.geoms:
                        if isinstance(geom, Point):
                            d = math.hypot(geom.x - px, geom.y - py)
                            if d < min_d:
                                min_d = d
                except Exception:
                    pass
                dist = min_d if min_d < 1e6 else 1e6

            distances[i] = dist

        return distances

    # ------------------------------------------------------------------
    # Obstacles (for E3)  Section 4.1
    # ------------------------------------------------------------------

    @property
    def obstacles(self) -> List[Polygon]:
        return self._obstacles

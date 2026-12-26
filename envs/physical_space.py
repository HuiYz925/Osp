"""Physical-space modelling, collision detection, and geometry queries.

Based on Jeon et al. 2022, Section 3.2.
All geometric operations delegate to Shapely for accuracy.
"""

from __future__ import annotations

import math
import logging
from typing import List, Optional, Tuple

import numpy as np
from shapely.geometry import (
    LineString,
    MultiLineString,
    Point,
    Polygon,
    box as shapely_box,
)
from shapely.ops import unary_union

from config.constants import (
    USER_RADIUS,
    SHUTTER_WIDTH,
)

logger = logging.getLogger(__name__)

# -- 8 compass directions for ray-casting (Section 3.2) -----------------------
# 0°=E, counter-clockwise
_DIRECTION_ANGLES_DEG: List[float] = [
    0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0,
]
_DIRECTION_ANGLES_RAD: List[float] = [math.radians(a) for a in _DIRECTION_ANGLES_DEG]
_DIRECTION_VECTORS: List[Tuple[float, float]] = [
    (math.cos(r), math.sin(r)) for r in _DIRECTION_ANGLES_RAD
]


class PhysicalSpace:
    """A rectangular physical room with optional obstacles and dynamic shutters.

    Section 3.2 — the physical space is a convex polygon (typically a
    rectangle) whose boundary triggers boundary resets.  Virtual shutters
    are inserted by the OSP partitioner and treated as collision volumes.

    Parameters
    ----------
    width: float
        Room width in metres (x-axis).
    height: float
        Room height in metres (y-axis).
    obstacles: list of ``(minx, miny, maxx, maxy)`` or None.
        Rectangular obstacles that subtract from the walkable area.
    """

    def __init__(
        self,
        width: float,
        height: float,
        obstacles: Optional[List[Tuple[float, float, float, float]]] = None,
    ):
        if width <= 0 or height <= 0:
            raise ValueError(f"Room dimensions must be positive: {width}×{height}")

        self.width = float(width)
        self.height = float(height)

        # Build walkable polygon — start with full rectangle
        self._boundary_poly: Polygon = shapely_box(0.0, 0.0, self.width, self.height)

        # Subtract obstacle rectangles  (Section 4.1, Experiment 3)
        self._obstacles: List[Polygon] = []
        if obstacles:
            for ox, oy, ow, oh in obstacles:
                obs_poly = shapely_box(ox, oy, ow, oh)
                self._obstacles.append(obs_poly)
                self._boundary_poly = self._boundary_poly.difference(obs_poly)

        # Ensure the result is a valid polygon (or multipolygon → largest part)
        self._walkable_area: Polygon = self._largest_polygon(self._boundary_poly)

        # Physics collision boundary: the physical space itself (room minus
        # obstacles).  Shutters are separate virtual barriers and must NEVER be
        # folded into this polygon -- ``set_shutters`` shrinks ``_walkable_area``
        # and keeps only its largest fragment, which would otherwise make any
        # user standing in a discarded fragment look like a wall collision.
        self._collision_area: Polygon = self._largest_polygon(self._boundary_poly)

        # Dynamic shutters — stored as (LineString, Polygon collision body) pairs
        self._shutters: List[Tuple[LineString, Polygon]] = []

        logger.info(
            "PhysicalSpace %g×%g m, walkable area %.2f m², %d obstacles",
            width, height, self._walkable_area.area, len(self._obstacles),
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def walkable_area(self) -> Polygon:
        """Return the current walkable-area polygon (Shapely)."""
        return self._walkable_area

    @property
    def room_poly(self) -> Polygon:
        """The physical room WITHOUT shutter cuts (obstacles kept).

        ``walkable_area`` shrinks every re-partition (shutter bands are
        subtracted and only the largest fragment is kept), so anything that
        reasons about the ROOM geometry — e.g. the R2MPE wall-pressure
        field — must use this, not ``walkable_area``.  Otherwise the field
        gets rebuilt from a differently-cut fragment every re-partition
        (a memory explosion at cadence-1 re-partitioning) and the wall
        distances are wrong.
        """
        return self._collision_area

    @property
    def boundary(self) -> Polygon:
        """The full room boundary polygon (without obstacle subtraction)."""
        return shapely_box(0.0, 0.0, self.width, self.height)

    @property
    def shutters(self) -> List[Tuple[LineString, Polygon]]:
        """List of ``(edge_linestring, collision_polygon)`` tuples."""
        return self._shutters

    # ------------------------------------------------------------------
    # Collision detection  (Section 3.2) — MUST use Shapely
    # ------------------------------------------------------------------

    def check_boundary_collision(self, user_pos: Point) -> bool:
        """Return True if *user_pos* (as a circle of radius ``USER_RADIUS``)
        leaves the PHYSICAL SPACE (room minus obstacles).

        Section 3.2 — user body is modelled as a circle of radius ε.

        Deliberately tested against ``_collision_area`` and not against
        ``_walkable_area``: the latter has the shutter bands subtracted and only
        its largest fragment kept, so using it here mis-reports users standing
        inside the room as wall collisions.  Shutters have their own test,
        :meth:`check_shutter_collision`, which :meth:`check_any_collision` runs
        first.
        """
        user_circle = user_pos.buffer(USER_RADIUS, resolution=16)
        # A collision occurs when the body circle is not fully inside the room
        return not self._collision_area.contains(user_circle)

    def check_shutter_collision(self, user_pos: Point) -> bool:
        """Return True if *user_pos* collides with any shutter body.

        Section 3.2 — each shutter is inflated to width ζ.
        """
        user_circle = user_pos.buffer(USER_RADIUS, resolution=16)
        for _edge, shutter_body in self._shutters:
            if user_circle.intersects(shutter_body):
                return True
        return False

    def check_any_collision(self, user_pos: Point) -> Tuple[bool, str]:
        """Combined collision check returning (is_collision, type).

        Returns
        -------
        (is_collision, collision_type)
            ``collision_type`` is one of ``'none'``, ``'boundary'``, ``'shutter'``.

        Order matters: shutter bodies are *subtracted* from ``_walkable_area``
        (see ``add_shutter``), so a user standing in a shutter band also fails
        the boundary test.  Shutters are therefore tested FIRST, otherwise every
        shutter reset would be mis-attributed as a boundary reset -- which makes
        the boundary/shutter split of Figure 9 unusable.  The total reset count
        T is unaffected either way.
        """
        if self.check_shutter_collision(user_pos):
            return True, "shutter"
        if self.check_boundary_collision(user_pos):
            return True, "boundary"
        return False, "none"

    # ------------------------------------------------------------------
    # Shutter management
    # ------------------------------------------------------------------

    def add_shutter(self, edge: LineString) -> None:
        """Inflate *edge* to width ``SHUTTER_WIDTH`` and register as collision body.

        Section 3.2 — shutters are virtual barriers of width ζ.
        """
        # Buffer the line by half the shutter width to create the collision polygon
        shutter_body: Polygon = edge.buffer(SHUTTER_WIDTH / 2.0, cap_style="flat")
        self._shutters.append((edge, shutter_body))
        # Subtract shutter body from walkable area for accurate area reporting
        self._walkable_area = self._largest_polygon(
            self._walkable_area.difference(shutter_body)
        )

    def remove_shutters(self) -> None:
        """Remove all shutters and restore the walkable area."""
        self._shutters.clear()
        self._walkable_area = self._largest_polygon(self._boundary_poly)
        # Re-subtract obstacles
        for obs in self._obstacles:
            self._walkable_area = self._largest_polygon(
                self._walkable_area.difference(obs)
            )

    def set_shutters(self, edges: List[LineString]) -> None:
        """Atomically replace all shutters.  More efficient than add/remove loops."""
        self.remove_shutters()
        for edge in edges:
            shutter_body: Polygon = edge.buffer(SHUTTER_WIDTH / 2.0, cap_style="flat")
            self._shutters.append((edge, shutter_body))
            self._walkable_area = self._largest_polygon(
                self._walkable_area.difference(shutter_body)
            )

    # ------------------------------------------------------------------
    # 8-direction distance queries  (Section 3.2)
    # ------------------------------------------------------------------

    def compute_eight_way_distances(self, user_pos: Point) -> np.ndarray:
        """Cast 8 rays from *user_pos* and return distance to nearest boundary.

        Directions (Section 3.2):
          0° E, 45° NE, 90° N, 135° NW, 180° W, 225° SW, 270° S, 315° SE.

        Returns
        -------
        distances: np.ndarray of shape (8,) — metres to the nearest
            intersection.  Rays that miss the boundary (should not happen
            for interior points) return a large sentinel value.
        """
        px, py = user_pos.x, user_pos.y
        boundary_exterior = self._walkable_area.exterior
        distances = np.empty(8, dtype=np.float64)

        for i, (dx, dy) in enumerate(_DIRECTION_VECTORS):
            # Build a long ray segment from user_pos in direction i
            ray_end = (px + dx * 1e6, py + dy * 1e6)
            ray = LineString([(px, py), ray_end])

            # Intersect ray with boundary
            intersection = ray.intersection(boundary_exterior)

            if intersection.is_empty:
                # Fallback (should not occur for interior points)
                distances[i] = 1e6
                continue

            # Distance to the *nearest* intersection point
            if isinstance(intersection, Point):
                dist = math.hypot(intersection.x - px, intersection.y - py)
            elif isinstance(intersection, (MultiLineString,)):
                # Take the closest point across all intersection components
                # Actually MultiLineString shouldn't happen with a single ray,
                # but Shapely sometimes returns MultiPoint
                min_d = 1e6
                for geom in getattr(intersection, "geoms", [intersection]):
                    if isinstance(geom, Point):
                        d = math.hypot(geom.x - px, geom.y - py)
                        if d < min_d:
                            min_d = d
                dist = min_d
            else:
                # MultiPoint or GeometryCollection — find the nearest point
                min_d = 1e6
                try:
                    pts = list(intersection.geoms)
                except Exception:
                    pts = []
                for pt in pts:
                    if isinstance(pt, Point):
                        d = math.hypot(pt.x - px, pt.y - py)
                        if d < min_d:
                            min_d = d
                dist = min_d if min_d < 1e6 else 1e6

            distances[i] = dist

        return distances

    # ------------------------------------------------------------------
    # Sub-space area  (Section 3.2)
    # ------------------------------------------------------------------

    def compute_subspace_area(self, subspace_poly: Polygon) -> float:
        """Return the area (m²) of a sub-space polygon directly via Shapely.

        Section 3.2 — sub-space area is one of the 12 physical state features.
        """
        return float(subspace_poly.area)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def contains_point(region: Polygon, pos: Point) -> bool:
        """Check whether *pos* lies strictly inside *region*."""
        return region.contains(pos)

    @staticmethod
    def _largest_polygon(geom) -> Polygon:
        """If *geom* is a MultiPolygon, return its largest component polygon."""
        if isinstance(geom, Polygon):
            return geom
        try:
            polys = list(geom.geoms)
        except AttributeError:
            # Fallback: treat as empty → small dummy polygon
            logger.warning("Geometry is not a Polygon/MultiPolygon: %s", type(geom))
            return Polygon()
        if not polys:
            return Polygon()
        # Return the polygon with the largest area
        return max(polys, key=lambda p: p.area)

    def random_interior_point(self, rng: Optional[np.random.RandomState] = None) -> Point:
        """Return a random point inside the walkable area for agent spawning."""
        if rng is None:
            rng = np.random.RandomState()
        minx, miny, maxx, maxy = self._walkable_area.bounds
        for _ in range(1000):
            x = rng.uniform(minx, maxx)
            y = rng.uniform(miny, maxy)
            pt = Point(x, y)
            if self._walkable_area.contains(pt):
                return pt
        # Fallback: centroid
        c = self._walkable_area.centroid
        return Point(c.x, c.y)

    def distance_to_boundary(self, pos: Point) -> float:
        """Shortest distance from *pos* to the walkable-area boundary."""
        return float(self._walkable_area.exterior.distance(pos))

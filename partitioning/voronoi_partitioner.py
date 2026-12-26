"""Voronoi dynamic space partitioning — the core OSP algorithm.

Section 3.2 of Jeon et al. 2022.
Given n seed points (user positions + RL-predicted offsets), generates a
Voronoi diagram clipped to the physical room, extracts sub-space polygons
and shutter edges, and validates the partition constraints.

Performance requirement: single-step partition < 1 ms (Section 3.2).
"""

from __future__ import annotations

import logging
import time
from typing import List, Optional, Tuple

import numpy as np
from scipy.spatial import Voronoi
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from config.constants import SHUTTER_WIDTH, USER_RADIUS
from partitioning.base_partitioner import BasePartitioner

logger = logging.getLogger(__name__)

EPS = 1e-8


class VoronoiPartitioner(BasePartitioner):
    """Dynamic OSP Voronoi partitioner.

    Section 3.2 — given seed points per user, compute a clipped
    Voronoi diagram where each cell is a convex sub-space.  Shared
    edges become virtual shutters inflated to ``SHUTTER_WIDTH``.

    Constraints enforced:
      - Number of sub-spaces == number of users.
      - No overlap between sub-spaces.
      - Total area ≈ room area.
      - All sub-spaces are convex polygons.
    """

    def __init__(self):
        super().__init__(name="Voronoi")

    # ------------------------------------------------------------------
    def partition(
        self,
        room: Polygon,
        num_users: int,
        seed_points: Optional[np.ndarray] = None,
        **kwargs,
    ) -> Tuple[List[Polygon], List[LineString], List[np.ndarray]]:
        """Perform Voronoi partition.

        Parameters
        ----------
        room: Polygon
            Physical room polygon.
        num_users: int
            Number of users (and sub-spaces).
        seed_points: np.ndarray of shape (num_users, 2) or None.
            If None, random seeds are generated.

        Returns
        -------
        (subspaces, shutter_edges, centroids)
        """
        t_start = time.perf_counter()

        if seed_points is None or len(seed_points) < num_users:
            # Fallback: random seeds
            seed_points = self._random_seeds(room, num_users)

        # Ensure seed_points are 2-D
        seed_points = np.atleast_2d(seed_points).astype(np.float64)
        if len(seed_points) < num_users:
            extra = self._random_seeds(room, num_users - len(seed_points))
            seed_points = np.vstack([seed_points, extra])

        seed_points = seed_points[:num_users]

        # --- Step 1: Generate Voronoi diagram ---
        # scipy.spatial.Voronoi handles the Delaunay triangulation internally.

        # Ensure seeds are within room
        for i in range(len(seed_points)):
            pt = Point(float(seed_points[i, 0]), float(seed_points[i, 1]))
            if not room.contains(pt):
                # Project to nearest interior point
                nearest = room.exterior.interpolate(room.exterior.project(pt))
                seed_points[i] = (nearest.x, nearest.y)

        # --- Step 2: Clip Voronoi cells to room boundary ---
        subspaces = self._clip_voronoi_to_room(seed_points, room)

        # --- Step 3: Validate constraints ---
        if len(subspaces) != num_users:
            logger.warning(
                "Voronoi produced %d regions (expected %d), filling with fallback",
                len(subspaces), num_users,
            )
            subspaces = self._fill_missing_regions(subspaces, room, num_users)

        # --- Step 4: Extract centroids ---
        centroids = [np.array([float(p.centroid.x), float(p.centroid.y)])
                     for p in subspaces]

        # --- Step 5: Extract shutter edges ---
        shutters = self._extract_shutter_edges(subspaces)

        # Cache
        self._subspaces = subspaces
        self._shutters = shutters
        self._centroids = centroids

        elapsed_ms = (time.perf_counter() - t_start) * 1000
        logger.debug("Voronoi partition: %d users, %d shutters, %.2f ms",
                     num_users, len(shutters), elapsed_ms)

        return subspaces, shutters, centroids

    # ------------------------------------------------------------------
    # Internal: Voronoi clipping
    # ------------------------------------------------------------------

    @staticmethod
    def _clip_voronoi_to_room(seeds: np.ndarray, room: Polygon) -> List[Polygon]:
        """Generate Voronoi cells and clip to room.

        Uses padding trick: add distant auxiliary seeds beyond the room so
        that all interior (real) seeds have bounded Voronoi cells.  Then
        intersect each real cell with the room polygon.
        """
        n_real = len(seeds)
        if n_real < 2:
            return VoronoiPartitioner._simple_polygon_partition(room, n_real)

        minx, miny, maxx, maxy = room.bounds
        W = maxx - minx
        H = maxy - miny
        pad = max(W, H) * 2

        # Add 4 auxiliary seeds far outside the room corners
        aux_seeds = np.array([
            [minx - pad, miny - pad],
            [maxx + pad, miny - pad],
            [maxx + pad, maxy + pad],
            [minx - pad, maxy + pad],
        ], dtype=np.float64)

        all_seeds = np.vstack([seeds, aux_seeds])

        vor = Voronoi(all_seeds)

        subspaces: List[Polygon] = []
        for i in range(n_real):
            region_idx = vor.point_region[i]
            region_v = vor.regions[region_idx]
            if not region_v or -1 in region_v:
                # Unbounded — shouldn't happen with aux seeds, fallback
                cell = VoronoiPartitioner._cell_from_halfplanes(i, seeds, room)
            else:
                coords = np.array([vor.vertices[v] for v in region_v])
                # Sort vertices angularly around centroid for a proper polygon
                center = coords.mean(axis=0)
                angles = np.arctan2(coords[:, 1] - center[1],
                                    coords[:, 0] - center[0])
                coords = coords[np.argsort(angles)]
                cell = Polygon(coords)

            if cell.is_empty:
                continue
            try:
                clipped = room.intersection(cell)
            except Exception:
                continue
            if clipped.is_empty:
                continue
            if isinstance(clipped, Polygon):
                subspaces.append(clipped)
            else:
                try:
                    polys = list(clipped.geoms)
                    subspaces.append(max(polys, key=lambda p: p.area))
                except Exception:
                    pass

        return subspaces

    @staticmethod
    def _cell_from_halfplanes(idx: int, seeds: np.ndarray, room: Polygon) -> Polygon:
        """Fallback: build a Voronoi cell by intersecting half-planes.

        For seed *idx*, intersect the half-planes defined by the
        perpendicular bisectors with every other seed.
        """
        cell = Polygon(room)
        pi = seeds[idx]
        for j in range(len(seeds)):
            if j == idx:
                continue
            pj = seeds[j]
            direction = pj - pi
            d_norm = float(np.linalg.norm(direction))
            if d_norm < 1e-9:
                continue
            n = direction / d_norm  # unit vector from pi to pj
            mid = (pi + pj) / 2.0

            # Half-plane: points x where dot(x - mid, n) <= 0  (pi's side)
            D = max(room.bounds[2] - room.bounds[0],
                    room.bounds[3] - room.bounds[1]) * 5
            # Tangential direction
            t = np.array([-n[1], n[0]], dtype=np.float64)
            # Rectangle far on pi's side
            a = mid - n * D - t * D   # far opposite corner
            b = mid - n * D + t * D
            c = mid + n * D + t * D   # pi's side
            d_pt = mid + n * D - t * D
            hp = Polygon([a, b, c, d_pt])
            try:
                cell = cell.intersection(hp)
            except Exception:
                continue
            if cell.is_empty:
                break
        return cell

    @staticmethod
    def _simple_polygon_partition(room: Polygon, n: int) -> List[Polygon]:
        """Fallback: partition room into n vertical strips."""
        minx, miny, maxx, maxy = room.bounds
        width = (maxx - minx) / n
        subspaces = []
        for i in range(n):
            x0 = minx + i * width
            x1 = x0 + width
            strip = Polygon([
                (x0, miny), (x1, miny), (x1, maxy), (x0, maxy),
            ])
            clipped = room.intersection(strip)
            if not clipped.is_empty:
                if isinstance(clipped, Polygon):
                    subspaces.append(clipped)
                else:
                    try:
                        polys = list(clipped.geoms)
                        subspaces.append(max(polys, key=lambda p: p.area))
                    except Exception:
                        pass
        return subspaces[:n]

    # ------------------------------------------------------------------
    # Internal: shutter extraction  (Section 3.2)
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_shutter_edges(subspaces: List[Polygon]) -> List[LineString]:
        """Extract shared edges between adjacent Voronoi cells as shutters.

        Section 3.2 — each shared boundary becomes a virtual shutter.
        """
        shutters: List[LineString] = []
        n = len(subspaces)
        for i in range(n):
            for j in range(i + 1, n):
                try:
                    inter = subspaces[i].intersection(subspaces[j])
                except Exception:
                    continue
                if inter.is_empty:
                    continue
                if inter.geom_type == "LineString":
                    shutters.append(inter)
                elif inter.geom_type in ("MultiLineString", "GeometryCollection"):
                    for g in inter.geoms:
                        if g.geom_type == "LineString":
                            shutters.append(g)
        return shutters

    # ------------------------------------------------------------------
    # Internal: validation & fallback
    # ------------------------------------------------------------------

    @staticmethod
    def _fill_missing_regions(
        existing: List[Polygon], room: Polygon, target_n: int
    ) -> List[Polygon]:
        """Fill missing regions when Voronoi produces too few cells."""
        if len(existing) >= target_n:
            return existing[:target_n]

        # Subtract existing regions from room to find uncovered area
        covered = unary_union(existing) if existing else Polygon()
        uncovered = room.difference(covered)

        if uncovered.is_empty:
            # Just duplicate and split
            return VoronoiPartitioner._simple_polygon_partition(room, target_n)

        # Split uncovered area into the needed number of pieces
        missing = target_n - len(existing)
        unfilled_polys = []
        if isinstance(uncovered, Polygon):
            unfilled_polys = [uncovered]
        else:
            try:
                unfilled_polys = list(uncovered.geoms)
            except Exception:
                unfilled_polys = []

        result = list(existing)
        for poly in unfilled_polys[:missing]:
            result.append(poly)

        # If still short, subdivide
        while len(result) < target_n and result:
            largest = max(result, key=lambda p: p.area)
            result.remove(largest)
            # Split the largest polygon
            minx, miny, maxx, maxy = largest.bounds
            midx = (minx + maxx) / 2
            left = Polygon([
                (minx, miny), (midx, miny), (midx, maxy), (minx, maxy),
            ])
            right = Polygon([
                (midx, miny), (maxx, miny), (maxx, maxy), (midx, maxy),
            ])
            for half in [left, right]:
                clipped = largest.intersection(half)
                if not clipped.is_empty and isinstance(clipped, Polygon):
                    result.append(clipped)

        return result[:target_n]

    # ------------------------------------------------------------------
    # Internal: seed generation
    # ------------------------------------------------------------------

    @staticmethod
    def _random_seeds(room: Polygon, n: int,
                      rng: np.random.RandomState = None) -> np.ndarray:
        """Generate n random seed points inside room."""
        if rng is None:
            rng = np.random.RandomState()
        minx, miny, maxx, maxy = room.bounds
        seeds = np.empty((n, 2), dtype=np.float64)
        for i in range(n):
            for _ in range(200):
                x = rng.uniform(minx + 0.1, maxx - 0.1)
                y = rng.uniform(miny + 0.1, maxy - 0.1)
                if room.contains(Point(x, y)):
                    seeds[i] = (x, y)
                    break
            else:
                seeds[i] = (room.centroid.x, room.centroid.y)
        return seeds

    # ------------------------------------------------------------------
    # Constraint validation
    # ------------------------------------------------------------------

    def validate_partition(self, subspaces: List[Polygon],
                           room: Polygon) -> Tuple[bool, str]:
        """Check partition constraints from Section 3.2.

        Returns (is_valid, message).
        """
        if len(subspaces) == 0:
            return False, "No sub-spaces generated"

        # 1. All subspaces are convex
        for i, sp in enumerate(subspaces):
            if not self._is_convex(sp):
                return False, f"Sub-space {i} is not convex"

        # 2. No overlap
        for i in range(len(subspaces)):
            for j in range(i + 1, len(subspaces)):
                if subspaces[i].intersects(subspaces[j]):
                    inter = subspaces[i].intersection(subspaces[j])
                    if inter.area > 0.01:  # tiny overlaps from float precision
                        return False, f"Sub-spaces {i} and {j} overlap (area={inter.area:.4f})"

        # 3. Total area ≈ room area (within 10%)
        total_area = sum(sp.area for sp in subspaces)
        room_area = room.area
        if abs(total_area - room_area) / room_area > 0.10:
            return False, f"Area mismatch: subspaces={total_area:.2f}, room={room_area:.2f}"

        return True, "OK"

    @staticmethod
    def _is_convex(poly: Polygon) -> bool:
        """Check polygon convexity by verifying all interior angles ≤ 180°."""
        coords = list(poly.exterior.coords)
        if len(coords) < 4:
            return True
        sign = None
        n = len(coords) - 1  # last = first
        for i in range(n):
            p0 = np.array(coords[i])
            p1 = np.array(coords[(i + 1) % n])
            p2 = np.array(coords[(i + 2) % n])
            cross = np.cross(p1 - p0, p2 - p1)
            if abs(cross) < 1e-9:
                continue
            s = 1 if cross > 0 else -1
            if sign is None:
                sign = s
            elif s != sign:
                return False
        return True

"""Uniform Partitioning with Lloyd relaxation.

Section 3.2 of Jeon et al. 2022.
Produces n approximately equal-area convex sub-spaces with static shutters.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np
from scipy.spatial import Voronoi
from shapely.geometry import LineString, Point, Polygon

from config.constants import LLOYD_MAX_ITERATIONS, LLOYD_CONVERGENCE_THRESHOLD
from partitioning.base_partitioner import BasePartitioner

logger = logging.getLogger(__name__)


class UniformPartitioner(BasePartitioner):
    """Uniform space partitioning via Lloyd-relaxed Voronoi.

    Steps (Section 3.2):
      1. Randomly place n seed points in the room.
      2. Construct Voronoi diagram, clip to room boundaries.
      3. Compute each sub-region's centroid.
      4. Move seeds to centroids.
      5. Repeat 2–4 for 100 iterations or until displacement < 1e-3 m.

    Output: n convex sub-spaces of equal area, with static shutters along
    their shared edges.
    """

    def __init__(self, max_iter: int = LLOYD_MAX_ITERATIONS,
                 convergence: float = LLOYD_CONVERGENCE_THRESHOLD):
        super().__init__(name="UP")
        self.max_iter = max_iter
        self.convergence = convergence

    # ------------------------------------------------------------------
    def partition(
        self,
        room: Polygon,
        num_users: int,
        rng: np.random.RandomState = None,
        **kwargs,
    ) -> Tuple[List[Polygon], List[LineString], List[np.ndarray]]:
        """Execute Lloyd-relaxed Voronoi partition.

        Parameters
        ----------
        room: Polygon
            Physical room polygon.
        num_users: int
            Number of sub-spaces to create.
        rng: RandomState or None.

        Returns
        -------
        (subspaces, shutters, centroids)
        """
        if rng is None:
            rng = np.random.RandomState()

        minx, miny, maxx, maxy = room.bounds

        # Step 1: Random seed points inside room
        seeds = self._random_seeds(room, num_users, rng)

        # Lloyd iteration
        for iteration in range(self.max_iter):
            # Step 2: Voronoi + clip to room
            subspaces = self._voronoi_clip(seeds, room, num_users)

            if len(subspaces) < num_users:
                logger.warning("Voronoi produced fewer than %d regions, reseeding", num_users)
                seeds = self._random_seeds(room, num_users, rng)
                continue

            # Step 3: Centroids
            centroids = np.array([self._polygon_centroid(p) for p in subspaces])

            # Step 4: Move seeds
            displacements = np.linalg.norm(centroids - seeds, axis=1)
            max_disp = float(np.max(displacements))

            seeds = centroids.copy()

            # Step 5: Convergence check
            if max_disp < self.convergence:
                logger.debug("Lloyd converged at iteration %d (max_disp=%.4f)", iteration, max_disp)
                break

        # Final partition
        subspaces = self._voronoi_clip(seeds, room, num_users)
        centroids = [np.array(self._polygon_centroid(p)) for p in subspaces]

        # Extract shutter lines (shared edges)
        shutters = self._extract_shutters(subspaces)

        # Cache
        self._subspaces = subspaces
        self._shutters = shutters
        self._centroids = centroids

        return subspaces, shutters, centroids

    # ------------------------------------------------------------------
    # Internal: Voronoi + clipping
    # ------------------------------------------------------------------

    @staticmethod
    def _random_seeds(room: Polygon, n: int, rng: np.random.RandomState) -> np.ndarray:
        """Generate *n* random seed points inside *room*."""
        seeds = np.empty((n, 2), dtype=np.float64)
        minx, miny, maxx, maxy = room.bounds
        for i in range(n):
            for _attempt in range(200):
                x = rng.uniform(minx + 0.1, maxx - 0.1)
                y = rng.uniform(miny + 0.1, maxy - 0.1)
                pt = Point(x, y)
                if room.contains(pt):
                    seeds[i] = (x, y)
                    break
            else:
                # Fallback
                c = room.centroid
                seeds[i] = (c.x + rng.uniform(-1, 1), c.y + rng.uniform(-1, 1))
        return seeds

    @staticmethod
    def _voronoi_clip(seeds: np.ndarray, room: Polygon, n: int) -> List[Polygon]:
        """Compute Voronoi diagram of *seeds* and clip cells to *room*.

        Uses padding trick: add auxiliary points far outside the room so
        interior cells are all bounded, then clip to room.
        """
        if len(seeds) < 2:
            return UniformPartitioner._simple_partition(room, n)

        minx, miny, maxx, maxy = room.bounds
        W = maxx - minx
        H = maxy - miny
        pad = max(W, H) * 2

        aux_seeds = np.array([
            [minx - pad, miny - pad],
            [maxx + pad, miny - pad],
            [maxx + pad, maxy + pad],
            [minx - pad, maxy + pad],
        ], dtype=np.float64)

        all_seeds = np.vstack([seeds, aux_seeds])
        vor = Voronoi(all_seeds)

        subspaces = []
        for i in range(len(seeds)):
            region_idx = vor.point_region[i]
            region_v = vor.regions[region_idx]
            if not region_v or -1 in region_v:
                # Fallback: simple strip partition for this cell
                continue
            coords = np.array([vor.vertices[v] for v in region_v])
            center = coords.mean(axis=0)
            angles = np.arctan2(coords[:, 1] - center[1],
                                coords[:, 0] - center[0])
            coords_sorted = coords[np.argsort(angles)]
            cell_poly = Polygon(coords_sorted)

            try:
                clipped = room.intersection(cell_poly)
                if not clipped.is_empty and isinstance(clipped, Polygon):
                    subspaces.append(clipped)
                elif not clipped.is_empty:
                    try:
                        polys = list(clipped.geoms)
                        subspaces.append(max(polys, key=lambda p: p.area))
                    except Exception:
                        pass
            except Exception:
                pass

        # If Voronoi failed, fill with simple partition
        if len(subspaces) < n:
            subspaces = UniformPartitioner._simple_partition(room, n)

        return subspaces[:n]

    @staticmethod
    def _unbounded_voronoi_cell(vor: Voronoi, point_idx: int, room: Polygon) -> Polygon:
        """Approximate an unbounded Voronoi cell by intersecting with a large bounding box."""
        region_idx = vor.point_region[point_idx]
        region_vertices = vor.regions[region_idx]
        if -1 not in region_vertices:
            # Shouldn't happen with this function, but be safe
            coords = [vor.vertices[v] for v in region_vertices if v != -1]
            return Polygon(coords)

        # Build a polygon from finite vertices + ray extensions
        minx, miny, maxx, maxy = room.bounds
        margin = max(maxx - minx, maxy - miny) * 2
        big_box = Polygon([
            (minx - margin, miny - margin),
            (maxx + margin, miny - margin),
            (maxx + margin, maxy + margin),
            (minx - margin, maxy + margin),
        ])

        # Build polygon from finite vertices
        finite_verts = [vor.vertices[v] for v in region_vertices if v != -1]
        if len(finite_verts) < 3:
            # Degenerate — return a small region around the seed
            seed = vor.points[point_idx]
            return Point(seed).buffer(1.0)

        return Polygon(finite_verts).intersection(big_box)

    @staticmethod
    def _simple_partition(room: Polygon, n: int) -> List[Polygon]:
        """Fallback: divide the room into *n* roughly-equal vertical strips."""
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
        return subspaces

    # ------------------------------------------------------------------
    # Internal: shutter extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_shutters(subspaces: List[Polygon]) -> List[LineString]:
        """Find shared edges between adjacent sub-spaces.

        Each shared edge becomes a shutter.  Section 3.2.
        """
        shutters = []
        n = len(subspaces)
        for i in range(n):
            for j in range(i + 1, n):
                intersection = subspaces[i].intersection(subspaces[j])
                if intersection.is_empty:
                    continue
                # Shared edges are linestrings
                if hasattr(intersection, "geom_type"):
                    if intersection.geom_type == "LineString":
                        shutters.append(intersection)
                    elif intersection.geom_type == "MultiLineString":
                        for line in intersection.geoms:
                            shutters.append(line)
                    elif intersection.geom_type == "GeometryCollection":
                        for geom in intersection.geoms:
                            if geom.geom_type == "LineString":
                                shutters.append(geom)
        return shutters

    # ------------------------------------------------------------------
    # Internal: polygon centroid
    # ------------------------------------------------------------------

    @staticmethod
    def _polygon_centroid(poly: Polygon) -> Tuple[float, float]:
        c = poly.centroid
        return (float(c.x), float(c.y))

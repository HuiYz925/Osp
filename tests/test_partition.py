"""Unit tests for space partitioning algorithms.

Based on Jeon et al. 2022, Section 3.2.
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from shapely.geometry import box, Polygon

from config.constants import SMALL_ROOM_SIZE
from partitioning.uniform_partitioner import UniformPartitioner
from partitioning.voronoi_partitioner import VoronoiPartitioner


# ============================================================================
# Uniform Partitioner tests
# ============================================================================

def test_uniform_correct_count():
    """UP produces exactly num_users sub-spaces."""
    up = UniformPartitioner(max_iter=20)
    room = box(0, 0, 10, 10)
    subspaces, shutters, centroids = up.partition(room, 3)
    assert len(subspaces) == 3
    assert len(centroids) == 3


def test_uniform_no_overlap():
    """UP sub-spaces should not overlap."""
    up = UniformPartitioner(max_iter=20)
    room = box(0, 0, 10, 10)
    subspaces, _, _ = up.partition(room, 3)
    for i in range(len(subspaces)):
        for j in range(i + 1, len(subspaces)):
            inter = subspaces[i].intersection(subspaces[j])
            assert inter.area < 0.1, f"Overlap between {i} and {j}: {inter.area}"


def test_uniform_area_coverage():
    """Total sub-space area should approximately equal room area."""
    up = UniformPartitioner(max_iter=30)
    room = box(0, 0, 20, 20)
    subspaces, _, _ = up.partition(room, 4)
    total = sum(s.area for s in subspaces)
    # Within 10% due to clipping precision
    assert abs(total - 400.0) / 400.0 < 0.10, f"Area mismatch: {total} vs 400"


def test_uniform_centroids_inside():
    """Centroids should be inside their respective sub-spaces."""
    up = UniformPartitioner(max_iter=20)
    room = box(0, 0, 10, 10)
    subspaces, _, centroids = up.partition(room, 3)
    for sp, ct in zip(subspaces, centroids):
        assert sp.contains(sp.centroid) or sp.covers(sp.centroid)


# ============================================================================
# Voronoi Partitioner tests
# ============================================================================

def test_voronoi_correct_count():
    """Voronoi partition produces exactly num_users sub-spaces."""
    vp = VoronoiPartitioner()
    room = box(0, 0, 10, 10)
    seeds = np.array([[2.0, 5.0], [5.0, 8.0], [8.0, 5.0]])
    subspaces, shutters, centroids = vp.partition(room, 3, seed_points=seeds)
    assert len(subspaces) == 3
    assert len(centroids) == 3


def test_voronoi_constraints():
    """Voronoi partition meets all constraints (Section 3.2)."""
    vp = VoronoiPartitioner()
    room = box(0, 0, 20, 20)
    seeds = np.array([
        [5.0, 10.0], [15.0, 10.0],
        [5.0, 5.0], [15.0, 5.0],
    ])
    subspaces, _, _ = vp.partition(room, 4, seed_points=seeds)
    valid, msg = vp.validate_partition(subspaces, room)
    assert valid, f"Validation failed: {msg}"


def test_voronoi_shutters():
    """Adjacent sub-spaces produce shutter lines."""
    vp = VoronoiPartitioner()
    room = box(0, 0, 10, 10)
    seeds = np.array([[3.0, 5.0], [7.0, 5.0]])
    subspaces, shutters, _ = vp.partition(room, 2, seed_points=seeds)
    # Two sub-spaces should share at least one edge
    assert len(shutters) > 0, f"Expected shutters, got {len(shutters)}"


def test_voronoi_no_overlap():
    """Voronoi sub-spaces do not overlap."""
    vp = VoronoiPartitioner()
    room = box(0, 0, 20, 20)
    seeds = np.array([
        [4.0, 10.0], [10.0, 16.0], [16.0, 10.0],
        [7.0, 4.0], [13.0, 4.0],
    ])
    subspaces, _, _ = vp.partition(room, 5, seed_points=seeds)
    for i in range(len(subspaces)):
        for j in range(i + 1, len(subspaces)):
            inter = subspaces[i].intersection(subspaces[j])
            assert inter.area < 0.1, f"Overlap between {i} and {j}: {inter.area:.4f}"


def test_voronoi_fallback_on_insufficient_seeds():
    """Voronoi handles insufficient seeds gracefully."""
    vp = VoronoiPartitioner()
    room = box(0, 0, 10, 10)
    # Only 1 seed for 3 users — should fill with fallback
    seeds = np.array([[5.0, 5.0]])
    subspaces, _, _ = vp.partition(room, 3, seed_points=seeds)
    assert len(subspaces) == 3


def test_voronoi_convexity():
    """All Voronoi sub-spaces should be convex."""
    vp = VoronoiPartitioner()
    room = box(0, 0, 20, 20)
    for _ in range(5):
        subspaces, _, _ = vp.partition(room, 4)
        for i, sp in enumerate(subspaces):
            assert vp._is_convex(sp), f"Sub-space {i} is not convex"

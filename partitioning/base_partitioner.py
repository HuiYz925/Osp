"""Abstract base class for space partitioners.

Section 3.2 of Jeon et al. 2022.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Tuple

import numpy as np
from shapely.geometry import LineString, Point, Polygon


class BasePartitioner(ABC):
    """Interface for space partitioners (uniform and Voronoi)."""

    def __init__(self, name: str = "base"):
        self.name = name
        self._subspaces: List[Polygon] = []
        self._shutters: List[LineString] = []
        self._centroids: List[np.ndarray] = []

    @abstractmethod
    def partition(
        self,
        room: Polygon,
        num_users: int,
        **kwargs,
    ) -> Tuple[List[Polygon], List[LineString], List[np.ndarray]]:
        """Partition *room* into *num_users* sub-spaces.

        Returns
        -------
        (subspaces, shutter_edges, centroids)
            - subspaces: list of convex polygons, one per user.
            - shutter_edges: shared edges between subspaces (empty for static UP).
            - centroids: centroid of each sub-space.
        """
        ...

    @property
    def subspaces(self) -> List[Polygon]:
        """Current sub-space polygons."""
        return self._subspaces

    @property
    def shutters(self) -> List[LineString]:
        """Current shutter edges."""
        return self._shutters

    @property
    def centroids(self) -> List[np.ndarray]:
        """Current sub-space centroids."""
        return self._centroids

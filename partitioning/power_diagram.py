"""Power-diagram (Laguerre) partitioning with FIXED sites and prescribed areas.

Why this exists
---------------
In a plain Voronoi partition the only free variable is the SITE, and the sites
are the users -- moving one changes the boundary *and* drags the controller's
steering target (the cell centroid), which is what made every predictive seed
offset fail.  A power diagram adds a second, independent variable:

    V_i = { x :  ||x - p_i||^2 - w_i  <=  ||x - p_j||^2 - w_j   for all j }
                                  ^^^
    the WEIGHT w_i moves the boundary without moving the site.

Pairwise boundaries are straight lines, so each cell is the intersection of
half-planes -- clipped against the room it is an exact convex polygon.  The map
w -> (cell areas) is monotone, and its Jacobian is known in closed form, so the
weights that realise a prescribed set of areas can be found by a damped Newton
iteration.

This is the dual formulation of semi-discrete optimal transport (Laguerre
cells), which is why the weights are meaningful rather than ad hoc:

    * Aurenhammer/Hoffmann/Aronov-type Minkowski results, and
      Bourne & Roper, "Centroidal power diagrams, Lloyd's algorithm and
      applications to optimal location problems", arXiv:1409.2786
    * Pavone et al., "Equitable Partitioning Policies for Mobile Robotic
      Networks", arXiv:0903.5267  (equal-measure cells via power diagrams)
    * Bansil & Kitagawa, "A Newton algorithm for semi-discrete optimal
      transport with storage fees", arXiv:1908.11533  (hard capacity
      constraints; Laguerre-cell stability)

Containment constraint
----------------------
``w_i`` can be so much smaller than ``w_j`` that p_i ends up OUTSIDE its own
cell -- for a walking user that means an immediate collision.  p_i is in cell i
iff ``w_i - w_j >= -||p_i - p_j||^2`` for every j, so the solver projects onto
that set.  (This is the exact analogue of OSP's q_t bound.)
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from partitioning.base_partitioner import BasePartitioner

EPS = 1e-9

#: Outward nudge applied before cutting a bisector line with a cell.  A cell is
#: built by clipping against large helper boxes, so its edge sits ~1e-14 away
#: from the exact bisector it came from and the line can miss the polygon
#: entirely (a coin flip per pair).  The nudge absorbs that; it shifts areas by
#: ~1e-6 * perimeter, i.e. far below any tolerance we care about.
SNAP = 1e-6


# ----------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------


def _halfplane_polygon(normal: np.ndarray, offset: float, room: Polygon) -> Polygon:
    """Polygon covering { x : normal . x <= offset }, large enough for *room*."""
    n = np.asarray(normal, dtype=float)
    nn = float(np.linalg.norm(n))
    if nn < EPS:
        return room
    n = n / nn
    t = np.array([-n[1], n[0]])
    minx, miny, maxx, maxy = room.bounds
    B = 2.0 * max(maxx - minx, maxy - miny) + 10.0
    q = n * (offset / nn)                      # foot of the line on the normal
    verts = [q - t * B, q + t * B, q + t * B - n * B, q - t * B - n * B]
    return Polygon(verts)


def power_cells(room: Polygon, sites: Sequence[np.ndarray],
                weights: Sequence[float]) -> List[Polygon]:
    """Laguerre cells of *sites* with *weights*, clipped to *room*."""
    sites = [np.asarray(p, dtype=float) for p in sites]
    w = np.asarray(weights, dtype=float)
    n = len(sites)
    cells: List[Polygon] = []
    for i in range(n):
        poly: Polygon = room
        for j in range(n):
            if i == j:
                continue
            d = sites[j] - sites[i]
            rhs = 0.5 * (float(sites[j] @ sites[j]) - float(sites[i] @ sites[i])
                         - w[j] + w[i])
            poly = poly.intersection(_halfplane_polygon(d, rhs, room))
            if poly.is_empty:
                break
        if poly.is_empty or not isinstance(poly, Polygon):
            # keep the largest piece if the clip produced a multipolygon
            if hasattr(poly, "geoms"):
                parts = [g for g in poly.geoms if isinstance(g, Polygon) and not g.is_empty]
                poly = max(parts, key=lambda g: g.area) if parts else Polygon()
            else:
                poly = Polygon()
        cells.append(poly)
    return cells


def bisector_segment(room: Polygon, sites: Sequence[np.ndarray],
                     weights: Sequence[float], i: int, j: int) -> Optional[LineString]:
    """The exact i-j power bisector, as one long segment."""
    pi = np.asarray(sites[i], dtype=float)
    pj = np.asarray(sites[j], dtype=float)
    d = pj - pi
    dd = float(np.linalg.norm(d))
    if dd < EPS:
        return None
    n = d / dd
    rhs = 0.5 * (float(pj @ pj) - float(pi @ pi)
                 - float(weights[j]) + float(weights[i]))
    q = n * (rhs / dd)
    t = np.array([-n[1], n[0]])
    minx, miny, maxx, maxy = room.bounds
    L = 2.0 * max(maxx - minx, maxy - miny) + 10.0
    return LineString([tuple(q - t * L), tuple(q + t * L)])


def shared_edge(cell_i: Polygon, room: Polygon, sites, weights, i: int, j: int):
    """Shared i-j boundary: cut the *exact* bisector line with cell i.

    Intersecting the two cells directly is numerically fragile -- the two
    polygons represent the same boundary line with slightly different floats,
    so shapely returns a sliver polygon of area ~1e-15 instead of a LineString
    and the edge is silently lost.  Clipping the exact line by cell i is robust.
    """
    if cell_i.is_empty:
        return None
    seg = bisector_segment(room, sites, weights, i, j)
    if seg is None:
        return None
    inter = cell_i.buffer(SNAP, join_style=2).intersection(seg)
    if inter.is_empty:
        return None
    if inter.geom_type == "LineString":
        return inter if inter.length > 1e-6 else None
    if hasattr(inter, "geoms"):
        parts = [g for g in inter.geoms
                 if g.geom_type == "LineString" and g.length > 1e-6]
        if parts:
            return max(parts, key=lambda g: g.length)
    return None


def area_jacobian(room: Polygon, sites: Sequence[np.ndarray],
                  weights: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, List[Polygon]]:
    """(J, areas, cells) where J_ij = d area_i / d w_j (closed form).

    Moving w_i by dw moves the i-j boundary towards j by dw / (2 ||p_i-p_j||),
    so cell i gains  length(edge) * dw / (2 ||p_i-p_j||).
    """
    sites = [np.asarray(p, dtype=float) for p in sites]
    n = len(sites)
    cells = power_cells(room, sites, weights)
    areas = np.array([c.area for c in cells], dtype=float)
    J = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            seg = shared_edge(cells[i], room, sites, weights, i, j)
            if seg is None:
                continue
            d = float(np.linalg.norm(sites[i] - sites[j]))
            if d < EPS:
                continue
            g = float(seg.length) / (2.0 * d)
            J[i, i] += g
            J[j, j] += g
            J[i, j] -= g
            J[j, i] -= g
    return J, areas, cells


# ----------------------------------------------------------------------
# solver
# ----------------------------------------------------------------------


def enforce_containment(weights: np.ndarray, sites: Sequence[np.ndarray]) -> np.ndarray:
    """Project weights so every site stays inside its own cell.

    Need  w_i - w_j >= -||p_i - p_j||^2  for all i != j.  A few Jacobi sweeps
    (raise the smaller weight) is enough -- only the differences matter, so we
    re-centre afterwards.
    """
    w = np.asarray(weights, dtype=float).copy()
    sites = [np.asarray(p, dtype=float) for p in sites]
    n = len(sites)
    for _ in range(6):
        changed = False
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                d2 = float((sites[i] - sites[j]) @ (sites[i] - sites[j]))
                if w[i] - w[j] < -d2 - 1e-12:
                    w[i] = w[j] - d2
                    changed = True
        if not changed:
            break
    return w - w[0]


def solve_weights_for_areas(room: Polygon, sites: Sequence[np.ndarray],
                            targets: Sequence[float], tol: float = 0.01,
                            max_iter: int = 40, verbose: bool = False):
    """Find weights so that cell areas equal *targets* (up to *tol* relative).

    Returns (weights, areas, relative_error, iterations, ok).
    """
    sites = [np.asarray(p, dtype=float) for p in sites]
    n = len(sites)
    targets = np.asarray(targets, dtype=float)
    if targets.sum() <= EPS:
        targets = np.full(n, room.area / n)
    targets = targets * (room.area / targets.sum())     # make them sum to the room

    w = np.zeros(n)
    ok = False
    rel = float("inf")
    it = 0
    for it in range(1, max_iter + 1):
        J, areas, _ = area_jacobian(room, sites, w)
        res = areas - targets
        rel = float(np.max(np.abs(res)) / max(targets.mean(), EPS))
        if rel <= tol:
            ok = True
            break
        if n == 1:
            break
        Jr = J[1:, 1:]
        rr = res[1:]
        try:
            dw = -np.linalg.solve(Jr, rr)
        except np.linalg.LinAlgError:
            dw = -np.linalg.lstsq(Jr, rr, rcond=None)[0]
        step = 1.0
        improved = False
        for _ in range(14):
            w_new = w.copy()
            w_new[1:] += step * dw
            w_new = enforce_containment(w_new, sites)
            _, areas_new, _ = area_jacobian(room, sites, w_new)
            rel_new = float(np.max(np.abs(areas_new - targets)) / max(targets.mean(), EPS))
            if rel_new < rel:
                w, rel, improved = w_new, rel_new, True
                break
            step *= 0.5
        if not improved:
            break
        if verbose:
            print(f"    iter {it:2d}  rel err {rel:.4f}  step {step:.3f}")
    J, areas, _ = area_jacobian(room, sites, w)
    rel = float(np.max(np.abs(areas - targets)) / max(targets.mean(), EPS))
    return w, areas, rel, it, (rel <= tol)


def solve_weights_scaled(room: Polygon, sites: Sequence[np.ndarray],
                         targets: Sequence[float], tol: float = 0.01,
                         max_iter: int = 40):
    """Solve, shrinking the requested deviation until it becomes feasible.

    Not every area vector is realisable while keeping every site inside its own
    cell: the containment bound ``w_i - w_j >= -||p_i - p_j||^2`` implies a
    MINIMUM feasible area for each user, so asking for one very small cell can
    be impossible.  That is a physical statement, not a numerical one -- for a
    walking user, leaving their own cell means an immediate reset.

    This returns the largest scale ``t`` in [0, 1] for which
    ``uniform + t * (targets - uniform)`` is solvable, together with the
    achieved areas, so the caller can see how much redistribution the geometry
    actually allows.
    """
    n = len(sites)
    targets = np.asarray(targets, dtype=float)
    if targets.sum() <= EPS:
        targets = np.full(n, room.area / n)
    targets = targets * (room.area / targets.sum())
    uniform = np.full(n, room.area / n)
    last = None
    for t in (1.0, 0.8, 0.6, 0.45, 0.35, 0.25, 0.18, 0.12, 0.08, 0.04, 0.0):
        tgt = uniform + t * (targets - uniform)
        w, areas, rel, iters, ok = solve_weights_for_areas(
            room, sites, tgt, tol=tol, max_iter=max_iter)
        last = (t, w, areas, tgt, rel, iters, ok)
        if ok:
            return last
    return last


# ----------------------------------------------------------------------
# framework adapter
# ----------------------------------------------------------------------


class PowerDiagramPartitioner(BasePartitioner):
    """BasePartitioner implementation using power cells with prescribed areas.

    ``partition(..., seed_points=sites, target_areas=[...])``: the sites stay
    exactly where they are given (in our pipeline: the users' positions), and
    the weights are solved so the cells hit the requested areas.
    """

    def __init__(self, tol: float = 0.01, max_iter: int = 40):
        super().__init__(name="PowerDiagram")
        self.tol = tol
        self.max_iter = max_iter
        self.last_report = {}

    def partition(self, room: Polygon, num_users: int,
                  seed_points: Optional[np.ndarray] = None,
                  target_areas: Optional[Sequence[float]] = None,
                  weights: Optional[Sequence[float]] = None,
                  **kwargs):
        if seed_points is None or len(seed_points) < num_users:
            raise ValueError("PowerDiagramPartitioner needs one site per user")
        sites = [np.asarray(p, dtype=float) for p in list(seed_points)[:num_users]]

        if weights is not None:
            # Direct-weight path (R2MPE mechanism): the weights are used
            # verbatim (only differences matter, so centre them), then
            # projected so every site stays inside its own cell.  NO area
            # solver — areas are an OUTPUT of the weights, never a target
            # (inverting for areas was falsified: confounded with the
            # centroid, corr +0.64).
            w = np.asarray(list(weights)[:num_users], dtype=float).copy()
            w = w - w.mean()
            w = enforce_containment(w, sites)
            cells = power_cells(room, sites, w)
            self.last_report = {
                "mode": "direct_weights",
                "weights": w.tolist(),
                "areas": [c.area for c in cells],
            }
            # fall through to the shared shutter/centroid assembly below
        else:
            if target_areas is None:
                targets = np.full(num_users, room.area / num_users)
            else:
                targets = np.asarray(list(target_areas)[:num_users], dtype=float)

            t_scale, w, areas, tgt_used, rel, iters, ok = solve_weights_scaled(
                room, sites, targets, tol=self.tol, max_iter=self.max_iter)
            cells = power_cells(room, sites, w)
            self.last_report = {"mode": "area_solver", "rel_area_error": rel,
                                "iterations": iters, "converged": ok,
                                "areas": areas.tolist(), "targets": targets.tolist(),
                                "targets_used": tgt_used.tolist(),
                                "feasibility_scale": t_scale,
                                "weights": w.tolist()}

        # shutters = shared boundaries between different cells
        shutters: List[LineString] = []
        for i in range(len(cells)):
            for j in range(i + 1, len(cells)):
                seg = shared_edge(cells[i], room, sites, w, i, j)
                if seg is not None:
                    shutters.append(seg)

        centroids = [np.array([c.centroid.x, c.centroid.y]) if not c.is_empty
                     else np.array(sites[i]) for i, c in enumerate(cells)]
        contained = []
        for c, s in zip(cells, sites):
            pt = Point(float(s[0]), float(s[1]))
            contained.append(bool(c.contains(pt) or c.distance(pt) <= 1e-9))

        self._subspaces, self._shutters, self._centroids = cells, shutters, centroids
        self.last_report["sites_in_own_cell"] = contained
        return cells, shutters, centroids

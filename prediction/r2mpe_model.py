"""R2MPE reachable-region probability field -- closed-form port for E1.

Faithful re-implementation of the mentor's field (Li & Fan, TVCG 2025, as
implemented in ``pyrdw/pyrdw/space/scene.py``) for EMPTY rectangular rooms:

    U(v | user_loc, user_fwd) = flat_weight(v)
        * exp( -(4.5 * (theta / pi)^2  +  0.5 * (d / human_step)^2) ) / (2*pi)

where ``theta`` is the angle between ``v - user_loc`` and the user's forward
direction and ``d`` its length.  ``flat_weight`` is the mentor's stationary
precomputation ``calc_r2mpe_precomputation``, which in an empty room is the
wall-decay field

    flat_weight(v) = blur( exp(-flat_sig / D(v)^2) ),   flat_sig = 0.1

with ``D(v)`` the distance from ``v`` to the nearest wall (metres) and
``blur`` the iterative 5x5 Gaussian smoothing of
``pyrdw/lib/image.py::blur_image``: the field is fed back after every pass
(``_copy_into_padding(padding_data, itera_data, ...)`` at the end of the
mentor's loop), so a real (non-constant) field is smoothed for the full 64
passes before the loop gives up (see :func:`_mentor_blur`).

Obstacle coefficient (``obs_coff``)
-----------------------------------
The mentor's ``calc_diffusion_dist`` has an ``enable_obs_coff`` toggle.  With
it ON, tiles whose direction from the user points at a registered obstacle
(which includes the room BOUNDARY in pyrdw's own scenes) get attenuated by
``((1 + cos)/2)^(HUMAN_STEP/obs_d)`` — a behavioural "users avoid walking into
walls" term.  It suppresses the probability mass towards a wall by up to
~2000x, i.e. it cancels exactly the wall-approach signal that
:meth:`R2MPEField.wall_pressure` is built to read.  This port therefore uses
the mentor's own OFF variant (``obs_coff == 1``), which in an obstacle-free
room is also the mathematically clean choice.  The parity check
``_r2mpe_parity.py`` verifies against the pyrdw original with
``enable_obs_coff=False``.

Why a port instead of importing pyrdw
-------------------------------------
The E1 pipeline lives in this repository and must stay self-contained;
``pyrdw.Scene`` needs its segmentation/tiling pipeline and a ~1 h
precomputation pass.  The field above is the entire computation for an empty
room, so it is ported as a closed form and verified numerically against the
pyrdw original by ``_r2mpe_parity.py`` (same room, same poses, per-cell
comparison on the mentor's own tiling).

Units: everything here is in METRES.  pyrdw works in scene units (100 = 1 m,
human_step = 120 units = 1.2 m); the port converts at the interface.

Run ``python prediction/r2mpe_model.py`` for the self-check suite.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from shapely.geometry import Polygon

# --- mentor constants (pyrdw/pyrdw/base.py, pyrdw/common.py, scene.py) ------
FLAT_SIG: float = 0.1        # flat_weight decay strength (scene.py)
HUMAN_STEP: float = 1.2      # metres; pyrdw "human_step": 120 scene units
KERNEL_A: float = 4.5        # heading concentration
KERNEL_B: float = 0.5        # distance decay
INV_2PI: float = 1.0 / (2.0 * math.pi)

#: 5x5 Gaussian, pyrdw/lib/image.py::gaussian_blur_kernel5x5 (sums to 159).
GAUSSIAN_5X5 = np.array(
    [[2, 4, 5, 4, 2],
     [4, 9, 12, 9, 4],
     [5, 12, 15, 12, 5],
     [4, 9, 12, 9, 4],
     [2, 4, 5, 4, 2]],
    dtype=float,
) / 159.0


SOBEL_X = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=float)
SOBEL_Y = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=float)


def _l1_gradient(img: np.ndarray) -> np.ndarray:
    """Per-cell Sobel L1 gradient magnitude (mentor's ``_calc_img_grad_l1_core``)."""
    h, w = img.shape
    padded = np.zeros((h + 2, w + 2), dtype=float)
    padded[1:h + 1, 1:w + 1] = img
    dx = np.zeros_like(img)
    dy = np.zeros_like(img)
    for ki in range(3):
        for kj in range(3):
            win = padded[ki:ki + h, kj:kj + w]
            dx += SOBEL_X[ki, kj] * win
            dy += SOBEL_Y[ki, kj] * win
    return np.abs(dx) + np.abs(dy)


def _mentor_blur(field: np.ndarray, max_iterations: int = 64,
                 grad_diff: float = 0.1) -> np.ndarray:
    """Vectorised port of ``pyrdw/lib/image.py::_blur_image_core``.

    Iterative 5x5 Gaussian smoothing with zero padding: every pass re-feeds
    the smoothed field (the mentor copies ``itera_data`` back into the padding
    buffer at the end of each iteration), and cells whose CURRENT value is
    exactly 0 are pinned to 0 (``center == 0.0`` branch).  The stop condition
    reproduces the mentor's code verbatim — including its inverted
    ``all_smooth`` book-keeping (a cell whose 5x5 window equals its centre
    sets ``all_smooth = False``): the loop stops when NO non-pinned cell has
    a uniform window AND the per-cell change in the Sobel L1 gradient is
    < ``grad_diff``, at most ``max_iterations`` passes.  Verified numerically
    against ``img.blur_image`` on the mentor's own flat_weight input.
    """
    h, w = field.shape
    img = np.zeros_like(field, dtype=float)   # itera_data starts as zeros
    src = np.array(field, dtype=float)        # padding buffer starts with field
    for _ in range(max_iterations):
        last_grad = _l1_gradient(img)         # on the PREVIOUS iterate (zeros first)
        padded = np.zeros((h + 4, w + 4), dtype=float)
        padded[2:h + 2, 2:w + 2] = src
        out = np.zeros_like(img)
        for di in range(5):
            for dj in range(5):
                out += GAUSSIAN_5X5[di, dj] * padded[di:di + h, dj:dj + w]
        out[src == 0.0] = 0.0
        # all_smooth (mentor's inverted semantics): a cell whose 5x5 window
        # equals its centre sets ``all_smooth = False``.  Pinned cells
        # (centre == 0) skip the check.
        uniform = np.zeros_like(img, dtype=bool)
        for di in range(5):
            for dj in range(5):
                eq = padded[di:di + h, dj:dj + w] == src
                uniform = eq if di == 0 and dj == 0 else (uniform & eq)
        uniform &= src != 0.0
        all_smooth = not bool(uniform.any())
        grad_delta = float((_l1_gradient(out) - last_grad).sum())
        img = out
        if all_smooth and abs(grad_delta / (h * w)) < grad_diff:
            break
        src = img
    return img


def distance_to_walls(points: np.ndarray, bounds) -> np.ndarray:
    """Euclidean distance from each point to the room perimeter.

    For an interior point of an axis-aligned rectangle the nearest boundary
    point lies on the nearest edge, so the distance is the minimum of the
    four edge distances (a corner point is on both adjacent edges and is
    never closer than the nearer edge).
    """
    minx, miny, maxx, maxy = bounds
    return np.minimum(
        np.minimum(points[:, 0] - minx, maxx - points[:, 0]),
        np.minimum(points[:, 1] - miny, maxy - points[:, 1]),
    )


@dataclass
class R2MPEConfig:
    """Port parameters (defaults = mentor's values; see module docstring)."""
    spacing: float = 0.1          # grid cell size (metres)
    human_step: float = HUMAN_STEP
    flat_sig: float = FLAT_SIG


class R2MPEField:
    """Predicted-occupancy field U(v | pos, fwd) over a rectangular room."""

    def __init__(self, room: Polygon, cfg: R2MPEConfig = None):
        self.room = room
        self.cfg = cfg or R2MPEConfig()
        minx, miny, maxx, maxy = room.bounds
        self.bounds = (minx, miny, maxx, maxy)
        nx = max(1, int(math.ceil((maxx - minx) / self.cfg.spacing)))
        ny = max(1, int(math.ceil((maxy - miny) / self.cfg.spacing)))
        xs = minx + (np.arange(nx) + 0.5) * (maxx - minx) / nx
        ys = miny + (np.arange(ny) + 0.5) * (maxy - miny) / ny
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        self.grid = np.stack([gx.ravel(), gy.ravel()], axis=1)   # (nx*ny, 2)
        self.shape = (nx, ny)

        inside = ((self.grid[:, 0] > minx) & (self.grid[:, 0] < maxx)
                  & (self.grid[:, 1] > miny) & (self.grid[:, 1] < maxy))
        d = distance_to_walls(self.grid, self.bounds)
        flat = np.where(inside,
                        np.exp(-self.cfg.flat_sig / np.maximum(d, 1e-9) ** 2),
                        0.0).reshape(self.shape)
        # Mentor tiling semantics: a tile whose rectangle is crossed by a
        # scene boundary segment gets type = 0 (pyrdw/space/grid.py
        # intersection_scene) and flat_weight = 0 exactly (scene.py
        # calc_r2mpe_precomputation else-branch) — i.e. the OUTER RING of the
        # grid (centres within half a cell of the wall).  The exact zeros are
        # pinned through the blur, which shapes the near-wall decay.
        flat[0, :] = 0.0
        flat[-1, :] = 0.0
        flat[:, 0] = 0.0
        flat[:, -1] = 0.0
        self.flat_weight = _mentor_blur(flat).ravel()

    # ------------------------------------------------------------------
    def _near_mask(self, band: float) -> np.ndarray:
        """Boolean mask of grid cells within *band* metres of the perimeter."""
        mask = getattr(self, "_near_cache", {})
        if band not in mask:
            mask[band] = distance_to_walls(self.grid, self.bounds) <= band
            self._near_cache = mask
        return mask[band]

    # ------------------------------------------------------------------
    def occupancy(self, pos: np.ndarray, fwd: np.ndarray) -> np.ndarray:
        """U over the grid for one user at *pos* heading along *fwd*.

        Faithful port of ``Scene.calc_diffusion_dist`` with
        ``enable_obs_coff`` skipped (empty room -> obs_coff == 1).
        """
        pos = np.asarray(pos, dtype=float)
        fwd = np.asarray(fwd, dtype=float)
        fn = float(np.linalg.norm(fwd))
        if fn < 1e-12:
            return np.zeros(len(self.grid))
        f = fwd / fn
        vec = self.grid - pos[None, :]                     # (N, 2)
        d = np.linalg.norm(vec, axis=1)
        cosang = np.clip(
            np.where(d > 1e-12, (vec @ f) / np.maximum(d, 1e-12), 1.0),
            -1.0, 1.0)
        theta = np.arccos(cosang)
        kernel = np.exp(-KERNEL_A * (theta / math.pi) ** 2
                        - KERNEL_B * (d / self.cfg.human_step) ** 2) * INV_2PI
        return kernel * self.flat_weight

    # ------------------------------------------------------------------
    def wall_pressure(self, pos: np.ndarray, fwd: np.ndarray,
                      band: float = 1.0, rollout: float = 0.0,
                      speed: float = 1.0) -> float:
        """Fraction of U's mass within *band* metres of the room perimeter.

        The field is anchored at the constant-velocity extrapolated position
        ``pos + speed * rollout * fwd_hat`` (rollout=0 -> current position),
        which extends the mentor's ~1-2 s spatial horizon towards the 2-3 s
        lead window the wall-reset probe identified.
        """
        pos = np.asarray(pos, dtype=float)
        fwd = np.asarray(fwd, dtype=float)
        fn = float(np.linalg.norm(fwd))
        if fn < 1e-12:
            return 0.0
        anchor = pos + speed * max(0.0, float(rollout)) * (fwd / fn)
        u = self.occupancy(anchor, fwd)
        total = float(u.sum())
        if total <= 1e-30:
            return 0.0
        near = self._near_mask(float(band))
        return float(u[near].sum()) / total

    # ------------------------------------------------------------------
    def wall_distance_of(self, pos: np.ndarray) -> float:
        """Distance from *pos* to the room perimeter (diagnostics)."""
        return float(distance_to_walls(np.asarray(pos, dtype=float).reshape(1, 2),
                                       self.bounds)[0])


def _self_check():
    """Numerical sanity checks; run ``python prediction/r2mpe_model.py``."""
    room = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)])
    f = R2MPEField(room)
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        status = "PASS" if cond else "FAIL"
        if not cond:
            ok = False
        print(f"  [{status}] {name} {detail}")

    # 1. flat_weight matches the mentor's wall-decay up to blur tolerance.
    d = distance_to_walls(f.grid, f.bounds)
    ana = np.exp(-FLAT_SIG / np.maximum(d, 1e-9) ** 2).reshape(f.shape)
    ana[0, :] = 0.0
    ana[-1, :] = 0.0
    ana[:, 0] = 0.0
    ana[:, -1] = 0.0
    ana = _mentor_blur(ana).ravel()
    check("flat_weight == blur(exp(-flat_sig/D^2))",
          np.allclose(f.flat_weight, ana, atol=1e-12))

    # 2. centre of a 20 m room, pointing +x: pressure ~ 0 (walls 10 m away).
    p0 = f.wall_pressure(np.array([10.0, 10.0]), np.array([1.0, 0.0]),
                         band=1.0, rollout=0.0)
    check("centre user -> pressure ~ 0", p0 < 0.01, f"(p={p0:.5f})")

    # 3. 1 m from the wall, pointing at it: pressure must dominate.
    p1 = f.wall_pressure(np.array([10.0, 1.0]), np.array([0.0, -1.0]),
                         band=1.0, rollout=0.0)
    check("wall-bound user -> pressure high", p1 > 0.5, f"(p={p1:.5f})")

    # 4. same spot, walking PARALLEL to the wall: pressure must be clearly
    #    lower than heading INTO it (the field is directional).
    p2 = f.wall_pressure(np.array([10.0, 1.0]), np.array([1.0, 0.0]),
                         band=1.0, rollout=0.0)
    check("heading into wall >> walking parallel", p1 > 2.0 * p2,
          f"({p1:.3f} vs {p2:.3f})")

    # 5. rollout must see the wall earlier: 1.5 m from wall, heading at it,
    #    rollout 1 s @ 1 m/s anchors the field 0.5 m from the wall.
    p3a = f.wall_pressure(np.array([10.0, 1.5]), np.array([0.0, -1.0]),
                          band=1.0, rollout=0.0)
    p3b = f.wall_pressure(np.array([10.0, 1.5]), np.array([0.0, -1.0]),
                          band=1.0, rollout=1.0)
    check("rollout raises pressure before the wall",
          p3b > p3a, f"({p3a:.3f} -> {p3b:.3f})")

    # 6. rotation equivariance: pressure is fwd-relative.
    p4a = f.wall_pressure(np.array([2.0, 10.0]), np.array([-1.0, 0.0]), band=1.0)
    p4b = f.wall_pressure(np.array([18.0, 10.0]), np.array([1.0, 0.0]), band=1.0)
    check("mirror symmetry of the pressure field",
          abs(p4a - p4b) < 1e-6, f"({p4a:.5f} vs {p4b:.5f})")

    # 7. occupancy normalisation sanity: peak is at the anchor, in front.
    u = f.occupancy(np.array([10.0, 10.0]), np.array([1.0, 0.0]))
    k = np.argmax(u)
    check("occupancy peaks near the anchor", np.linalg.norm(f.grid[k] - [10.0, 10.0]) < 0.3)

    print("=" * 60)
    print("R2MPE self-check:", "ALL PASSED" if ok else "FAILURES PRESENT")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_check() else 1)

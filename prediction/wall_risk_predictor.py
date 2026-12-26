"""Wall-risk predictor for pre-collision steering gain (Mechanism B, M2).

One predictor per room, any number of users (N comes from the input arrays,
so the same object serves 2, 3, or 10 users unchanged).  Inputs follow the
convention of envs/user_kinematics.py: physical position (N, 2) in metres,
heading (N,) in radians with 0 = +x and CCW positive.

Outputs per user (see :class:`WallRisk`):

  danger        in [0, 1] — 0 = no wall risk, 1 = about to cross the perimeter
  ttw           seconds until the straight path hits the perimeter
  safe_heading  radians — a heading that maximises time-to-wall

Two danger estimators behind one interface (``mode=``):

  "constvel" (default) — closed-form constant-velocity time-to-wall via a
      vectorised ray-rectangle intersection.  Danger ramps linearly from 0
      at ``horizon`` seconds before impact to 1 at impact.  Fast, exact,
      interpretable; the baseline variant.

  "r2mpe" — danger = R2MPE wall_pressure at the constant-velocity rollout
      anchor (parity-checked field from prediction/r2mpe_model.py).  Reuses
      Mechanism A's predictor as the danger estimator; costs a grid
      evaluation per call.

The safe heading is the same in both modes: among ``ns`` sampled directions
(default 36, one every 10 deg) pick the largest time-to-wall, tie-broken by
the smallest turn from the current heading.  The tie-break keeps the choice
deterministic in symmetric rooms (corner maxima are always mirrored) and
picks the cheaper turn to execute.  Near a wall the max-ttw direction points
at the far corner(s), which is also where an RDW controller can hold the
user longest.

Context (wall_reset_probe.py): 79% of wall resets at E1 conditions are
head-on/oblique walks, 44% controller-driven, and the intervention window
is the 2-3 s before impact — hence ``horizon`` defaults to 3 s.

Run ``python prediction/wall_risk_predictor.py`` for the self-check suite.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from prediction.r2mpe_model import R2MPEField

#: User's straight path is parallel to a wall plane when the direction
#: component is this small (treat as never hitting that pair of walls).
PARALLEL_EPS: float = 1e-12


def _wrap_angle(d: np.ndarray) -> np.ndarray:
    """Shortest angular difference into (-pi, pi]."""
    return (d + math.pi) % (2.0 * math.pi) - math.pi


def _ttw_fwd(positions: np.ndarray, fwd: np.ndarray,
             bounds, speed: float) -> np.ndarray:
    """Time-to-wall (s) for arbitrary position/direction broadcasting.

    ``positions`` (..., 2) and ``fwd`` (..., 2) broadcast together; returns
    the same broadcast shape.  Ray-rectangle intersection: for each axis the
    candidate t is the distance to the wall plane the direction points at,
    ``inf`` when the direction is parallel to that axis.  A user exactly on
    the wall heading out gets t = 0 (danger = 1); an outside point heading
    further out gets ``inf`` (no imminent impact, the reset system owns it).
    """
    minx, miny, maxx, maxy = bounds
    px, py = positions[..., 0], positions[..., 1]
    dx, dy = fwd[..., 0], fwd[..., 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(dx < -PARALLEL_EPS, (minx - px) / dx,
             np.where(dx > PARALLEL_EPS, (maxx - px) / dx, np.inf))
        ty = np.where(dy < -PARALLEL_EPS, (miny - py) / dy,
             np.where(dy > PARALLEL_EPS, (maxy - py) / dy, np.inf))
        t = np.minimum(tx, ty)
    return np.where(t >= 0.0, t, np.inf) / speed


def time_to_wall(positions: np.ndarray, headings: np.ndarray,
                 bounds, speed: float = 1.0) -> np.ndarray:
    """Seconds until each user's straight path crosses the perimeter.

    ``positions`` (..., 2) metres, ``headings`` (...) radians.
    """
    positions = np.asarray(positions, dtype=float)
    headings = np.asarray(headings, dtype=float)
    fwd = np.stack([np.cos(headings), np.sin(headings)], axis=-1)
    return _ttw_fwd(positions, fwd, bounds, speed)


@dataclass
class WallRisk:
    """Per-user wall-risk prediction."""

    danger: np.ndarray       # (N,) in [0, 1]
    ttw: np.ndarray          # (N,) seconds to perimeter along current heading
    safe_heading: np.ndarray  # (N,) radians, max-ttw direction


class WallRiskPredictor:
    """Predicts, per user, imminent wall collision and a safe heading.

    Parameters
    ----------
    room: shapely Polygon
        Walkable room (axis-aligned rectangle for the closed-form ray cast;
        E1 is obstacle-free — obstacles would need segment ray casting).
    mode: str
        "constvel" (default) or "r2mpe" — see module docstring.
    speed: float
        User walk speed (m/s) for the time-to-wall conversion.
    horizon: float
        Seconds before impact at which danger starts rising (0 at
        ``horizon``, 1 at impact).
    ns: int
        Sampled directions for the safe heading (every 360/ns degrees).
    tie_tol: float
        Seconds within the max ttw still counted as a tie (symmetric rooms
        give mirrored corner maxima; the tie-break then picks the smallest
        turn from the current heading).
    band, rollout, spacing:
        Passed to :meth:`R2MPEField.wall_pressure` in "r2mpe" mode.
    """

    def __init__(self, room, mode: str = "constvel", speed: float = 1.0,
                 horizon: float = 3.0, ns: int = 36, tie_tol: float = 0.05,
                 band: float = 1.0, rollout: float = 0.0,
                 spacing: float = 0.1):
        if mode not in ("constvel", "r2mpe"):
            raise ValueError(f"unknown mode {mode!r}")
        self.room = room
        self.bounds = tuple(float(v) for v in room.bounds)
        self.mode = mode
        self.speed = float(speed)
        self.horizon = float(horizon)
        self.ns = int(ns)
        self.tie_tol = float(tie_tol)
        self.band = float(band)
        self.rollout = float(rollout)
        self.spacing = float(spacing)
        self._thetas = np.linspace(0.0, 2.0 * math.pi, self.ns, endpoint=False)
        self._fwd_grid = np.stack([np.cos(self._thetas),
                                   np.sin(self._thetas)], axis=1)  # (ns, 2)
        self._field: R2MPEField | None = None
        if mode == "r2mpe":
            self._field = R2MPEField(room)

    # ------------------------------------------------------------------
    def predict(self, positions: np.ndarray, headings: np.ndarray) -> WallRisk:
        """Danger, time-to-wall and safe heading for every user."""
        positions = np.asarray(positions, dtype=float).reshape(-1, 2)
        headings = np.asarray(headings, dtype=float).reshape(-1)
        if len(positions) != len(headings):
            raise ValueError(
                f"{len(positions)} positions but {len(headings)} headings")
        ttw = time_to_wall(positions, headings, self.bounds, self.speed)
        if self.mode == "constvel":
            danger = np.clip(1.0 - ttw / self.horizon, 0.0, 1.0)
        else:  # "r2mpe"
            danger = np.array([
                self._field.wall_pressure(p, f, band=self.band,
                                          rollout=self.rollout,
                                          speed=self.speed)
                for p, f in zip(positions, _fwd_of(headings))
            ], dtype=float)
        safe = self._safe_heading(positions, headings)
        return WallRisk(danger=danger, ttw=ttw, safe_heading=safe)

    # ------------------------------------------------------------------
    def _safe_heading(self, positions: np.ndarray,
                      headings: np.ndarray) -> np.ndarray:
        """Sampled direction with max time-to-wall, tie-broken by turn size."""
        # ttw for every (user, direction) pair: (N, ns)
        ttw = _ttw_fwd(positions[:, None, :], self._fwd_grid[None, :, :],
                       self.bounds, self.speed)
        best = ttw.max(axis=1, keepdims=True)
        cand = ttw >= best - self.tie_tol
        # Angular distance from each candidate to the current heading,
        # rounded so float noise (mirrored corners differ by ~1e-16) cannot
        # decide an exact tie: a true tie keeps the lowest grid angle.
        d_ang = np.abs(_wrap_angle(self._thetas[None, :] - headings[:, None]))
        d_ang = np.where(cand, np.round(d_ang, 9), np.inf)
        return self._thetas[d_ang.argmin(axis=1)]


def _fwd_of(headings: np.ndarray) -> np.ndarray:
    """Unit forward vectors for headings (N,)."""
    return np.stack([np.cos(headings), np.sin(headings)], axis=1)


# ---------------------------------------------------------------------------
# Self-check suite
# ---------------------------------------------------------------------------

def _self_check() -> bool:
    """Numerical sanity checks; run ``python prediction/wall_risk_predictor.py``."""
    from shapely.geometry import Polygon

    room = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)])
    pred = WallRiskPredictor(room)  # constvel, horizon 3 s, speed 1 m/s
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        status = "PASS" if cond else "FAIL"
        if not cond:
            ok = False
        print(f"  [{status}] {name} {detail}")

    # 1. Exact time-to-wall values (closed form).
    ttw = time_to_wall(np.array([[10.0, 1.0], [10.0, 10.0]]),
                       np.array([-math.pi / 2, 0.0]), room.bounds)
    check("ttw(10,1)->down == 1 s", abs(ttw[0] - 1.0) < 1e-9, f"({ttw[0]:.6f})")
    check("ttw(10,10)->right == 10 s", abs(ttw[1] - 10.0) < 1e-9, f"({ttw[1]:.6f})")

    # 2. Head-on danger high, parallel danger ~ 0.
    r_head = pred.predict([[10.0, 1.0]], [-math.pi / 2])
    r_par = pred.predict([[10.0, 1.0]], [0.0])
    check("head-on danger > 0.6", float(r_head.danger[0]) > 0.6,
          f"(danger={r_head.danger[0]:.3f})")
    check("parallel danger < 0.1", float(r_par.danger[0]) < 0.1,
          f"(danger={r_par.danger[0]:.3f})")

    # 3. Room centre: no direction is dangerous within the horizon.
    for h in (0.0, math.pi / 2, math.pi, 1.3):
        r = pred.predict([[10.0, 10.0]], [h])
        check(f"centre danger == 0 (h={h:.2f})", float(r.danger[0]) == 0.0,
              f"(danger={r.danger[0]:.3f})")

    # 4. Monotonicity: approaching the wall head-on raises danger.
    ds = [2.8, 2.0, 1.2, 0.4]
    dang = [float(pred.predict([[10.0, d]], [-math.pi / 2]).danger[0])
            for d in ds]
    check("danger strictly increasing towards wall",
          all(b > a + 1e-12 for a, b in zip(dang, dang[1:])),
          f"({dang})")

    # 5. Mirror symmetry (left/right and top/bottom).
    r_a = pred.predict([[4.0, 10.0]], [math.pi])
    r_b = pred.predict([[16.0, 10.0]], [0.0])
    r_c = pred.predict([[10.0, 4.0]], [-math.pi / 2])
    r_d = pred.predict([[10.0, 16.0]], [math.pi / 2])
    # Left/right mirror: dangers equal; the two safe headings are mirror
    # images about the vertical axis (sum == pi for horizontal mirrors).
    check("left/right mirror: dangers equal",
          abs(r_a.danger[0] - r_b.danger[0]) < 1e-12,
          f"({r_a.danger[0]:.3f} vs {r_b.danger[0]:.3f})")
    check("left/right mirror: safe headings mirrored",
          abs(float(_wrap_angle(np.array(r_a.safe_heading[0] + r_b.safe_heading[0]
                                         - math.pi)))) < 1e-9,
          f"({math.degrees(r_a.safe_heading[0]):.1f} + "
          f"{math.degrees(r_b.safe_heading[0]):.1f} = 180 deg)")
    check("top/bottom mirror equal",
          abs(r_c.danger[0] - r_d.danger[0]) < 1e-12,
          f"({r_c.danger[0]:.3f} vs {r_d.danger[0]:.3f})")

    # 6. Safe heading points away from the wall (upward component) and is
    #    near the max time-to-wall (corner shot ~21.5 s).
    r_safe = pred.predict([[10.0, 1.0]], [-math.pi / 2])
    safe_up = math.sin(float(r_safe.safe_heading[0]))
    ttw_at_safe = time_to_wall(np.array([[10.0, 1.0]]),
                               r_safe.safe_heading[:1], room.bounds)[0]
    check("safe heading has strong upward component", safe_up > 0.7,
          f"(sin={safe_up:.3f}, heading={math.degrees(r_safe.safe_heading[0]):.1f} deg)")
    check("safe heading is near-max ttw", ttw_at_safe > 20.0,
          f"(ttw={ttw_at_safe:.2f} s)")

    # 7. Danger is always in [0, 1] on a sweep of poses.
    poses = np.array([[10.0, y] for y in np.arange(0.3, 20.0, 0.7)])
    heads = np.full(len(poses), -math.pi / 2)
    r = pred.predict(poses, heads)
    check("danger bounded in [0,1]", bool(np.all((r.danger >= 0) & (r.danger <= 1))))

    # 8. N-compatibility: batch of 2 == each user predicted alone.
    r2 = pred.predict([[4.0, 10.0], [10.0, 1.0]], [math.pi, -math.pi / 2])
    a = pred.predict([[4.0, 10.0]], [math.pi])
    b = pred.predict([[10.0, 1.0]], [-math.pi / 2])
    check("batch(2) == solo predictions",
          np.allclose(r2.danger, np.concatenate([a.danger, b.danger])) and
          np.allclose(r2.safe_heading, np.concatenate([a.safe_heading, b.safe_heading])))

    # 9. r2mpe mode: same qualitative behaviour, danger from wall_pressure.
    p2 = WallRiskPredictor(room, mode="r2mpe")
    r2_head = p2.predict([[10.0, 1.0]], [-math.pi / 2])
    r2_ctr = p2.predict([[10.0, 10.0]], [0.0])
    check("r2mpe: head-on danger > 0.5", float(r2_head.danger[0]) > 0.5,
          f"(danger={r2_head.danger[0]:.3f})")
    check("r2mpe: centre danger ~ 0", float(r2_ctr.danger[0]) < 0.05,
          f"(danger={r2_ctr.danger[0]:.5f})")
    check("r2mpe: safe heading matches constvel",
          np.allclose(r2_head.safe_heading, r_head.safe_heading, atol=1e-9))

    print("=" * 60)
    print("Wall-risk self-check:", "ALL PASSED" if ok else "FAILURES PRESENT")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_check() else 1)

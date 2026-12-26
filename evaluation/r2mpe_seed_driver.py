"""R2MPE-informed seed offsets — mechanism A v2 (OSP's own lever).

Why this exists
---------------
Mechanism A v1 (``r2mpe_policy_driver.py``) moved power-diagram WEIGHTS with
the sites pinned: zero-sum area rebalancing that ended in shutter explosion
(judged negative 2026-11-11 / 11-16, frozen).  OSP's own lever is different
(Section 3.3 of Jeon et al. 2022): it moves the SEEDS —

    seed_i = position_i + offset_i,  |offset_i| bounded by the hard
    inter-user constraint qt = (Qm - zeta)/2 - eps

— with Voronoi cells and a re-partition every step.  Moving a seed
translates its whole cell, so the cell CENTROID (the RD controller's
steering target) follows the seed, instead of one cell ballooning at the
neighbours' expense.

This driver feeds that lever with the R2MPE reachable-region field:

    P_i      = predicted-occupancy mass of user i within ``band`` metres of
               the perimeter (the same wall-pressure signal as v1, incl.
               constvel rollout);
    offset_i = beta * P_i * away_i,  away_i = unit vector from the nearest
               wall point back toward the user (into the interior).

A wall-bound user gets their seed pulled into the room -> their cell and
centroid shift inward -> the controller steers them away from the wall.
An interior user has P ~ 0 and keeps plain Voronoi.  Magnitudes are clipped
to ``max_offset`` (the paper's +-2 m action scale) and then the same two
guards every offset driver uses (containment + inter-user qt) are applied.

Known simplification (v2 stage 1): the retreat direction is the nearest
wall, not the approach direction — the near-band mass centroid is a poor
direction signal because the field is truncated by the wall (flat_weight
kills mass at the perimeter, so the centroid barely moves).  A
travel-aware direction is a candidate refinement if the lever shows signal.

Run ``python -m evaluation.r2mpe_seed_driver`` for the self-check suite.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
from shapely.geometry import Polygon

from evaluation.offset_constraint import (
    apply_containment_guard,
    apply_inter_user_constraint,
)
from prediction.r2mpe_model import R2MPEField

#: E1 walk speed — the R2MPE rollout extrapolates at this speed.
WALK_SPEED: float = 1.0


def _nearest_wall_unit(pos: np.ndarray, bounds) -> np.ndarray:
    """Unit vector from *pos* toward the nearest room edge."""
    minx, miny, maxx, maxy = bounds
    x, y = float(pos[0]), float(pos[1])
    dists = np.array([x - minx, maxx - x, y - miny, maxy - y], dtype=float)
    toward = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
    return toward[int(np.argmin(dists))]


class R2MPESeedDriver:
    """Produces OSP-style seed offsets from the R2MPE wall-pressure field.

    Same ``reset`` / ``get_offsets`` interface as
    :class:`~evaluation.heuristic_policy_driver.HeuristicPolicyDriver`, so the
    partitioner, shutters, controllers, reset executors and metrics are
    untouched.  Deterministic (no RNG) — per-run seeds are unaffected and
    cross-file pairing stays valid.
    """

    def __init__(
        self,
        num_users: int,
        beta: float = 1.0,
        max_offset: float = 2.0,
        band: float = 1.0,
        rollout: float = 0.0,
        speed: float = WALK_SPEED,
    ):
        self.num_users = int(num_users)
        self.beta = float(beta)        # offset magnitude per unit pressure
        self.max_offset = float(max_offset)  # m, the paper's action scale
        self.band = float(band)        # m: perimeter band for P_i
        self.rollout = float(rollout)  # s: constvel extrapolation
        self.speed = float(speed)
        self._fields: Dict[tuple, R2MPEField] = {}

    # ------------------------------------------------------------------
    def _field_for(self, room: Polygon) -> R2MPEField:
        key = tuple(round(v, 6) for v in room.bounds)
        field = self._fields.get(key)
        if field is None:
            field = R2MPEField(room)
            self._fields[key] = field
        return field

    # ------------------------------------------------------------------
    def reset(self, users, phy, vir, subspaces, centroids) -> None:
        """Nothing to do; the field is stationary and cached per room."""
        self._field_for(phy.room_poly)

    # ------------------------------------------------------------------
    def get_offsets(self, users, phy, vir, subspaces, centroids) -> np.ndarray:
        """Return (num_users, 2) seed offsets in metres."""
        # NOTE: use room_poly, NOT walkable_area — the latter is re-cut by
        # the shutters every re-partition, so its bounds change and the
        # field would be rebuilt from a different fragment every step
        # (memory explosion at cadence-1 re-partitioning, wrong wall
        # distances).
        field = self._field_for(phy.room_poly)
        offsets = np.zeros((self.num_users, 2), dtype=float)
        for i, user in enumerate(users.values()):
            heading = float(user.phy_heading)
            fwd = np.array([math.cos(heading), math.sin(heading)])
            pos = np.asarray(user.phy_pos, dtype=float)
            p = field.wall_pressure(pos, fwd, band=self.band,
                                    rollout=self.rollout, speed=self.speed)
            if p > 1e-9:
                away = -_nearest_wall_unit(pos, field.bounds)
                mag = min(self.beta * p, self.max_offset)
                offsets[i] = away * mag
        # Same two guards as every other offset driver: keep each user
        # inside their own cell, then respect the inter-user separation.
        offsets = apply_containment_guard(offsets, users, self.num_users)
        return apply_inter_user_constraint(offsets, users, self.num_users)


# Self-check suite
# ---------------------------------------------------------------------------

def _self_check() -> bool:
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        status = "PASS" if cond else "FAIL"
        if not cond:
            ok = False
        print(f"  [{status}] {name} {detail}")

    from envs.physical_space import PhysicalSpace
    from envs.user_kinematics import UserAgent

    phy = PhysicalSpace(width=20.0, height=20.0)

    def user_at(name, x, y, heading):
        return UserAgent(name, (x, y), heading, (50.0, 50.0), 0.0)

    def offsets(users, beta=1.0, max_off=2.0, rollout=0.0):
        d = R2MPESeedDriver(len(users), beta=beta, max_offset=max_off,
                            rollout=rollout)
        d.reset(users, phy, None, None, None)
        return d.get_offsets(users, phy, None, None, None)

    # 1. Interior user: pressure ~ 0 -> plain Voronoi (zero offset).
    u1 = {"u0": user_at("u0", 10.0, 10.0, 0.0)}
    o1 = offsets(u1)
    check("interior user -> zero offset",
          float(np.linalg.norm(o1[0])) < 1e-3, f"(|o|={np.linalg.norm(o1[0]):.2e})")

    # 2. Wall-bound user heading AT the bottom wall: seed retreats inward
    #    (offset_y > 0), with a substantial magnitude (P > 0.5).
    u2 = {"u0": user_at("u0", 10.0, 1.0, -math.pi / 2)}
    o2 = offsets(u2)
    check("wall-bound heading at wall -> inward offset",
          o2[0, 1] > 0.3, f"(o={o2[0]})")

    # 3. Same spot, walking PARALLEL to the wall: still inward (away from
    #    the wall) but clearly smaller than heading into it.
    u3 = {"u0": user_at("u0", 10.0, 1.0, 0.0)}
    o3 = offsets(u3)
    check("parallel walk -> smaller inward offset",
          o3[0, 1] > 0.0 and o3[0, 1] < 0.5 * o2[0, 1],
          f"(o={o3[0]} vs into-wall {o2[0]})")

    # 4. Mirror symmetry across x=10 (heading mirrored): x flips, y equal.
    um_a = {"u0": user_at("u0", 2.0, 10.0, 0.3)}
    um_b = {"u0": user_at("u0", 18.0, 10.0, math.pi - 0.3)}
    oa = offsets(um_a)
    ob = offsets(um_b)
    check("mirror symmetry (x flips, y kept)",
          abs(oa[0, 0] + ob[0, 0]) < 1e-9 and abs(oa[0, 1] - ob[0, 1]) < 1e-9,
          f"(a={oa[0]}, b={ob[0]})")

    # 5. beta=0 disables the mechanism everywhere.
    oz = offsets(u2, beta=0.0)
    check("beta=0 -> zero offsets", float(np.linalg.norm(oz[0])) < 1e-9)

    # 6. Magnitude bound: |offset| <= max_offset before the guards.
    check("max_offset bound", float(np.linalg.norm(o2[0])) <= 2.0 + 1e-9,
          f"(|o|={np.linalg.norm(o2[0]):.3f})")

    # 7. Guards preserve the containment invariant for a close pair
    #    (|d_i| + |d_j| <= |p_i - p_j| after the Jacobi sweeps, n=2 exact).
    pair = {"u0": user_at("u0", 10.0, 1.0, -math.pi / 2),
            "u1": user_at("u1", 10.9, 1.1, math.pi / 2)}
    op = offsets(pair, max_off=2.0)
    d01 = float(np.linalg.norm(pair["u0"].phy_pos - pair["u1"].phy_pos))
    guard_ok = (np.linalg.norm(op[0]) + np.linalg.norm(op[1])
                <= d01 + 1e-9)
    check("containment + qt guards keep the pair safe", guard_ok,
          f"(d01={d01:.3f}, |o|={np.linalg.norm(op[0]):.3f}+"
          f"{np.linalg.norm(op[1]):.3f})")

    # 8. Determinism.
    check("deterministic", np.array_equal(offsets(pair), offsets(pair)))

    # 9. rollout sees the wall earlier: 3 m from the wall heading at it,
    #    the offset magnitude must grow with a 1 s constvel extrapolation.
    u9a = {"u0": user_at("u0", 10.0, 3.0, -math.pi / 2)}
    o9a = offsets(u9a, rollout=0.0)
    o9b = offsets(u9a, rollout=1.0)
    check("rollout raises the retreat magnitude",
          float(np.linalg.norm(o9b[0])) > float(np.linalg.norm(o9a[0])),
          f"(0s {np.linalg.norm(o9a[0]):.3f} -> 1s {np.linalg.norm(o9b[0]):.3f})")

    print("R2MPE-seed-driver self-check:",
          "ALL PASSED" if ok else "FAILURES PRESENT")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_check() else 1)

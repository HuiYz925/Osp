"""APF-SC: Artificial Potential Field with Scaling.

Based on Messinger et al. 2019, as cited in Jeon et al. 2022, Section 3.4.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box

from config.constants import (
    CURVATURE_GAIN_THRESHOLD,
    TRANS_GAIN_MIN,
    TRANS_GAIN_MAX,
    ROT_GAIN_MIN,
    ROT_GAIN_MAX,
    USER_RADIUS,
)
from envs.rd_controllers.base_controller import BaseRDController
from envs.user_kinematics import UserAgent, _angle_diff, _unit


class APFSCController(BaseRDController):
    """Artificial Potential Field with Scaling (APF-SC).

    Messinger et al. 2019 — all boundaries and shutters exert repulsive
    forces inversely proportional to distance.  The SC (scaling)
    mechanism adapts the field influence range based on the sub-space
    size, ensuring effective repulsion in both large and small spaces.

    Section 3.4 — shutter potential intensity matches boundary intensity.
    """

    def __init__(self, repulsion_range: float = 5.0, repulsion_strength: float = 3.0,
                 repulsion_weight: float = 0.5, fixed_range: bool = False,
                 prediction_lookahead: float = 0.0, prediction_mu: float = 0.0):
        """
        Parameters
        ----------
        repulsion_range: float
            Max distance (m) at which repulsive forces are active.
        repulsion_strength: float
            Base strength of the repulsive field.

        Additions for the prediction study (defaults reproduce Messinger 2019
        exactly, so the OSP reproduction is unaffected):
        repulsion_weight: float
            Blend weight of the repulsion against the forward direction
            (the original hard-codes 0.5).
        fixed_range: bool
            When True, use ``repulsion_range`` as an ABSOLUTE range instead of
            scaling it by sub-space size.  The scaling in the original makes
            the effective range shrink in small sub-spaces, whereas the lead
            distance a redirection needs is a physical constant.
        prediction_lookahead: float
            Distance (m) ahead of the user at which the repulsive field is
            evaluated a second time.  0 disables the predictive blend.
        prediction_mu: float
            Blend weight of the predicted-state repulsion, F-RDW style:
            ``F = mu * F(lookahead) + (1 - mu) * F(current)``.  0 reproduces
            Messinger 2019 exactly.
        """
        super().__init__(name="APF-SC")
        self.repulsion_range = repulsion_range
        self.repulsion_strength = repulsion_strength
        self.repulsion_weight = float(repulsion_weight)
        self.fixed_range = bool(fixed_range)
        self.prediction_lookahead = float(prediction_lookahead)
        self.prediction_mu = float(prediction_mu)

    # ------------------------------------------------------------------
    def _repulsion_at(self, point, subspace, shutter_edges, effective_range):
        """Repulsive force (and distance to the boundary) evaluated at *point*."""
        rep = np.zeros(2, dtype=np.float64)
        boundary = subspace.exterior
        dist_to_boundary = float(boundary.distance(point))
        if dist_to_boundary < effective_range:
            nearest_pt = boundary.interpolate(boundary.project(point))
            nx = float(point.x - nearest_pt.x)
            ny = float(point.y - nearest_pt.y)
            dist = max(math.hypot(nx, ny), 0.01)
            mag = self.repulsion_strength * (1.0 - dist / effective_range) ** 2
            rep[0] += (nx / dist) * mag
            rep[1] += (ny / dist) * mag
        for edge in shutter_edges:
            dist_to_edge = float(edge.distance(point))
            if dist_to_edge < effective_range:
                nearest_pt = edge.interpolate(edge.project(point))
                nx = float(point.x - nearest_pt.x)
                ny = float(point.y - nearest_pt.y)
                dist = max(math.hypot(nx, ny), 0.01)
                mag = self.repulsion_strength * (1.0 - dist / effective_range) ** 2
                rep[0] += (nx / dist) * mag
                rep[1] += (ny / dist) * mag
        return rep, dist_to_boundary

    # ------------------------------------------------------------------
    def compute_gains(
        self,
        user: UserAgent,
        subspace: Polygon,
        subspace_centroid: np.ndarray,
        shutter_edges: List[LineString] = None,
        **kwargs,
    ) -> Tuple[float, float, float]:
        """Compute APF-SC gains.

        Returns (curvature_radius, trans_gain, rot_gain).
        """
        if shutter_edges is None:
            shutter_edges = []

        user_pos = user.phy_pos
        user_fwd = user.phy_fwd
        user_point = user.phy_point

        # --- SC mechanism: adapt range to subspace size ---
        # Smaller subspace → shorter effective range
        subspace_area = float(subspace.area)
        scaling_factor = min(1.0, math.sqrt(subspace_area) / 5.0)
        effective_range = (self.repulsion_range if self.fixed_range
                           else self.repulsion_range * scaling_factor)

        # --- Repulsive force at the CURRENT position ---
        repulsion, dist_to_boundary = self._repulsion_at(
            user_point, subspace, shutter_edges, effective_range)

        # --- Optional F-RDW style blend with the PREDICTED position ---
        # Evaluate the same field ``prediction_lookahead`` metres ahead along the
        # walking direction and mix it in: the force there is larger (the user
        # will be closer to the hazard), so the commanded direction deviates
        # earlier.  mu = 0 reproduces Messinger 2019 exactly.
        if self.prediction_mu > 1e-9 and self.prediction_lookahead > 1e-9:
            fx, fy = float(user_fwd[0]), float(user_fwd[1])
            pp = Point(user_point.x + fx * self.prediction_lookahead,
                       user_point.y + fy * self.prediction_lookahead)
            if not subspace.contains(pp):
                # clamp to just inside the sub-space so the force direction
                # stays meaningful (a point outside would push the user out)
                nb = subspace.exterior.interpolate(subspace.exterior.project(pp))
                rp = subspace.representative_point()
                v = np.array([rp.x - nb.x, rp.y - nb.y])
                nv = float(np.linalg.norm(v))
                if nv > 1e-9:
                    v = v / nv
                    pp = Point(nb.x + v[0] * 0.05, nb.y + v[1] * 0.05)
            rep_f, _ = self._repulsion_at(pp, subspace, shutter_edges, effective_range)
            repulsion = self.prediction_mu * rep_f + (1.0 - self.prediction_mu) * repulsion

        # --- Combine repulsion with forward direction ---
        repulsion_norm = float(np.linalg.norm(repulsion))
        if repulsion_norm < 1e-6:
            # No significant repulsion → walk straight
            return (float("inf"), 1.0, 1.0)

        # Desired direction = forward + repulsion (blended)
        desired_dir = _unit(user_fwd * 1.0 + repulsion * self.repulsion_weight)

        target_heading = math.atan2(float(desired_dir[1]), float(desired_dir[0]))
        angle_error = _angle_diff(user.phy_heading, target_heading)

        if abs(angle_error) < 0.01:
            curvature = float("inf")
        else:
            curvature = CURVATURE_GAIN_THRESHOLD
            if angle_error < 0:
                curvature = -curvature

        # Translation gain: slightly increase if deep in interior
        trans_gain = 1.0
        if dist_to_boundary > effective_range * 0.8:
            trans_gain = TRANS_GAIN_MAX  # safe zone — speed up
        elif dist_to_boundary < effective_range * 0.3:
            trans_gain = TRANS_GAIN_MIN  # near wall — slow down

        return (float(curvature), float(trans_gain), 1.0)


# Self-check suite
# ---------------------------------------------------------------------------

def _self_check() -> bool:
    """Behavioural checks for the F-RDW blend (prediction_lookahead/mu).

    Run ``python -m envs.rd_controllers.apf_sc``.
    """
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        status = "PASS" if cond else "FAIL"
        if not cond:
            ok = False
        print(f"  [{status}] {name} {detail}")

    room = box(0.0, 0.0, 10.0, 10.0)
    centroid = np.array([5.0, 5.0])

    def user_at(x, y, heading):
        return UserAgent("t", (x, y), heading, (50.0, 50.0), 0.0)

    def gains(u, lookahead, mu):
        c = APFSCController(prediction_lookahead=lookahead,
                            prediction_mu=mu)
        return c.compute_gains(u, room, centroid, [])

    # 1. Vanilla parity: mu=0 must reproduce Messinger 2019 exactly for any
    #    lookahead value (the blend must be a no-op at mu=0).
    poses = [(5.0, 5.0, 0.0), (8.6, 5.0, 0.0), (1.2, 1.2, math.pi / 4),
             (9.5, 0.4, math.pi), (5.0, 9.2, -math.pi / 2), (3.0, 7.0, 2.0)]
    parity_ok = True
    for x, y, h in poses:
        g0 = gains(user_at(x, y, h), 0.0, 0.0)
        if any(g0 != gains(user_at(x, y, h), L, 0.0) for L in (0.5, 1.0, 2.0)):
            parity_ok = False
            break
    check("mu=0 reproduces vanilla exactly (lookahead 0/0.5/1/2)", parity_ok)

    # 2. Degenerate guard: mu>0 with lookahead=0 must be vanilla too.
    check("mu>0 with lookahead=0 -> vanilla (guard)",
          gains(user_at(8.6, 5.0, 0.0), 0.0, 0.0)
          == gains(user_at(8.6, 5.0, 0.0), 0.0, 0.7))

    # 3. Earlier reaction: at (9.0, 5.0) heading straight at the right wall,
    #    vanilla barely keeps walking straight (repulsion too weak to flip the
    #    direction), while the blend sees the wall 0.5 m closer and turns away.
    g_van = gains(user_at(9.0, 5.0, 0.0), 0.0, 0.0)
    g_blend = gains(user_at(9.0, 5.0, 0.0), 0.5, 0.7)
    check("blend turns the user earlier than vanilla",
          g_van[0] == float("inf") and math.isfinite(g_blend[0])
          and abs(g_blend[0]) == CURVATURE_GAIN_THRESHOLD)

    # 4. mu=1 equivalence: pure future force == vanilla evaluated at the
    #    shifted position (same heading), gains included.
    g_pure = gains(user_at(9.0, 5.0, 0.0), 0.5, 1.0)
    g_shift = gains(user_at(9.5, 5.0, 0.0), 0.0, 0.0)
    check("mu=1 at lookahead L == vanilla at pos+L*fwd", g_pure == g_shift)

    # 5. Mirror symmetry: pose mirrored across x=5 flips the curvature sign
    #    and keeps magnitudes; translation gain unchanged.
    cA, tA, rA = gains(user_at(2.0, 5.0, 0.3), 1.0, 0.7)
    cB, tB, rB = gains(user_at(8.0, 5.0, math.pi - 0.3), 1.0, 0.7)
    sym = (tA == tB) and (
        (cA == cB == float("inf")) or (math.isfinite(cA) and cA == -cB))
    check("mirror symmetry (sign flip, magnitude kept)", sym,
          f"(cA={cA}, cB={cB})")

    # 6. Lookahead beyond the sub-space: clamped inside, no exception,
    #    gains stay finite/inf (no NaN).
    try:
        g_out = gains(user_at(9.8, 5.0, 0.0), 2.0, 0.7)
        fine = all(v is not None and v == v for v in g_out)  # no NaN
    except Exception as exc:  # pragma: no cover - failure detail
        g_out, fine = None, False
        print(f"      (exception: {exc!r})")
    check("lookahead past the wall -> clamped, finite gains", fine)

    # 7. Determinism.
    g1 = gains(user_at(3.3, 6.6, 1.1), 1.0, 0.5)
    g2 = gains(user_at(3.3, 6.6, 1.1), 1.0, 0.5)
    check("deterministic", g1 == g2)

    print("APF-SC F-RDW-blend self-check:",
          "ALL PASSED" if ok else "FAILURES PRESENT")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_check() else 1)

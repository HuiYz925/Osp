"""Steer-to-Center (S2C) redirected walking controller.

Section 3.4 of Jeon et al. 2022.
S2C continuously steers the user toward the centroid of their assigned
sub-space using the maximum curvature gain within the imperceptible range.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from shapely.geometry import Polygon

from config.constants import CURVATURE_GAIN_THRESHOLD, ROT_GAIN_MAX, TRANS_GAIN_MAX, TRANS_GAIN_MIN
from envs.rd_controllers.base_controller import BaseRDController
from envs.user_kinematics import UserAgent, _angle_diff, _unit


class S2CController(BaseRDController):
    """Steer-to-Center controller.

    Section 3.4 — applies maximum allowable curvature gain to bend the
    user's physical path toward the sub-space centroid, keeping them
    away from boundaries and shutters.

    For obstacle-free spaces, paired with R2C reset.
    For obstacle spaces (E3), paired with 2:1-Turn reset.
    """

    def __init__(self, prediction_lookahead: float = 0.0,
                 prediction_mu: float = 0.0):
        """Optional F-RDW style predictive blend (defaults = exact original).

        prediction_lookahead: metres ahead along the walking direction at
            which the direction-to-centroid is evaluated a second time.
        prediction_mu: blend weight, F-RDW style:
            ``r = mu * d(pos + fwd*L -> centroid)
                 + (1-mu) * d(pos -> centroid)``.
            F-RDW's F-S2C uses mu = 0.5.  0 reproduces Razzaque 2005 exactly.
        """
        super().__init__(name="S2C")
        self.prediction_lookahead = float(prediction_lookahead)
        self.prediction_mu = float(prediction_mu)

    # ------------------------------------------------------------------
    def compute_gains(
        self,
        user: UserAgent,
        subspace: Polygon,
        subspace_centroid: np.ndarray,
        **kwargs,
    ) -> Tuple[float, float, float]:
        """Compute S2C gains.  Section 3.4.

        Steps:
        1. Compute direction from user to centroid.
        2. Determine angular error between user heading and centroid direction.
        3. Apply maximum curvature gain to steer toward centroid.
        4. Translation & rotation gains are neutral (1.0) unless user
           is near a wall, in which case slight translation scaling
           helps maintain distance.
        """
        user_pos = user.phy_pos
        user_heading = user.phy_heading

        # Direction to centroid
        to_centroid = np.array(subspace_centroid, dtype=np.float64) - user_pos
        dist_to_centroid = float(np.linalg.norm(to_centroid))
        if dist_to_centroid < 1e-3:
            # Already at centroid — no steering needed
            return (float("inf"), 1.0, 1.0)

        # --- Optional F-RDW style blend with the PREDICTED position ---
        # The direction from the lookahead point (L metres ahead along the
        # heading) to the centroid is mixed in: a user heading past the
        # centroid (or toward a wall with the centroid inward) sees a larger
        # steering angle there and turns earlier.  mu = 0 reproduces the
        # original S2C exactly.
        if self.prediction_mu > 1e-9 and self.prediction_lookahead > 1e-9:
            fwd = np.array([math.cos(user_heading), math.sin(user_heading)])
            future_pos = user_pos + fwd * self.prediction_lookahead
            d_future = subspace_centroid - future_pos
            n_f = float(np.linalg.norm(d_future))
            if n_f > 1e-9:
                d_future = d_future / n_f
            else:
                d_future = np.zeros(2)
            d_current = to_centroid / dist_to_centroid
            target_dir = (self.prediction_mu * d_future
                          + (1.0 - self.prediction_mu) * d_current)
            tn = float(np.linalg.norm(target_dir))
            if tn < 1e-9:
                # Blend cancels out — keep walking straight.
                return (float("inf"), 1.0, 1.0)
            target_heading = math.atan2(float(target_dir[1]), float(target_dir[0]))
        else:
            target_heading = math.atan2(float(to_centroid[1]), float(to_centroid[0]))
        angle_error = _angle_diff(user_heading, target_heading)

        # Curvature gain: steer toward centroid with maximum curvature
        # Section 3.4 — use CURVATURE_GAIN_THRESHOLD = 7.5 m radius
        # Sign encodes direction (positive → CCW steer)
        if abs(angle_error) < 0.01:
            curvature = float("inf")  # walk straight
        else:
            curvature = CURVATURE_GAIN_THRESHOLD
            if angle_error < 0:
                curvature = -curvature  # steer clockwise

        # Neutral gains — S2C primarily uses curvature
        trans_gain = 1.0
        rot_gain = 1.0

        # If very close to boundary, slightly over-scale translation
        # to pull user inward (within THRESHOLD limits)
        boundary_dist = subspace.exterior.distance(user.phy_point)
        if boundary_dist < 2.0:
            trans_gain = min(TRANS_GAIN_MAX, 1.0 + 0.1 * (1.0 - boundary_dist / 2.0))

        return (float(curvature), float(trans_gain), float(rot_gain))


# Self-check suite
# ---------------------------------------------------------------------------

def _self_check() -> bool:
    """Behavioural checks for the F-RDW blend (prediction_lookahead/mu).

    Run ``python -m envs.rd_controllers.s2c``.
    """
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        status = "PASS" if cond else "FAIL"
        if not cond:
            ok = False
        print(f"  [{status}] {name} {detail}")

    from shapely.geometry import box
    room = box(0.0, 0.0, 10.0, 10.0)
    centroid = np.array([5.0, 5.0])

    def user_at(x, y, heading):
        return UserAgent("t", (x, y), heading, (50.0, 50.0), 0.0)

    def gains(u, lookahead, mu):
        c = S2CController(prediction_lookahead=lookahead, prediction_mu=mu)
        return c.compute_gains(u, room, centroid, shutter_edges=[])

    # 1. Vanilla parity: mu=0 must reproduce the original S2C exactly for
    #    any lookahead value.
    poses = [(5.0, 5.0, 0.0), (9.0, 2.0, 1.2), (1.5, 1.5, math.pi / 4),
             (9.5, 0.5, math.pi), (5.0, 9.0, -math.pi / 2), (3.0, 7.0, 2.0)]
    parity_ok = True
    for x, y, h in poses:
        g0 = gains(user_at(x, y, h), 0.0, 0.0)
        if any(g0 != gains(user_at(x, y, h), L, 0.0) for L in (0.5, 1.0, 2.0)):
            parity_ok = False
            break
    check("mu=0 reproduces original S2C exactly (lookahead 0/0.5/1/2)",
          parity_ok)

    # 2. Degenerate guard: mu>0 with lookahead=0 must be vanilla too.
    check("mu>0 with lookahead=0 -> vanilla (guard)",
          gains(user_at(9.0, 2.0, 1.2), 0.0, 0.0)
          == gains(user_at(9.0, 2.0, 1.2), 0.0, 0.5))

    # 3. Centroid-overshoot anticipation: 2 m from the centroid heading
    #    straight at it, vanilla walks straight (inf), while the blend with
    #    L=3, mu=0.7 sees the lookahead point PAST the centroid and fires a
    #    turn — the user turns earlier instead of overshooting.
    g_van = gains(user_at(5.0, 3.0, math.pi / 2), 0.0, 0.0)
    g_blend = gains(user_at(5.0, 3.0, math.pi / 2), 3.0, 0.7)
    check("blend turns where vanilla walks straight (overshoot case)",
          g_van[0] == float("inf")
          and math.isfinite(g_blend[0])
          and abs(g_blend[0]) == CURVATURE_GAIN_THRESHOLD,
          f"(van={g_van[0]}, blend={g_blend[0]})")

    # 4. Collinear wall approach: pos, lookahead point and centroid on one
    #    line -> the blend must not change the command (same direction).
    g_a = gains(user_at(9.0, 5.0, 0.0), 0.0, 0.0)
    g_b = gains(user_at(9.0, 5.0, 0.0), 2.0, 0.5)
    check("collinear wall approach -> blend keeps the command", g_a == g_b)

    # 5. Mirror symmetry: pose mirrored across x=5 (heading mirrored) flips
    #    the curvature sign and keeps magnitudes; trans gain unchanged.
    cA, tA, rA = gains(user_at(2.0, 2.0, 0.6), 1.0, 0.5)
    cB, tB, rB = gains(user_at(8.0, 2.0, math.pi - 0.6), 1.0, 0.5)
    sym = (tA == tB) and (
        (cA == cB == float("inf")) or (math.isfinite(cA) and cA == -cB))
    check("mirror symmetry (sign flip, magnitude kept)", sym,
          f"(cA={cA}, cB={cB})")

    # 6. Lookahead exactly on the centroid: no exception, gains finite/inf.
    try:
        g_out = gains(user_at(5.0, 3.0, math.pi / 2), 2.0, 0.5)
        fine = all(v is not None and v == v for v in g_out)
    except Exception as exc:  # pragma: no cover - failure detail
        g_out, fine = None, False
        print(f"      (exception: {exc!r})")
    check("lookahead on centroid -> no crash, finite/inf gains", fine)

    # 7. Determinism.
    g1 = gains(user_at(3.3, 6.6, 1.1), 1.0, 0.5)
    g2 = gains(user_at(3.3, 6.6, 1.1), 1.0, 0.5)
    check("deterministic", g1 == g2)

    print("S2C F-RDW-blend self-check:", "ALL PASSED" if ok else "FAILURES PRESENT")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_check() else 1)

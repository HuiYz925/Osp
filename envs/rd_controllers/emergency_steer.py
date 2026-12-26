"""Emergency steering override for pre-collision gain (Mechanism B, M3).

The base controller (S2C / APF-SC / ARC) sets the user's gains each frame.
:class:`EmergencySteer` runs AFTER it and, when the wall-risk predictor
(prediction/wall_risk_predictor.py) reports danger above a threshold,
replaces the curvature gain with an emergency turn towards the predictor's
safe heading.  Nothing else changes: translation/rotation gains and the
partition stay exactly as the base controller left them, and users below
the threshold are untouched.

Two regimes, selected by ``r_emerg`` (the ablation parameter):

  * ``r_emerg == CURVATURE_GAIN_THRESHOLD`` (7.5 m) — pure EARLY trigger.
    The emergency turn stays within the imperceptibility threshold; the
    mechanism only buys lead time (the user starts turning 1-3 s earlier
    than the base controller would).

  * ``r_emerg < 7.5 m`` (e.g. 1-2 m) — sharp emergency turn ABOVE the
    threshold, enabled via ``UserAgent.bypass_curvature_clamp``.  Still
    capped by the physical ±90 deg/s turn-speed limit in
    ``_step_walk``.

Why the second regime exists: at 1 m/s the 7.5 m radius gives ~7.6 deg/s,
and the wall-reset probe showed a 0.5 m clearance needs a 2.74 m lead —
sub-threshold steering physically cannot save the last 1-2 m.  The
threshold also bounds the perceptual cost: the turn-speed clamp keeps the
override at most 90 deg/s for at most the danger window.

Per user, so N-compatible: the caller passes each user's own danger and
safe heading; the object carries no per-user state.

Run ``python -m envs.rd_controllers.emergency_steer`` for the self-check
suite.
"""

from __future__ import annotations

import math

import numpy as np

from config.constants import CURVATURE_GAIN_THRESHOLD
from envs.user_kinematics import UserAgent, _angle_diff


class EmergencySteer:
    """Override curvature steering when wall danger is high.

    Hold (hysteresis): once the danger crosses ``danger_threshold`` the
    override is kept ON for that user until danger falls below
    ``release_danger`` — NOT until it dips back under the threshold.  The
    first arm sweep showed why this matters: without hold the override
    releases as soon as the turn starts paying off (ttw rises, danger
    drops), the base controller immediately re-takes over and steers the
    user back towards the centroid — the user oscillates on the danger
    boundary and never completes the turn.  With the default release at
    0.05 the user keeps turning until ttw >= ~0.95 * horizon (at 7.6 deg/s
    a head-on course needs a ~51 deg turn to clear, i.e. several seconds
    of continuous override).
    """

    def __init__(self, predictor, danger_threshold: float = 0.4,
                 r_emerg: float = CURVATURE_GAIN_THRESHOLD,
                 hold: bool = True, release_danger: float = 0.05):
        self.predictor = predictor
        self.danger_threshold = float(danger_threshold)
        self.r_emerg = float(r_emerg)
        self.hold = bool(hold)
        self.release_danger = float(release_danger)
        # Per-episode diagnostics (created fresh each episode by the caller).
        self.n_checked = 0
        self.n_overrides = 0
        self._held = {}          # user name -> held flag

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Clear per-user hold state (new episode)."""
        self._held.clear()

    # ------------------------------------------------------------------
    def apply(self, user: UserAgent, danger: float, safe_heading: float) -> bool:
        """Override ``user.curvature_gain`` when danger is above threshold.

        Returns True when an override was applied.  Always clears
        ``bypass_curvature_clamp`` first so a non-overridden step uses the
        normal 7.5 m clamp.  A resetting user releases any hold.
        """
        user.bypass_curvature_clamp = False
        self.n_checked += 1
        held = bool(self._held.get(user.name, False))
        if user.is_resetting:
            self._held[user.name] = False
            return False
        if not held and danger <= self.danger_threshold:
            return False
        if self.hold and held and danger <= self.release_danger:
            self._held[user.name] = False
            return False
        self._held[user.name] = self.hold

        angle_error = _angle_diff(user.phy_heading, float(safe_heading))
        if abs(angle_error) < 0.01:
            user.curvature_gain = float("inf")   # already facing safe
        else:
            # Positive angle_error = safe heading CCW from current (matches
            # the S2C sign convention: +curvature steers CCW).
            user.curvature_gain = (self.r_emerg if angle_error > 0
                                   else -self.r_emerg)
            user.bypass_curvature_clamp = (self.r_emerg < CURVATURE_GAIN_THRESHOLD)
        self.n_overrides += 1
        return True


# ---------------------------------------------------------------------------
# Self-check suite
# ---------------------------------------------------------------------------

def _self_check() -> bool:
    """Behavioural checks; run ``python -m envs.rd_controllers.emergency_steer``."""
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        status = "PASS" if cond else "FAIL"
        if not cond:
            ok = False
        print(f"  [{status}] {name} {detail}")

    def fresh_user():
        u = UserAgent("t", (10.0, 10.0), 0.0, (50.0, 50.0), 0.0)
        u.curvature_gain = CURVATURE_GAIN_THRESHOLD  # base controller output
        return u

    # Dummy predictor: a callable with the danger/safe API.
    class _Dummy:
        def __init__(self, danger, safe):
            self.danger = danger
            self.safe = safe
        def predict(self, pos, heading):
            n = len(np.atleast_1d(self.danger)) if hasattr(self.danger, "__len__") else 1
            from prediction.wall_risk_predictor import WallRisk
            return WallRisk(danger=np.full(len(pos), self.danger),
                            ttw=np.zeros(len(pos)),
                            safe_heading=np.full(len(pos), self.safe))

    # 1. Below threshold: gains untouched, clamp stays normal.
    steer = EmergencySteer(_Dummy(danger=0.2, safe=math.pi / 2))
    u = fresh_user()
    over = steer.apply(u, 0.2, math.pi / 2)
    check("below threshold -> no override", not over
          and u.curvature_gain == CURVATURE_GAIN_THRESHOLD
          and not u.bypass_curvature_clamp)

    # 2. Above threshold, safe heading CCW (+90 deg): curvature +r_emerg,
    #    bypass off when r_emerg == threshold (pure early trigger).
    u = fresh_user()
    steer = EmergencySteer(_Dummy(0.9, math.pi / 2))
    over = steer.apply(u, 0.9, math.pi / 2)
    check("CCW override at 7.5 m (in-threshold)",
          over and u.curvature_gain == CURVATURE_GAIN_THRESHOLD
          and not u.bypass_curvature_clamp,
          f"(curv={u.curvature_gain})")

    # 3. Safe heading CW (-90 deg): curvature -r_emerg.
    u = fresh_user()
    over = steer.apply(u, 0.9, -math.pi / 2)
    check("CW override keeps the sign", over
          and u.curvature_gain == -CURVATURE_GAIN_THRESHOLD,
          f"(curv={u.curvature_gain})")

    # 4. Sharp emergency radius 2 m: bypass flag ON (above threshold).
    steer2 = EmergencySteer(_Dummy(0.9, math.pi / 2), r_emerg=2.0)
    u = fresh_user()
    over = steer2.apply(u, 0.9, math.pi / 2)
    check("r_emerg 2 m enables the clamp bypass",
          over and u.curvature_gain == 2.0 and u.bypass_curvature_clamp,
          f"(curv={u.curvature_gain}, bypass={u.bypass_curvature_clamp})")

    # 5. With hold off, the bypass is cleared on the next non-override step.
    steer2_nohold = EmergencySteer(_Dummy(0.9, math.pi / 2), r_emerg=2.0,
                                   hold=False)
    u = fresh_user()
    steer2_nohold.apply(u, 0.9, math.pi / 2)
    over = steer2_nohold.apply(u, 0.1, math.pi / 2)
    check("bypass cleared when danger drops (hold off)",
          not over and not u.bypass_curvature_clamp)

    # 6. Already facing the safe heading: curvature inf (walk straight).
    u = fresh_user()
    u.phy_heading = 0.005  # ~0.3 deg off 0
    over = steer.apply(u, 0.9, 0.0)
    check("facing safe -> straight walk", over
          and math.isinf(u.curvature_gain), f"(curv={u.curvature_gain})")

    # 7. Resetting users are never overridden.
    u = fresh_user()
    u.is_resetting = True
    over = steer.apply(u, 0.9, math.pi / 2)
    check("resetting user -> no override", not over
          and u.curvature_gain == CURVATURE_GAIN_THRESHOLD)

    # 8. Hold: once triggered, the override persists while danger stays
    #    above the release level (0.05), even below the trigger threshold.
    steer_hold = EmergencySteer(_Dummy(0.9, math.pi / 2))
    u = fresh_user()
    over1 = steer_hold.apply(u, 0.9, math.pi / 2)
    over2 = steer_hold.apply(u, 0.2, math.pi / 2)   # below 0.4, above 0.05
    over3 = steer_hold.apply(u, 0.01, math.pi / 2)  # below release
    check("hold keeps overriding below threshold",
          over1 and over2 and u.curvature_gain == CURVATURE_GAIN_THRESHOLD,
          f"(held steps: {over1}, {over2}, released: {not over3})")
    check("hold releases only when danger < release level",
          not over3 and not steer_hold._held[u.name])

    # 9. hold=False restores the release-at-threshold behaviour.
    steer_nohold = EmergencySteer(_Dummy(0.9, math.pi / 2), hold=False)
    u = fresh_user()
    steer_nohold.apply(u, 0.9, math.pi / 2)
    over2 = steer_nohold.apply(u, 0.2, math.pi / 2)
    check("hold=False releases below threshold", not over2)

    # 10. reset() clears hold state.
    steer_hold.reset()
    check("reset clears holds", not steer_hold._held)

    # 11. Kinematics integration: with the sign fix, -7.5 m steps CW and
    #    the bypassed 2 m radius rotates ~walk/2 rad per step.
    u = fresh_user()
    u.curvature_gain = -CURVATURE_GAIN_THRESHOLD
    u.step()
    check("kinematics: -7.5 m turns CW", u.phy_rotation < 0,
          f"(rot={u.phy_rotation:+.6f})")
    u2 = fresh_user()
    u2.curvature_gain = 2.0
    u2.bypass_curvature_clamp = True
    u2.step()
    expected = u2.walk_speed * (1.0 / 90.0) / 2.0
    check("kinematics: bypassed 2 m radius",
          abs(abs(u2.phy_rotation) - expected) < 1e-9,
          f"(rot={u2.phy_rotation:+.6f}, expected={expected:.6f})")

    print("=" * 60)
    print("Emergency-steer self-check:", "ALL PASSED" if ok else "FAILURES PRESENT")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_check() else 1)

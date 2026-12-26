"""Power-diagram WEIGHT driver backed by the R2MPE reachable-region field.

Mechanism (wall-reset diagnosis, see wall_reset_probe.py):
  44% of wall resets at E1 conditions are controller-driven -- S2C/APF-SC
  steer the user towards their cell centroid, and for a user near the wall the
  centroid can sit on the wall side.  The R2MPE field gives, per user, the
  fraction of predicted-occupancy mass within ``band`` metres of the perimeter
  (wall_pressure, ported in prediction/r2mpe_model.py, parity-checked against
  the pyrdw original by _r2mpe_parity.py).  The driver turns that pressure
  into power weights with the SITES HELD FIXED:

      w_i = +k * (P_i - mean(P))

  A wall-bound user has high P_i, gets a POSITIVE weight, and their cell
  EXPANDS: the wall edge of the cell is fixed (room boundary), so the power
  edges move inward and the centroid is pushed DEEPER INTO THE ROOM, away
  from the wall -- the controller then steers away from the wall.  (The
  earlier design sketch said SHRINK the cell; a direct geometry check shows
  that is inverted: shrinking a wall cell retracts its interior edges towards
  the site and drags the centroid TOWARDS the wall, e.g. for a user at
  (10, 1.2) in a 20 m room the centroid y goes 2.65 -> 1.15 at k=100 with
  negative sign, versus 2.65 -> 4.09 with positive sign.  Expansion it is.)

  The two falsified mechanisms are avoided by construction: sites never move
  (translation falsified: T 152 -> 229) and weights never encode areas (area
  inversion confounded with the centroid, corr +0.64).  Containment is kept
  by enforce_containment() so a user can never be pushed out of their own cell.

  w = 0 for all users when pressures are equal, i.e. the mechanism reduces to
  the OSP geometric placeholder exactly when the field sees no wall risk.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
from shapely.geometry import Polygon

from prediction.r2mpe_model import R2MPEField

#: E1 walk speed -- the R2MPE rollout extrapolates at this speed.
WALK_SPEED: float = 1.0


class R2MPEPolicyDriver:
    """Produces power-diagram weights from R2MPE wall pressure."""

    def __init__(
        self,
        num_users: int,
        band: float = 1.0,
        k: float = 5.0,
        rollout: float = 0.0,
        speed: float = WALK_SPEED,
        spacing: float = 0.1,
        w_cap: float = 1e9,
        ema: float = 0.0,
    ):
        self.num_users = num_users
        self.band = float(band)          # metres: perimeter band for P_i
        self.k = float(k)                # m^2: pressure -> weight gain
        self.rollout = float(rollout)    # s: constant-velocity extrapolation
        self.speed = float(speed)
        self.spacing = float(spacing)
        self.w_cap = float(w_cap)        # m^2: per-user |w| clip
        self.ema = float(ema)            # 0..1: weight-change smoothing
        self._fields: Dict[tuple, R2MPEField] = {}
        self._prev_w: Optional[np.ndarray] = None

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
        self._prev_w = None

    # ------------------------------------------------------------------
    def get_weights(self, users, phy) -> np.ndarray:
        """Return (num_users,) power weights in m^2 (zero-mean).

        Two guards against the observed failure mode (shutters swept onto
        other users when a wall-bound cell expands):
          * ``ema`` smooths the weight CHANGES so a boundary drifts instead
            of jumping several metres between re-partitions;
          * ``w_cap`` clips |w_i| so no single cell can balloon.
        """
        field = self._field_for(phy.room_poly)
        pressures = np.zeros(self.num_users, dtype=float)
        for i, user in enumerate(users.values()):
            heading = float(user.phy_heading)
            fwd = np.array([math.cos(heading), math.sin(heading)])
            pressures[i] = field.wall_pressure(
                np.asarray(user.phy_pos, dtype=float), fwd,
                band=self.band, rollout=self.rollout, speed=self.speed,
            )
        raw = self.k * (pressures - float(pressures.mean()))
        if self._prev_w is not None and 0.0 < self.ema < 1.0:
            raw = self.ema * self._prev_w + (1.0 - self.ema) * raw
        raw = np.clip(raw, -self.w_cap, self.w_cap)
        self._prev_w = raw.copy()
        return raw

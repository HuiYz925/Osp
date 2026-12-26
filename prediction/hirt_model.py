"""Hirt et al. 2022 short-term path prediction -- re-implementation.

Source
------
C. Hirt, M. Ketzel, P. Graf, C. Holz, A. Kunz,
"Short-term Path Prediction for Spontaneous Human Locomotion in Arbitrary
Virtual Spaces", IEEE ISMAR-Adjunct 2022, pp. 554-559.
DOI: 10.1109/ISMAR-Adjunct57072.2022.00116
(open-access companion: IEEE VRW 2022, DOI 10.1109/VRW55335.2022.00169)

Elements taken from the paper (Section 3 "Model Derivation")
-----------------------------------------------------------
* Region of interest: 90 deg in front of the user (+-45 deg), motivated by
  saccadic gaze limits of +-45 deg.
* Base shapes: a "drop shape" formalised with the lemniscate of Bernoulli,
  and a 90 deg sector of a circle with its origin at the user.
* Trajectory families: linear, and clothoidic (curvature linear in arc
  length; initial heading limited to +-10 deg).
* Trajectory count: the Euclidean distance between adjacent trajectory
  ENDPOINTS is 0.25 m, so single trajectories stay distinguishable.
* Horizons: 1 m .. 5 m in 0.5 m steps -- a path-length horizon in metres,
  not a time horizon.
* Baseline: straight prediction limited by the horizon.
* Reducing the bundle to one prediction: the paper's own Outlook (Sec. 7)
  prescribes fitting the bundle against a slightly extrapolated segment of
  the path already walked.  ``predict_offset`` implements exactly that.

Modifications relative to the paper (declared on purpose)
--------------------------------------------------------
1. The paper predicts the future VIRTUAL path of a SINGLE user for
   redirection planning.  Here the model runs per user in the PHYSICAL
   space, because physical space is what OSP partitions.
2. The output is reduced to a single SEED-POINT OFFSET (Section 7's
   recipe), which is what the OSP partitioner consumes.
3. Implemented in Python/NumPy (the paper used Matlab R2021a) and evaluated
   with the OSP metrics instead of DTW scores.

Known fidelity gaps (must be stated when writing this up)
--------------------------------------------------------
* The paper prints neither the explicit shape equation nor the clothoid
  sampling grid.  The lemniscate here is the standard lobe
  ``r(theta) = a * sqrt(cos 2*theta)`` scaled so that its forward extent
  equals the horizon; the clothoid family sweeps the initial heading within
  +-10 deg and the curvature rate.  Both follow the paper's description but
  are not verbatim reproductions.
* The paper's own evaluation (DTW error against 35 km of recorded paths) is
  NOT reproduced here; we validate the geometry and then rely on the OSP
  metrics end-to-end.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Half of the 90 deg region of interest (paper Section 3).
HALF_ANGLE: float = np.pi / 4.0

#: Adjacent trajectory endpoints must be this far apart (paper Section 3).
ENDPOINT_GAP: float = 0.25

#: Clothoid initial heading is limited to this bandwidth (paper Section 3).
INITIAL_HEADING_LIMIT: float = np.deg2rad(10.0)


@dataclass
class HirtModelConfig:
    """Configuration of the re-implemented predictor."""

    #: "lemniscate" (drop shape) or "sector"
    shape: str = "lemniscate"
    #: "linear" or "clothoid"
    trajectory: str = "linear"
    #: prediction horizon in metres along the path (paper uses 1..5 m)
    horizon: float = 1.5
    #: Euclidean spacing of adjacent trajectory endpoints [m]
    endpoint_gap: float = ENDPOINT_GAP


# ----------------------------------------------------------------------
# Shapes
# ----------------------------------------------------------------------


def shape_radius(shape: str, theta, horizon: float):
    """Radial extent of the base shape at polar angle *theta* (radians).

    ``sector``     : constant radius, r(theta) = horizon
    ``lemniscate`` : one lobe of the lemniscate of Bernoulli,
                     r(theta)^2 = horizon^2 * cos(2 theta), for |theta| <= 45 deg
    """
    theta = np.asarray(theta, dtype=float)
    if shape == "sector":
        return np.full(theta.shape, float(horizon))
    if shape == "lemniscate":
        c = np.cos(2.0 * theta)
        return float(horizon) * np.sqrt(np.maximum(c, 0.0))
    raise ValueError(f"unknown shape: {shape!r}")


def _shape_boundary(shape: str, horizon: float, n: int = 4000):
    """Polyline of the shape boundary between -45 deg and +45 deg."""
    th = np.linspace(-HALF_ANGLE, HALF_ANGLE, n)
    r = shape_radius(shape, th, horizon)
    return np.stack([r * np.cos(th), r * np.sin(th)], axis=-1)


def _spaced_points(pts, gap: float):
    """Greedily pick points of a dense polyline that are >= *gap* apart.

    The paper specifies the EUCLIDEAN distance between adjacent trajectory
    ENDPOINTS (0.25 m), not the arc length along the shape boundary: chord
    length is always slightly shorter than arc length, so resampling by arc
    length can violate the rule.  Greedy selection on a dense polyline keeps
    the chord distance inside ``[gap, gap + step]``.
    """
    pts = np.asarray(pts, dtype=float)
    if len(pts) == 0:
        return pts
    out = [pts[0]]
    for p in pts[1:]:
        if float(np.linalg.norm(p - out[-1])) >= gap:
            out.append(p)
    return np.asarray(out, dtype=float)


# ----------------------------------------------------------------------
# Trajectory families
# ----------------------------------------------------------------------


def _linear_bundle(cfg: HirtModelConfig, n_samples: int = 24):
    """Straight trajectories from the origin to the resampled shape boundary."""
    edge = _spaced_points(_shape_boundary(cfg.shape, cfg.horizon), cfg.endpoint_gap)
    t = np.linspace(0.0, 1.0, n_samples)
    return [np.outer(t, p) for p in edge]


def _inside(shape: str, p, horizon: float) -> bool:
    r = float(np.hypot(p[0], p[1]))
    th = float(np.arctan2(p[1], p[0]))
    if abs(th) > HALF_ANGLE + 1e-9:
        return False
    return r <= float(shape_radius(shape, np.array([th]), horizon)[0]) + 1e-9


def _clothoid(heading0: float, curv_rate: float, ds: float = 0.02, s_max: float = 6.0):
    """Integrate a clothoid: kappa(s) = curv_rate * s, heading accumulates."""
    s = np.arange(0.0, s_max + ds, ds)
    kappa = curv_rate * s
    heading = heading0 + np.cumsum(kappa) * ds
    step = np.stack([np.cos(heading), np.sin(heading)], axis=-1) * ds
    pts = np.cumsum(step, axis=0)
    # every trajectory must start at the user's position (the origin)
    return np.vstack([np.zeros((1, 2)), pts])


def _clothoid_bundle(cfg: HirtModelConfig, n_heading: int = 7, n_curv: int = 9):
    """Clothoid family: initial heading within +-10 deg, curvature rate swept."""
    headings = np.linspace(-INITIAL_HEADING_LIMIT, INITIAL_HEADING_LIMIT, n_heading)
    rates = np.linspace(-0.45, 0.45, n_curv)
    ends, curves = [], []
    for h0 in headings:
        for c in rates:
            pts = _clothoid(float(h0), float(c))
            keep = [0]
            for k in range(1, len(pts)):
                if _inside(cfg.shape, pts[k], cfg.horizon):
                    keep.append(k)
                else:
                    break
            if len(keep) < 3:
                continue
            seg = pts[keep]
            if np.linalg.norm(seg[-1]) < 0.25 * cfg.horizon:
                continue
            curves.append(seg)
            ends.append(seg[-1])
    if not curves:
        return []
    # sweep across the fan so that the kept endpoints stay evenly spread
    angles = [float(np.arctan2(e[1], e[0])) for e in ends]
    order = np.argsort(angles)
    kept, kept_ends = [], []
    for i in order:
        e = ends[i]
        if all(np.linalg.norm(e - k) >= cfg.endpoint_gap for k in kept_ends):
            kept.append(curves[i])
            kept_ends.append(e)
    return kept


def bundle(cfg: HirtModelConfig):
    """Predicted trajectory bundle in the local frame (+x = current heading).

    Every trajectory starts at the origin.  Returns a non-empty list of
    (M, 2) float arrays.
    """
    if cfg.trajectory == "linear":
        trajs = _linear_bundle(cfg)
    elif cfg.trajectory == "clothoid":
        trajs = _clothoid_bundle(cfg)
    else:
        raise ValueError(f"unknown trajectory family: {cfg.trajectory!r}")
    if not trajs:
        raise RuntimeError("empty prediction bundle")
    return trajs


# ----------------------------------------------------------------------
# Reducing the bundle to a single prediction (paper Section 7)
# ----------------------------------------------------------------------


def _extrapolated_reference(recent_local: np.ndarray, horizon: float, step: float = 0.05):
    """Slightly extrapolate the already walked path (paper Section 7).

    *recent_local* is (K, 2) in the local frame, oldest first, and its last
    row is the origin.  Returns an (M, 2) reference polyline starting at the
    origin, or ``None`` when there is not enough motion to extrapolate.
    """
    recent = np.asarray(recent_local, dtype=float)
    if len(recent) < 3:
        return None
    seg = np.diff(recent, axis=0)
    d = np.linalg.norm(seg, axis=1)
    ok = d > 1e-4
    if int(ok.sum()) < 2:
        return None
    dirs = seg[ok] / d[ok][:, None]
    ang = np.arctan2(dirs[:, 1], dirs[:, 0])
    d_ang = np.diff(ang)
    d_ang = (d_ang + np.pi) % (2.0 * np.pi) - np.pi
    ds = d[ok][1:]
    good = ds > 1e-4
    if int(good.sum()) < 1:
        return None
    turn_rate = float(np.median(d_ang[good] / ds[good]))   # rad per metre
    turn_rate = float(np.clip(turn_rate, -2.0, 2.0))
    h0 = float(ang[-1])
    s = np.arange(step, horizon + step * 0.5, step)
    heading = h0 + turn_rate * s
    pts = np.cumsum(
        np.stack([np.cos(heading), np.sin(heading)], axis=-1) * step, axis=0
    )
    return pts


def _fit_score(candidate_local: np.ndarray, reference_local: np.ndarray) -> float:
    """Mean distance from the reference polyline to the candidate trajectory."""
    d = np.linalg.norm(
        reference_local[:, None, :] - candidate_local[None, :, :], axis=-1
    )
    return float(d.min(axis=1).mean())


def predict_offset(pos, heading: float, recent_path, cfg: HirtModelConfig | None = None):
    """Predict a seed-point offset (world frame, metres) for one user.

    Parameters
    ----------
    pos : (2,) current physical position.
    heading : current physical heading (radians).
    recent_path : (K, 2) recently walked physical positions in world
        coordinates, oldest first, current position last.
    cfg : model configuration (shape / trajectory family / horizon).

    Returns
    -------
    offset : (2,) predicted displacement over the horizon, in metres.
    """
    return _predict_full(pos, heading, recent_path, cfg)[0]


def shape_boundary(shape: str, horizon: float, n: int = 4000):
    """Boundary polyline of the base shape, in the local frame (+x = heading)."""
    return _shape_boundary(shape, horizon, n)


def predict_debug(pos, heading: float, recent_path, cfg: HirtModelConfig | None = None):
    """Like :func:`predict_offset` but also returns the chosen trajectory and
    the shape boundary, both in the LOCAL frame -- used for visualisation."""
    return _predict_full(pos, heading, recent_path, cfg)


def _predict_full(pos, heading: float, recent_path, cfg: HirtModelConfig | None):
    """Returns (offset_world, chosen_traj_local, shape_boundary_local)."""
    cfg = cfg or HirtModelConfig()
    pos = np.asarray(pos, dtype=float)
    trajs = bundle(cfg)
    boundary_local = _shape_boundary(cfg.shape, cfg.horizon)

    # world -> local frame: origin at the user, +x along the current heading
    c, s = np.cos(-heading), np.sin(-heading)
    rot = np.array([[c, -s], [s, c]])
    rel_local = (np.asarray(recent_path, dtype=float) - pos) @ rot.T

    ref_local = _extrapolated_reference(rel_local, cfg.horizon)
    if ref_local is not None:
        best = min(trajs, key=lambda t: _fit_score(np.asarray(t, dtype=float), ref_local))
        chosen = np.asarray(best, dtype=float)
    else:
        # not enough motion: fall back to the straight prediction along the
        # current heading (the point of the shape at theta = 0)
        r0 = float(shape_radius(cfg.shape, np.array([0.0]), cfg.horizon)[0])
        chosen = np.array([[0.0, 0.0], [r0, 0.0]])

    return rot.T @ chosen[-1], chosen, boundary_local

"""Inter-user distance hard constraint on seed-point offsets.

Section 3.3 of Jeon et al. 2022 -- shared by every driver that produces seed
offsets (the learned OSP policy and the short-term prediction driver), so the
constraint is defined in exactly one place.
"""

from __future__ import annotations

import numpy as np

from config.constants import SHUTTER_WIDTH, USER_RADIUS

#: [-1, 1] policy actions are scaled to this maximum offset magnitude [m].
OFFSET_SCALE: float = 2.0


def apply_inter_user_constraint(offsets, users, num_users: int):
    """Clip per-user offsets so that seeds cannot cross the separation margin.

    ``qt = max(0, (min_dist - ζ)/2 - ε)`` (Section 3.3, Algorithm 1 line 718),
    with ζ = shutter width and ε = user radius.  The division by two is the
    paper's "stable location" range: each of the two users may move at most
    half of the gap, so neither seed can swallow the other user's position.

    Returns the (num_users, 2) offset array -- the shape ``batch_simulator``
    adds to the per-user seed positions (``seeds = seeds + offsets``).
    """
    offsets = np.asarray(offsets, dtype=float).reshape(num_users, 2).copy()
    user_list = list(users.values())
    min_dist = float("inf")
    for i in range(num_users):
        for j in range(i + 1, num_users):
            d = float(np.linalg.norm(user_list[i].phy_pos - user_list[j].phy_pos))
            min_dist = min(min_dist, d)
    if min_dist < 1e9 and min_dist > 0:
        qt = max(0.0, (min_dist - SHUTTER_WIDTH) / 2.0 - USER_RADIUS)
        for i in range(num_users):
            norm = float(np.linalg.norm(offsets[i]))
            if norm > qt and norm > 1e-9:
                offsets[i] = offsets[i] * (qt / norm)
    return offsets


def apply_containment_guard(offsets, users, num_users: int, iterations: int = 4):
    """Shrink offsets so every user's CURRENT position stays inside their own
    Voronoi sub-space.

    Why this is needed
    ------------------
    A sub-space is the Voronoi cell of its SEED, and the seed is
    ``position + offset``.  Using the predicted future position as the seed
    therefore moves the cell forward and can leave the user's *current*
    position closer to a neighbour's seed than to their own -- the user starts
    outside their own sub-space and the very next collision check fires.  The
    learned OSP policy avoids this implicitly through its reset penalty; a
    deterministic offset rule has to enforce it explicitly.

    Condition
    ---------
    ``p_i`` is in the Voronoi cell of ``s_i = p_i + d_i`` iff
    ``|d_i| <= |p_i - s_j|`` for all j.  Since
    ``|p_i - s_j| >= |p_i - p_j| - |d_j|``, the sufficient condition

        ``|d_i| + |d_j| <= |p_i - p_j|``   for all i != j

    is enforced by a few Jacobi sweeps of ``|d_i| <- min_j (|p_i-p_j| - |d_j|)``.
    Offsets only ever shrink, so the sweeps are monotone and cheap (no extra
    Voronoi call).
    """
    offs = np.asarray(offsets, dtype=float).reshape(num_users, 2).copy()
    us = list(users.values())
    if num_users < 2:
        return offs
    for _ in range(max(1, iterations)):
        for i in range(num_users):
            lim = np.inf
            for j in range(num_users):
                if i == j:
                    continue
                d_ij = float(np.linalg.norm(us[i].phy_pos - us[j].phy_pos))
                lim = min(lim, d_ij - float(np.linalg.norm(offs[j])))
            lim = max(0.0, float(lim))
            n_i = float(np.linalg.norm(offs[i]))
            if n_i > lim and n_i > 1e-9:
                offs[i] = offs[i] * (lim / n_i)
    return offs

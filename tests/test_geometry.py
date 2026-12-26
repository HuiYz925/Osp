"""Geometry unit tests for physical space, virtual space, and kinematics.

Based on Jeon et al. 2022, Sections 3.2–3.4.
"""

import math
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from shapely.geometry import Point, LineString, Polygon, box

from config.constants import (
    USER_RADIUS,
    SHUTTER_WIDTH,
    USER_WALK_SPEED,
    USER_TURN_SPEED,
    SIM_DT,
    EPISODE_STEPS,
    MEDIUM_ROOM_SIZE,
    VIRTUAL_ROOM_SIZE,
)
from envs.physical_space import PhysicalSpace, _DIRECTION_ANGLES_DEG, _DIRECTION_VECTORS
from envs.virtual_space import VirtualSpace, ExploreMode
from envs.user_kinematics import UserAgent, _angle_diff, _heading_vec


# ============================================================================
# PhysicalSpace tests
# ============================================================================

def test_physical_space_creation():
    """Section 3.2: PhysicalSpace initialises with correct dimensions."""
    ps = PhysicalSpace(width=20.0, height=20.0)
    assert ps.width == 20.0
    assert ps.height == 20.0
    assert ps.walkable_area.area > 0


def test_boundary_collision_interior():
    """User well inside room should not trigger boundary reset."""
    ps = PhysicalSpace(width=20.0, height=20.0)
    pos = Point(10.0, 10.0)
    assert not ps.check_boundary_collision(pos)


def test_boundary_collision_near_wall():
    """User within USER_RADIUS of wall should trigger boundary reset."""
    ps = PhysicalSpace(width=20.0, height=20.0)
    pos = Point(0.3, 10.0)  # 0.3 m from left wall, USER_RADIUS = 0.5
    assert ps.check_boundary_collision(pos)


def test_boundary_collision_far_from_wall():
    """User at distance > USER_RADIUS from all walls is safe."""
    ps = PhysicalSpace(width=20.0, height=20.0)
    pos = Point(2.0, 2.0)  # 2 m from both walls
    assert not ps.check_boundary_collision(pos)


def test_shutter_collision():
    """User touching shutter body should trigger shutter collision."""
    ps = PhysicalSpace(width=20.0, height=20.0)
    # Add a vertical shutter in the middle
    edge = LineString([(10.0, 0.0), (10.0, 20.0)])
    ps.add_shutter(edge)
    # User at exactly the shutter line
    pos = Point(10.0, 10.0)
    assert ps.check_shutter_collision(pos)


def test_shutter_collision_safe_distance():
    """User far from shutter should not trigger collision."""
    ps = PhysicalSpace(width=20.0, height=20.0)
    edge = LineString([(10.0, 0.0), (10.0, 20.0)])
    ps.add_shutter(edge)
    pos = Point(5.0, 10.0)  # 5 m from shutter
    assert not ps.check_shutter_collision(pos)


def test_eight_way_distance_count():
    """Eight-direction distance returns exactly 8 values."""
    ps = PhysicalSpace(width=20.0, height=20.0)
    pos = Point(10.0, 10.0)
    d = ps.compute_eight_way_distances(pos)
    assert len(d) == 8


def test_eight_way_center_symmetric():
    """At room centre, opposite directions have approximately equal distances."""
    ps = PhysicalSpace(width=20.0, height=20.0)
    pos = Point(10.0, 10.0)
    d = ps.compute_eight_way_distances(pos)
    # E (0) vs W (4) should be ~10.0 each
    assert abs(d[0] - 10.0) < 0.5
    assert abs(d[4] - 10.0) < 0.5
    # N (2) vs S (6) should be ~10.0 each
    assert abs(d[2] - 10.0) < 0.5
    assert abs(d[6] - 10.0) < 0.5


def test_eight_way_corner():
    """At bottom-left corner (1,1), W and S distances should be short."""
    ps = PhysicalSpace(width=20.0, height=20.0)
    pos = Point(1.0, 1.0)
    d = ps.compute_eight_way_distances(pos)
    # W (index 4, 180°): distance to left wall ≈ 1.0 m
    assert d[4] < 5.0, f"West distance {d[4]} should be ~1.0"
    # S (index 6, 270°): distance to bottom wall ≈ 1.0 m
    assert d[6] < 5.0, f"South distance {d[6]} should be ~1.0"


def test_obstacle_subtraction():
    """Obstacles should reduce walkable area."""
    ps_no_obs = PhysicalSpace(width=20.0, height=20.0)
    ps_with_obs = PhysicalSpace(width=20.0, height=20.0,
                                obstacles=[(5, 9, 7, 11)])  # 2×2 obstacle
    assert ps_with_obs.walkable_area.area < ps_no_obs.walkable_area.area


def test_subspace_area():
    """Sub-space area uses Shapely polygon.area."""
    ps = PhysicalSpace(width=20.0, height=20.0)
    poly = box(2.0, 2.0, 8.0, 8.0)
    area = ps.compute_subspace_area(poly)
    assert abs(area - 36.0) < 1e-6  # 6×6 = 36


def test_direction_count():
    """Exactly 8 compass directions are defined."""
    assert len(_DIRECTION_ANGLES_DEG) == 8
    assert len(_DIRECTION_VECTORS) == 8


def test_direction_vectors_unit():
    """All 8 direction vectors should be unit vectors."""
    for dx, dy in _DIRECTION_VECTORS:
        assert abs(math.hypot(dx, dy) - 1.0) < 1e-9


def test_remove_shutters_restores_area():
    """After removing shutters, walkable area matches the original."""
    ps = PhysicalSpace(width=20.0, height=20.0)
    original_area = ps.walkable_area.area
    edge = LineString([(10.0, 0.0), (10.0, 20.0)])
    ps.add_shutter(edge)
    assert ps.walkable_area.area < original_area
    ps.remove_shutters()
    assert abs(ps.walkable_area.area - original_area) < 1e-3


# ============================================================================
# VirtualSpace tests
# ============================================================================

def test_virtual_space_creation():
    """Virtual space initialises with correct dimensions."""
    vs = VirtualSpace(width=100.0, height=100.0)
    assert vs.width == 100.0
    assert vs.height == 100.0


def test_large_exploration_target():
    """Large exploration target is 5–15 m from user."""
    vs = VirtualSpace()
    pos = Point(50.0, 50.0)
    target = vs.generate_next_target(pos, (1.0, 0.0), mode="large_exploration")
    dist = pos.distance(target)
    assert 5.0 <= dist <= 15.0 + 1.0  # +1 for boundary avoidance


def test_small_exploration_target():
    """Small exploration target is 2–4 m from user."""
    vs = VirtualSpace()
    pos = Point(50.0, 50.0)
    target = vs.generate_next_target(pos, (1.0, 0.0), mode="small_exploration")
    dist = pos.distance(target)
    assert 2.0 <= dist <= 4.0 + 1.0


def test_idling_target():
    """Idling target is ~0.5 m straight ahead."""
    vs = VirtualSpace()
    pos = Point(50.0, 50.0)
    target = vs.generate_next_target(pos, (1.0, 0.0), mode="idling")
    dist = pos.distance(target)
    assert abs(dist - 0.5) < 0.1


def test_target_reached():
    """Target within 0.3 m is considered reached."""
    vs = VirtualSpace()
    pos = Point(10.0, 10.0)
    target = Point(10.2, 10.2)
    d = pos.distance(target)
    reached = d < 0.3
    assert reached == vs.is_target_reached(pos, target)


def test_target_not_reached():
    """Target > 0.3 m away is not reached."""
    vs = VirtualSpace()
    pos = Point(10.0, 10.0)
    target = Point(15.0, 15.0)
    assert not vs.is_target_reached(pos, target)


def test_mixed_exploration_phase2():
    """Phase 2 mixed exploration only uses small + large modes."""
    vs = VirtualSpace()
    modes = vs.sample_mode_sequence(phase="phase2")
    assert len(modes) > 0
    for m in modes:
        assert m in (ExploreMode.SMALL_EXPLORATION, ExploreMode.LARGE_EXPLORATION)


def test_mixed_exploration_phase3():
    """Phase 3 includes idling as well."""
    vs = VirtualSpace()
    modes = vs.sample_mode_sequence(phase="phase3")
    assert len(modes) > 0
    mode_types = set(modes)
    assert len(mode_types) == 1  # all same mode in one cycle


# ============================================================================
# UserAgent tests
# ============================================================================

def test_user_agent_creation():
    """UserAgent initialises with correct state."""
    ua = UserAgent(
        name="test_user",
        init_phy_pos=(10.0, 10.0),
        init_phy_heading=0.0,
        init_vir_pos=(50.0, 50.0),
        init_vir_heading=0.0,
    )
    assert ua.name == "test_user"
    assert np.allclose(ua.phy_pos, [10.0, 10.0])
    assert ua.phy_heading == 0.0


def test_user_step_walk():
    """After one step, physical position moves forward by walk_speed * dt."""
    ua = UserAgent("u1", (0.0, 0.0), 0.0, (0.0, 0.0), 0.0)
    ua.curvature_gain = float("inf")  # no curvature
    ua.trans_gain = 1.0
    ua.rot_gain = 1.0
    ua.step()
    # heading 0 = +x direction
    expected_x = USER_WALK_SPEED * SIM_DT
    assert abs(ua.phy_pos[0] - expected_x) < 1e-6
    assert abs(ua.phy_pos[1] - 0.0) < 1e-6


def test_user_translation_gain():
    """Virtual displacement = physical displacement × trans_gain."""
    ua = UserAgent("u1", (0.0, 0.0), 0.0, (0.0, 0.0), 0.0)
    ua.curvature_gain = float("inf")
    ua.trans_gain = 1.2
    ua.rot_gain = 1.0
    ua.step()
    physical_step = USER_WALK_SPEED * SIM_DT
    assert abs(ua.vir_walk_distance - physical_step * 1.2) < 1e-6


def test_user_reset_triggers():
    """Triggering a reset increases cumulative reset counter."""
    ua = UserAgent("u1", (0.0, 0.0), 0.0, (0.0, 0.0), 0.0)
    assert ua.cumulative_resets == 0
    assert not ua.is_resetting
    ua.trigger_reset(math.pi, "boundary")
    assert ua.cumulative_resets == 1
    assert ua.cumulative_boundary_resets == 1
    assert ua.is_resetting


def test_gain_clamping():
    """Gains are clamped to imperceptible ranges."""
    assert UserAgent.clamp_trans_gain(2.0) == 1.26
    assert UserAgent.clamp_trans_gain(0.5) == 0.86
    assert UserAgent.clamp_rot_gain(2.0) == 1.24
    assert UserAgent.clamp_rot_gain(0.3) == 0.67
    assert UserAgent.clamp_curvature_radius(3.0) == 7.5


def test_state_vector_dimensions():
    """Physical state = 12, Virtual state = 11, Full = 23."""
    ua = UserAgent("u1", (0.0, 0.0), 0.0, (0.0, 0.0), 0.0)
    phy = ua.physical_state_vector()
    assert len(phy) == 12
    vir = ua.virtual_state_vector()
    assert len(vir) == 11
    full = ua.full_state_vector()
    assert len(full) == 23


def test_angle_diff():
    """Angle difference helper returns shortest signed difference."""
    assert abs(_angle_diff(0.0, math.pi / 2)) - math.pi / 2 < 1e-6
    assert abs(_angle_diff(math.pi * 1.5, 0.0)) - math.pi / 2 < 1e-6

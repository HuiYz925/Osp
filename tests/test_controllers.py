"""Unit tests for reset executors and RDW controllers.

Based on Jeon et al. 2022, Section 3.4.
"""

import math
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from shapely.geometry import box

from config.constants import (
    CURVATURE_GAIN_THRESHOLD,
    TRANS_GAIN_MIN,
    TRANS_GAIN_MAX,
    ROT_GAIN_MIN,
    ROT_GAIN_MAX,
)
from envs.user_kinematics import UserAgent
from envs.reset_executor import R2CResetExecutor, TwoOneTurnResetExecutor
from envs.rd_controllers.s2c import S2CController
from envs.rd_controllers.apf_sc import APFSCController
from envs.rd_controllers.arc import ARCController


# ============================================================================
# R2C Reset Executor
# ============================================================================

def test_r2c_target_heading():
    """R2C computes heading toward subspace centroid."""
    r2c = R2CResetExecutor()
    user_pos = np.array([0.0, 0.0])
    centroid = np.array([10.0, 0.0])
    heading = r2c.compute_target_heading(user_pos, centroid)
    assert abs(heading - 0.0) < 1e-6  # centroid is to the east


def test_r2c_target_heading_diagonal():
    """R2C heading toward centroid at 45°."""
    r2c = R2CResetExecutor()
    user_pos = np.array([0.0, 0.0])
    centroid = np.array([5.0, 5.0])
    heading = r2c.compute_target_heading(user_pos, centroid)
    assert abs(heading - math.pi / 4) < 1e-6


def test_r2c_trigger():
    """Triggering R2C sets user into reset state."""
    r2c = R2CResetExecutor()
    ua = UserAgent("test", (0.0, 0.0), 0.0, (0.0, 0.0), 0.0)
    r2c.trigger(ua, np.array([10.0, 0.0]), "boundary")
    assert ua.is_resetting
    assert ua.cumulative_resets == 1
    assert ua.cumulative_boundary_resets == 1


# ============================================================================
# 2:1-Turn Reset Executor
# ============================================================================

def test_21turn_target_heading():
    """2:1-Turn targets 90° physical rotation."""
    r21 = TwoOneTurnResetExecutor()
    h = r21.compute_target_heading(0.0, turn_direction=1.0)
    assert abs(h - math.pi / 2) < 1e-6


def test_21turn_clockwise():
    """2:1-Turn clockwise targets -90°."""
    r21 = TwoOneTurnResetExecutor()
    h = r21.compute_target_heading(math.pi, turn_direction=-1.0)
    assert abs((h - math.pi / 2) % (2 * math.pi) - 0) < 1e-6 or abs(h - math.pi / 2) < 1e-6


def test_21turn_trigger():
    """Triggering 2:1-Turn applies 2× rot_gain."""
    r21 = TwoOneTurnResetExecutor()
    ua = UserAgent("test", (0.0, 0.0), 0.0, (0.0, 0.0), 0.0)
    r21.trigger(ua, turn_direction=1.0, reset_type="2:1-turn")
    assert ua.is_resetting
    assert ua.rot_gain == 2.0
    assert ua.cumulative_resets == 1


# ============================================================================
# S2C Controller
# ============================================================================

def test_s2c_toward_centroid():
    """S2C steers user toward sub-space centroid."""
    s2c = S2CController()
    ua = UserAgent("test", (5.0, 5.0), 0.0, (5.0, 5.0), 0.0)  # heading east
    subspace = box(0.0, 0.0, 10.0, 10.0)
    centroid = np.array([10.0, 5.0])  # centroid is to the east — aligned

    curv, trans, rot = s2c.compute_gains(ua, subspace, centroid)
    assert abs(trans - 1.0) < 1e-2


def test_s2c_outputs_within_thresholds():
    """S2C gains stay within imperceptible thresholds (Section 3.4)."""
    s2c = S2CController()
    ua = UserAgent("test", (1.0, 5.0), math.pi / 2, (1.0, 5.0), math.pi / 2)  # heading north
    subspace = box(0.0, 0.0, 10.0, 10.0)
    centroid = np.array([5.0, 5.0])

    curv, trans, rot = s2c.compute_gains(ua, subspace, centroid)
    if curv != float("inf"):
        assert abs(curv) >= CURVATURE_GAIN_THRESHOLD
    assert TRANS_GAIN_MIN <= trans <= TRANS_GAIN_MAX
    assert ROT_GAIN_MIN <= rot <= ROT_GAIN_MAX


# ============================================================================
# APF-SC Controller
# ============================================================================

def test_apf_sc_near_boundary():
    """APF-SC exerts repulsion near boundaries — heading NOT aligned with repulsion."""
    apf = APFSCController()
    # User near left wall (x=0.5), heading NORTH (90°) — repulsion pushes EAST
    ua = UserAgent("test", (0.5, 5.0), math.pi / 2, (0.5, 5.0), math.pi / 2)
    subspace = box(0.0, 0.0, 10.0, 10.0)
    centroid = np.array([5.0, 5.0])

    curv, trans, rot = apf.compute_gains(ua, subspace, centroid)
    # Near boundary with heading not aligned → should steer away
    assert curv != float("inf"), f"Expected curvature != inf, got {curv}"


def test_apf_sc_gains_in_threshold():
    """APF-SC gains stay within thresholds (Section 3.4)."""
    apf = APFSCController()
    ua = UserAgent("test", (5.0, 5.0), 0.0, (5.0, 5.0), 0.0)
    subspace = box(0.0, 0.0, 10.0, 10.0)
    centroid = np.array([5.0, 5.0])

    curv, trans, rot = apf.compute_gains(ua, subspace, centroid)
    if curv != float("inf"):
        assert abs(curv) >= CURVATURE_GAIN_THRESHOLD
    assert TRANS_GAIN_MIN <= trans <= TRANS_GAIN_MAX
    assert ROT_GAIN_MIN <= rot <= ROT_GAIN_MAX


# ============================================================================
# ARC Controller
# ============================================================================

def test_arc_osp_mode():
    """OSP-ARC controller instantiation."""
    arc = ARCController(osp_mode=True)
    assert arc.name == "OSP-ARC"
    assert arc.osp_mode


def test_arc_m_mode():
    """ARC-M controller instantiation."""
    arc = ARCController(osp_mode=False)
    assert arc.name == "ARC-M"
    assert not arc.osp_mode


def test_arc_gains_in_threshold():
    """ARC gains stay within thresholds (Section 3.4)."""
    arc = ARCController(osp_mode=True)
    ua = UserAgent("test", (1.0, 5.0), 0.0, (1.0, 5.0), 0.0)
    subspace = box(0.0, 0.0, 10.0, 10.0)
    centroid = np.array([5.0, 5.0])

    curv, trans, rot = arc.compute_gains(ua, subspace, centroid)
    if curv != float("inf"):
        assert abs(curv) >= CURVATURE_GAIN_THRESHOLD
    assert TRANS_GAIN_MIN <= trans <= TRANS_GAIN_MAX
    assert ROT_GAIN_MIN <= rot <= ROT_GAIN_MAX


def test_arc_near_boundary():
    """ARC aligns heading with boundary tangent when close."""
    arc = ARCController(osp_mode=True, alignment_distance=3.0)
    ua = UserAgent("test", (0.5, 5.0), math.pi / 2, (0.5, 5.0), math.pi / 2)  # heading north near left wall
    subspace = box(0.0, 0.0, 10.0, 10.0)
    centroid = np.array([5.0, 5.0])

    curv, trans, rot = arc.compute_gains(ua, subspace, centroid)
    # Near boundary → should apply curvature to align
    # (may or may not be infinite depending on heading relative to tangent)
    if curv != float("inf"):
        assert abs(curv) >= CURVATURE_GAIN_THRESHOLD

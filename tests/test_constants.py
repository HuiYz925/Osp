"""Test suite for verifying all constants match the paper values exactly.

Based on Jeon et al. 2022, "Dynamic Optimal Space Partitioning for
Redirected Walking in Multi-User Environment", ACM TOG (SIGGRAPH 2022).

Every test is annotated with its paper source.
"""

import math
import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import config.constants as C


# ============================================================================
# Section 3.2 — Physical & User Parameters
# ============================================================================

def test_user_radius():
    """Section 3.2: User collision radius ε = 0.5 m."""
    assert C.USER_RADIUS == 0.5, f"Expected 0.5, got {C.USER_RADIUS}"


def test_shutter_width():
    """Section 3.2: Shutter width ζ = 0.5 m."""
    assert C.SHUTTER_WIDTH == 0.5, f"Expected 0.5, got {C.SHUTTER_WIDTH}"


# ============================================================================
# Section 3.4 — Kinematics & Simulation
# ============================================================================

def test_user_walk_speed():
    """Section 3.4: User straight-line walk speed = 1.0 m/s."""
    assert C.USER_WALK_SPEED == 1.0, f"Expected 1.0, got {C.USER_WALK_SPEED}"


def test_user_turn_speed():
    """Section 3.4: User rotation speed = 90.0 deg/s."""
    assert C.USER_TURN_SPEED == 90.0, f"Expected 90.0, got {C.USER_TURN_SPEED}"


def test_sim_fps():
    """Section 3.4: Simulation frame rate = 90 Hz."""
    assert C.SIM_FPS == 90, f"Expected 90, got {C.SIM_FPS}"


def test_episode_steps():
    """Section 3.4: Episode steps = 16200 (3 min × 90 Hz)."""
    assert C.EPISODE_STEPS == 16200, f"Expected 16200, got {C.EPISODE_STEPS}"


def test_sim_dt():
    """Section 3.4: dt = 1 / 90 ≈ 0.01111."""
    assert abs(C.SIM_DT - 1.0 / 90.0) < 1e-9, f"SIM_DT mismatch: {C.SIM_DT}"


# ============================================================================
# Section 3.4 — Gain Thresholds
# ============================================================================

def test_curvature_threshold():
    """Section 3.4: Curvature radius threshold = 7.5 m."""
    assert C.CURVATURE_GAIN_THRESHOLD == 7.5


def test_trans_gain_bounds():
    """Section 3.4: Translation gain ∈ [0.86, 1.26]."""
    assert C.TRANS_GAIN_MIN == 0.86
    assert C.TRANS_GAIN_MAX == 1.26


def test_rot_gain_bounds():
    """Section 3.4: Rotation gain ∈ [0.67, 1.24]."""
    assert C.ROT_GAIN_MIN == 0.67
    assert C.ROT_GAIN_MAX == 1.24


# ============================================================================
# Section 3.3 — Reward Function (Equations 4, 5, 7)
# ============================================================================

def test_reward_constants():
    """Section 3.3: Verify all reward weights match paper.

    R₀ is the one deliberate deviation: the paper uses 10, we use 0 as a
    baseline subtraction so the reset term is not 2% of the return (see the
    comment in config/constants.py).  Every policy-relevant weight is
    unchanged.
    """
    assert C.REWARD_BASE == 0.0,            f"REWARD_BASE: {C.REWARD_BASE}"
    assert C.REWARD_WALK_WEIGHT == 0.9,    f"REWARD_WALK_WEIGHT: {C.REWARD_WALK_WEIGHT}"
    assert C.PENALTY_BOUNDARY_WEIGHT == 200.0, f"PENALTY_BOUNDARY_WEIGHT: {C.PENALTY_BOUNDARY_WEIGHT}"
    assert C.PENALTY_SHUTTER_WEIGHT == 140.0,  f"PENALTY_SHUTTER_WEIGHT: {C.PENALTY_SHUTTER_WEIGHT}"
    assert C.PENALTY_FAIRNESS_WEIGHT == 10.0,  f"PENALTY_FAIRNESS_WEIGHT: {C.PENALTY_FAIRNESS_WEIGHT}"


# ============================================================================
# Table 1 — RL Hyper-parameters
# ============================================================================

def test_rl_hyperparams():
    """Table 1: Verify every RL hyper-parameter matches the paper."""
    assert C.RL_GAMMA == 0.99
    assert C.RL_TAU == 0.005
    assert C.RL_BATCH_SIZE == 2048
    assert C.RL_LR == 3e-4
    assert C.FC_LAYERS == 4
    assert C.FC_HIDDEN_DIM == 128
    assert C.LSTM_SEQ_LEN == 64
    assert C.LSTM_HIDDEN_DIM == 128
    assert C.TOTAL_TRAIN_STEPS == 162_000_000
    assert C.ACTIVATION == "swish"
    assert C.SWISH_BETA == 1.0


# ============================================================================
# Section 3.5 + Table 2 — Curriculum Learning
# ============================================================================

def test_curriculum_params():
    """Section 3.5: Curriculum phase counts."""
    assert C.TOTAL_TRAIN_EPISODES == 10_000
    assert C.CURRICULUM_PHASE_EPISODES == 2_500


# ============================================================================
# Section 4.1 — Room Parameters
# ============================================================================

def test_room_sizes():
    """Section 4.1: Room size constants."""
    assert C.TINY_ROOM_SIZE == 6.0
    assert C.SMALL_ROOM_SIZE == 10.0
    assert C.MEDIUM_ROOM_SIZE == 20.0
    assert C.LARGE_ROOM_SIZE == 30.0
    assert C.VIRTUAL_ROOM_SIZE == 100.0
    assert C.TINY_ROOM_MAX_USERS == 2
    assert C.SMALL_ROOM_MAX_USERS == 3
    assert C.MEDIUM_ROOM_MAX_USERS == 10
    assert C.LARGE_ROOM_MAX_USERS == 10


# ============================================================================
# Derived Dimensions
# ============================================================================

def test_state_dimensions():
    """Verify derived observation-space dimensions are internally consistent."""
    assert C.PHYSICAL_STATE_DIM == 12    # pos(2) + heading(1) + 8-dir(8) + area(1)
    assert C.VIRTUAL_STATE_DIM == 11     # pos(2) + heading(1) + 8-dir(8)
    assert C.STATE_DIM_PER_USER == 23    # 12 + 11
    assert C.ACTION_DIM_PER_USER == 2    # x, y offset
    assert C.LINEAR_INPUT_DIM == C.LSTM_HIDDEN_DIM


def test_replay_min_size():
    """Replay minimum size = 10 × batch_size."""
    assert C.REPLAY_MIN_SIZE == 10 * C.RL_BATCH_SIZE


def test_room_user_map():
    """Room-user mapping is consistent."""
    assert C.ROOM_USER_MAP[C.TINY_ROOM_SIZE] == C.TINY_ROOM_MAX_USERS
    assert C.ROOM_USER_MAP[C.SMALL_ROOM_SIZE] == C.SMALL_ROOM_MAX_USERS
    assert C.ROOM_USER_MAP[C.MEDIUM_ROOM_SIZE] == C.MEDIUM_ROOM_MAX_USERS
    assert C.ROOM_USER_MAP[C.LARGE_ROOM_SIZE] == C.LARGE_ROOM_MAX_USERS


# ============================================================================
# Experiment Constants
# ============================================================================

def test_experiment_config():
    """Section 4.1: Experiment run count and user gradients."""
    assert C.EXPERIMENT_RUNS == 100
    assert C.USER_COUNTS_GRADIENT == (2, 3, 5, 7, 10)


def test_comparison_methods():
    """Verify all 8 comparison methods are present."""
    assert len(C.COMPARISON_METHODS) == 8
    assert "OSP-S2C" in C.COMPARISON_METHODS
    assert "OSP-APF-SC" in C.COMPARISON_METHODS
    assert "OSP-ARC" in C.COMPARISON_METHODS
    assert "UP-S2C" in C.COMPARISON_METHODS
    assert "UP-APF-SC" in C.COMPARISON_METHODS


def test_e3_obstacles():
    """E3 obstacles are correctly specified (4 × 1x2m rectangles)."""
    assert len(C.E3_OBSTACLES) == 4
    for ox, oy, ow, oh in C.E3_OBSTACLES:
        # Each obstacle is 1×2 m
        assert abs(ow - ox - 2.0) < 1e-9, f"Expected width 2m, got {ow - ox}"
        assert abs(oh - oy - 1.0) < 1e-9, f"Expected height 1m, got {oh - oy}"

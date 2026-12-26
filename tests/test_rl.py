"""Unit tests for RL environment, networks, and replay buffer.

Based on Jeon et al. 2022, Section 3.3, Table 1.
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from config.constants import (
    LSTM_SEQ_LEN,
    STATE_DIM_PER_USER,
    ACTION_DIM_PER_USER,
    EPISODE_STEPS,
    RL_BATCH_SIZE,
    RL_GAMMA,
    RL_TAU,
    RL_LR,
    REWARD_BASE,
    REWARD_WALK_WEIGHT,
    PENALTY_BOUNDARY_WEIGHT,
    PENALTY_SHUTTER_WEIGHT,
    PENALTY_FAIRNESS_WEIGHT,
    REWARD_SCALE,
)


# ============================================================================
# OSP Gym Environment tests
# ============================================================================

def test_env_creation():
    """Environment creates with correct observation/action spaces."""
    from rl.osp_gym_env import OSPGymEnv
    env = OSPGymEnv(num_users=2, room_size=10.0)
    assert env.observation_space.shape == (LSTM_SEQ_LEN, STATE_DIM_PER_USER * 2)
    assert env.action_space.shape == (ACTION_DIM_PER_USER * 2,)


def test_env_reset():
    """After reset, observation has correct shape."""
    from rl.osp_gym_env import OSPGymEnv
    env = OSPGymEnv(num_users=2, room_size=10.0)
    obs, info = env.reset(seed=42)
    assert obs.shape == (LSTM_SEQ_LEN, STATE_DIM_PER_USER * 2)
    assert obs.dtype == np.float64


def test_env_step():
    """Single step produces valid output shapes."""
    from rl.osp_gym_env import OSPGymEnv
    env = OSPGymEnv(num_users=2, room_size=10.0)
    env.reset(seed=42)
    action = np.zeros(ACTION_DIM_PER_USER * 2, dtype=np.float64)
    obs, reward, terminated, truncated, info = env.step(action)
    assert obs.shape == (LSTM_SEQ_LEN, STATE_DIM_PER_USER * 2)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)


def test_env_reward_no_reset():
    """Without resets, reward follows Equation 3 — use larger room to avoid unintended collisions."""
    from rl.osp_gym_env import OSPGymEnv
    env = OSPGymEnv(num_users=2, room_size=30.0)  # 30×30 m gives ample space
    env.reset(seed=42)
    action = np.zeros(env.action_dim, dtype=np.float64)
    _, reward, _, _, info = env.step(action)
    # Equation 3: reward = (ω_b * total_walk + R₀) × REWARD_SCALE
    total_walk = info["total_walk"]
    expected = (REWARD_WALK_WEIGHT * total_walk + REWARD_BASE) * REWARD_SCALE
    assert abs(reward - expected) < 1e-6, f"reward={reward} != expected={expected}"


def test_env_action_constraint():
    """Action offset constraint prevents sub-space overlap."""
    from rl.osp_gym_env import OSPGymEnv
    env = OSPGymEnv(num_users=2, room_size=10.0)
    env.reset(seed=42)
    env.users["user_0"].phy_pos = np.array([5.0, 5.0])
    env.users["user_1"].phy_pos = np.array([5.1, 5.0])  # very close

    # Large action should be clamped
    raw = np.ones(env.action_dim, dtype=np.float64)  # max offsets
    constrained = env._apply_offset_constraint(raw)
    # Should be much smaller than the unscaled max
    assert np.max(np.abs(constrained)) < 2.0


def test_env_multiple_steps():
    """Multiple steps terminate after EPISODE_STEPS."""
    from rl.osp_gym_env import OSPGymEnv
    env = OSPGymEnv(num_users=2, room_size=10.0)
    env.reset(seed=42)
    for _ in range(50):
        action = np.zeros(env.action_dim, dtype=np.float64)
        _, _, terminated, _, _ = env.step(action)
        if terminated:
            break
    # Should not terminate after only 50 steps (16200 total)
    assert not terminated


def test_env_info_keys():
    """Info dict contains all expected keys."""
    from rl.osp_gym_env import OSPGymEnv
    env = OSPGymEnv(num_users=2, room_size=10.0)
    env.reset(seed=42)
    action = np.zeros(env.action_dim, dtype=np.float64)
    _, _, _, _, info = env.step(action)
    assert "total_resets" in info
    assert "boundary_resets" in info
    assert "shutter_resets" in info
    assert "total_walk" in info
    assert "step" in info


# ============================================================================
# State vector tests
# ============================================================================

def test_state_vector_shape():
    """State vector has correct dimension."""
    from rl.osp_gym_env import OSPGymEnv
    env = OSPGymEnv(num_users=3, room_size=20.0)
    env.reset(seed=42)
    state = env._build_state_vector()
    assert len(state) == STATE_DIM_PER_USER * 3  # 23 * 3 = 69

"""
Global constants for OSP-RDW Exact Reproduction.

Based on Jeon et al. 2022, "Dynamic Optimal Space Partitioning for
Redirected Walking in Multi-User Environment", ACM TOG (SIGGRAPH 2022).

Every constant is annotated with its paper source (section / table / equation).
**DO NOT MODIFY ANY VALUE** without corresponding paper evidence.
"""

import math

# ============================================================================
# Physical & User Parameters  (Section 3.2)
# ============================================================================

#: User body collision radius (m), denoted ε in the paper.  Section 3.2.
USER_RADIUS: float = 0.5

#: Virtual shutter width (m), denoted ζ in the paper.  Section 3.2.
SHUTTER_WIDTH: float = 0.5

#: User straight-line walking speed (m/s).  Section 3.4.
USER_WALK_SPEED: float = 1.0

#: User in-place rotation speed (deg/s).  Section 3.4.
USER_TURN_SPEED: float = 90.0

#: Simulation frame rate (Hz) — 1 frame = 1 time step.  Section 3.4.
SIM_FPS: int = 90

#: Total steps per episode (3 minutes @ 90 Hz = 16200).  Section 3.4.
EPISODE_STEPS: int = 16200

#: Time per simulation step (s).
SIM_DT: float = 1.0 / SIM_FPS   # ≈ 0.01111 s/step


# ============================================================================
# Redirection Gain Detection Thresholds  (Section 3.4)
# ============================================================================

#: Curvature radius threshold (m) — radii below this are detectable.
CURVATURE_GAIN_THRESHOLD: float = 7.5

#: Translation gain lower bound.  Section 3.4.
TRANS_GAIN_MIN: float = 0.86

#: Translation gain upper bound.  Section 3.4.
TRANS_GAIN_MAX: float = 1.26

#: Rotation gain lower bound.  Section 3.4.
ROT_GAIN_MIN: float = 0.67

#: Rotation gain upper bound.  Section 3.4.
ROT_GAIN_MAX: float = 1.24


# ============================================================================
# Reward Function Weights  (Equations 4, 5, 7)
# ============================================================================

#: Constant base reward R₀.  Section 3.3.
#:
#: Set to 0 instead of the paper's 10 (2026-11-07).  R₀ contributes
#: ω_b·walk + R₀ *almost* every step regardless of the action, so it inflates
#: Q by two orders of magnitude while adding almost no policy-dependent
#: signal: with the paper's R₀ the reset term (the only thing the policy can
#: influence) is ≈2% of the return.  The paper needed 10⁴ episodes / 1.6·10⁸
#: steps to resolve that 2%; we can afford ~10² episodes / 3·10⁶ steps.
#: Removing the constant is variance reduction (standard baseline
#: subtraction) — resetting still costs R₀ + walking on that step, and every
#: term still points the policy at "fewer resets".
REWARD_BASE: float = 0.0

#: Walking reward weight ω_b.  Section 3.3, Equation 4.
REWARD_WALK_WEIGHT: float = 0.9

#: Boundary-reset penalty weight ω_k.  Section 3.3, Equation 5.
PENALTY_BOUNDARY_WEIGHT: float = 200.0

#: Shutter-reset penalty weight ω_h.  Section 3.3, Equation 5.
PENALTY_SHUTTER_WEIGHT: float = 140.0

#: Fairness-deviation penalty weight ω_d.  Section 3.3, Equation 7.
PENALTY_FAIRNESS_WEIGHT: float = 10.0

#: Global reward multiplier.  The paper's absolute scale (R₀ = 10/step)
#: puts Q at ≈1000, which Adam (lr 3e-4) fits very slowly in the ~10⁵
#: updates we can afford on one laptop GPU.  Scaling every reward by the
#: same positive constant leaves the optimal policy unchanged (it also
#: rescales the entropy temperature, which is auto-tuned), so this is a
#: numerical-conditioning choice, not a change to the paper's objective.
REWARD_SCALE: float = 0.1


# ============================================================================
# Reinforcement Learning Hyper-parameters  (Table 1)
# ============================================================================

#: Discount factor γ.  Table 1.
RL_GAMMA: float = 0.99

#: Soft-update coefficient τ for target networks.  Table 1.
RL_TAU: float = 0.005

#: Batch size for training.  Table 1.
RL_BATCH_SIZE: int = 2048

#: Initial learning rate (Adam).  Table 1.
RL_LR: float = 3e-4

#: Number of fully-connected layers in Actor & Critic.  Table 1.
FC_LAYERS: int = 4

#: Hidden units per FC layer.  Table 1.
FC_HIDDEN_DIM: int = 128

#: LSTM input sequence length.  Table 1.
LSTM_SEQ_LEN: int = 64

#: LSTM hidden-state dimension.  Table 1.
LSTM_HIDDEN_DIM: int = 128

#: Total training steps (162 million).  Table 1.
TOTAL_TRAIN_STEPS: int = 162_000_000

#: Env steps between SAC gradient updates.
#: Original VirtualShutter3.yaml: steps_per_update: 10.0.
TRAIN_UPDATE_INTERVAL: int = 10

#: Activation function name.  Table 1 specifies Swish (β=1.0).
ACTIVATION: str = "swish"

#: Swish activation β parameter.  Table 1.
SWISH_BETA: float = 1.0


# ============================================================================
# Curriculum Learning  (Section 3.5 + Table 2)
# ============================================================================

#: Total training episodes across all curriculum phases.
TOTAL_TRAIN_EPISODES: int = 10_000

#: Episodes per curriculum phase (4 phases × 2500).
CURRICULUM_PHASE_EPISODES: int = 2_500


# ============================================================================
# Experiment Room Parameters  (Section 4.1)
# ============================================================================

#: Tiny room: 6×6 m, max 2 users.  Section 4.1.
TINY_ROOM_SIZE: float = 6.0
TINY_ROOM_MAX_USERS: int = 2

#: Small room: 10×10 m, max 3 users.  Section 4.1.
SMALL_ROOM_SIZE: float = 10.0
SMALL_ROOM_MAX_USERS: int = 3

#: Medium room: 20×20 m, max 10 users.  Section 4.1.
MEDIUM_ROOM_SIZE: float = 20.0
MEDIUM_ROOM_MAX_USERS: int = 10

#: Large room: 30×30 m, max 10 users.  Section 4.1.
LARGE_ROOM_SIZE: float = 30.0
LARGE_ROOM_MAX_USERS: int = 10

#: Virtual room: 100×100 m.  Section 4.1.
VIRTUAL_ROOM_SIZE: float = 100.0


# ============================================================================
# Virtual Path / Exploration Parameters  (Section 3.4, Azmandian 2016)
# ============================================================================

#: Small exploration target distance range (m).  Azmandian 2016 RDW Toolkit.
SMALL_EXPLORE_DIST_MIN: float = 2.0
SMALL_EXPLORE_DIST_MAX: float = 4.0

#: Large exploration target distance range (m).  Azmandian 2016 RDW Toolkit.
LARGE_EXPLORE_DIST_MIN: float = 5.0
LARGE_EXPLORE_DIST_MAX: float = 15.0

#: Idling target distance (m) — target placed 0.5 m ahead.  Azmandian 2016.
IDLING_TARGET_DIST: float = 0.5

#: Target boundary margin (m) — targets must be ≥ 1m from virtual edges.
TARGET_BOUNDARY_MARGIN: float = 1.0

#: Target-reached threshold (m).  Azmandian 2016.
TARGET_REACHED_THRESHOLD: float = 0.3

#: Number of targets collected before mode switch (mixed exploration).
#  Phase 2: 3–5; Phase 4: 2–6.
MIXED_SWITCH_TARGETS_MIN: int = 3
MIXED_SWITCH_TARGETS_MAX: int = 5
MIXED_SWITCH_TARGETS_MIN_P4: int = 2
MIXED_SWITCH_TARGETS_MAX_P4: int = 6


# ============================================================================
# Voronoi Partitioning Parameters  (Section 3.2)
# ============================================================================

#: Lloyd relaxation max iterations (uniform partitioning).
LLOYD_MAX_ITERATIONS: int = 100

#: Lloyd relaxation convergence threshold (seed displacement in m).
LLOYD_CONVERGENCE_THRESHOLD: float = 1e-3


# ============================================================================
# Replay Buffer  (Table 1 / Section 3.5)
# ============================================================================

#: Sequence replay buffer capacity (steps).
#: Original VirtualShutter3.yaml: buffer_size: 204800 (not 1M).
REPLAY_BUFFER_CAPACITY: int = 204_800

#: Minimum buffer size before training starts.
REPLAY_MIN_SIZE: int = 10 * RL_BATCH_SIZE  # = 20,480


# ============================================================================
# Experiment Execution  (Section 4.1)
# ============================================================================

#: Number of independent runs per experiment configuration.  Section 4.1.
EXPERIMENT_RUNS: int = 100

#: User count gradient for experiments.  Section 4.1.
USER_COUNTS_GRADIENT: tuple = (2, 3, 5, 7, 10)

#: Room size mapping to max users for each experiment.
ROOM_USER_MAP: dict = {
    TINY_ROOM_SIZE: 2,
    SMALL_ROOM_SIZE: 3,
    MEDIUM_ROOM_SIZE: 10,
    LARGE_ROOM_SIZE: 10,
}

#: Obstacles for E3: 4 rectangles (2×1 m, width × height) symmetrically
#  placed in 20×20 room.  Section 4.1 (Experiment 3 description).
E3_OBSTACLES: list = [
    # (minx, miny, maxx, maxy) — 2 m wide × 1 m tall rectangles
    (4.5, 9.5, 6.5, 10.5),     # upper-left
    (13.5, 9.5, 15.5, 10.5),   # upper-right
    (4.5, 5.0, 6.5, 6.0),      # lower-left
    (13.5, 5.0, 15.5, 6.0),    # lower-right
]


# ============================================================================
# Observation Space Dimensions  (derived from Section 3.3)
# ============================================================================

#: Physical-state dimension per user per frame.
#  pos(2) + heading(1) + 8-way distances(8) + sub-space area(1) = 12
PHYSICAL_STATE_DIM: int = 12

#: Virtual-state dimension per user per frame.
#  pos(2) + heading(1) + 8-way distances(8) = 11
VIRTUAL_STATE_DIM: int = 11

#: Total state dimension per user per frame.
STATE_DIM_PER_USER: int = PHYSICAL_STATE_DIM + VIRTUAL_STATE_DIM  # = 23


# ============================================================================
# Action Space  (Section 3.3)
# ============================================================================

#: Action dimension per user (x, y offset).
ACTION_DIM_PER_USER: int = 2


# ============================================================================
# Derived / Convenience Constants
# ============================================================================

#: Swish function (silu in PyTorch — identical when β=1.0).
#  PyTorch's ``F.silu`` is exactly Swish with β=1.0.

#: LSTM expects (seq_len, batch, input_dim) when batch_first=False.
#: Linear layer input dim = LSTM_HIDDEN_DIM (last hidden state).
LINEAR_INPUT_DIM: int = LSTM_HIDDEN_DIM


# ============================================================================
# Comparison Methods  (for experiment labels)
# ============================================================================

COMPARISON_METHODS: list = [
    "UP-S2C",
    "UP-APF-SC",
    "S2C",
    "APF-SC",
    "ARC-M",
    "OSP-S2C",
    "OSP-APF-SC",
    "OSP-ARC",
]

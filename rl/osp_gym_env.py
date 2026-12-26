"""OSP Gym-compatible reinforcement learning environment.

Section 3.3 of Jeon et al. 2022.
Implements the OSP MDP with Voronoi-based dynamic partitioning,
state-window management, action-offset clipping, and reward computation
per Equations 3–7 and Algorithm 1.

NOTE: Uses a minimal Env base class to avoid external gym dependency
while maintaining full API compatibility.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import numpy as np
from shapely.geometry import Point, Polygon

from config.constants import (
    SIM_DT,
    EPISODE_STEPS,
    USER_RADIUS,
    SHUTTER_WIDTH,
    USER_WALK_SPEED,
    USER_TURN_SPEED,
    LSTM_SEQ_LEN,
    STATE_DIM_PER_USER,
    ACTION_DIM_PER_USER,
    REWARD_BASE,
    REWARD_WALK_WEIGHT,
    PENALTY_BOUNDARY_WEIGHT,
    PENALTY_SHUTTER_WEIGHT,
    PENALTY_FAIRNESS_WEIGHT,
    REWARD_SCALE,
)
from envs.physical_space import PhysicalSpace
from envs.virtual_space import VirtualSpace
from envs.user_kinematics import UserAgent, RESET_GRACE_FRAMES
from envs.reset_executor import R2CResetExecutor
from envs.rd_controllers.base_controller import BaseRDController
from envs.rd_controllers.s2c import S2CController
from partitioning.voronoi_partitioner import VoronoiPartitioner

logger = logging.getLogger(__name__)


# =============================================================================
# Minimal gym-compatible base classes
# =============================================================================

class BoxSpace:
    """Minimal replacement for gym.spaces.Box."""

    def __init__(self, low, high, shape, dtype=np.float64):
        self.low = low
        self.high = high
        self.shape = tuple(shape)
        self.dtype = dtype

    def sample(self, rng: np.random.RandomState = None) -> np.ndarray:
        if rng is None:
            rng = np.random.RandomState()
        return rng.uniform(self.low, self.high, self.shape).astype(self.dtype)

    def contains(self, x) -> bool:
        return x.shape == self.shape


class MinimalEnv(ABC):
    """Minimal replacement for gym.Env."""

    observation_space: BoxSpace
    action_space: BoxSpace

    @abstractmethod
    def reset(self, *, seed=None, options=None):
        ...

    @abstractmethod
    def step(self, action):
        ...


# =============================================================================
# OSP Gym Environment  (Section 3.3, Algorithm 1)
# =============================================================================

class OSPGymEnv(MinimalEnv):
    """Gym-compatible environment for OSP dynamic space partitioning.

    Section 3.3 — the RL agent receives a stacked state window of the
    past 64 frames and outputs seed-point offsets for each user.

    Observation space
    -----------------
    Shape: ``(LSTM_SEQ_LEN, STATE_DIM_PER_USER * num_users)``
    Each frame is a concatenation of all users' full state vectors.

    Action space
    ------------
    Shape: ``(num_users * ACTION_DIM_PER_USER,)``
    Each user contributes (dx, dy) offset in metres, constrained by
    the hard inter-user distance limit (Section 3.3).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        num_users: int = 3,
        room_size: float = 20.0,
        path_mode: str = "large_exploration",
        rd_controller: Optional[BaseRDController] = None,
        include_obstacles: bool = False,
        obstacle_list: Optional[List[Tuple[float, float, float, float]]] = None,
        episode_steps: int = EPISODE_STEPS,
    ):
        super().__init__()

        # --- Config ---
        self.num_users = num_users
        self.room_size = room_size
        self.path_mode = path_mode
        self.include_obstacles = include_obstacles
        self.obstacle_list = obstacle_list or []
        self.episode_steps = int(episode_steps)

        # --- Spaces ---
        self.state_dim = STATE_DIM_PER_USER * num_users
        self.action_dim = ACTION_DIM_PER_USER * num_users

        self.observation_space = BoxSpace(
            low=-np.inf, high=np.inf,
            shape=(LSTM_SEQ_LEN, self.state_dim),
            dtype=np.float64,
        )
        self.action_space = BoxSpace(
            low=-1.0, high=1.0,
            shape=(self.action_dim,),
            dtype=np.float64,
        )

        # --- Sub-components (created in reset) ---
        self.physical_space: Optional[PhysicalSpace] = None
        self.virtual_space: Optional[VirtualSpace] = None
        self.users: Dict[str, UserAgent] = {}
        self.partitioner = VoronoiPartitioner()
        self.rd_controller = rd_controller or S2CController()
        self.reset_executor = R2CResetExecutor()

        # --- State window ---
        self._state_window: List[np.ndarray] = []
        self._current_step: int = 0
        self._rng: Optional[np.random.RandomState] = None

        # --- Post-reset collision grace (per user) ---
        self._grace_frames: Dict[str, int] = {}

        # --- Partition cache ---
        self._subspaces: List[Polygon] = []
        self._shutters: List = []
        self._centroids: List[np.ndarray] = []

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, dict]:
        """Reset environment to start a new episode.

        Section 3.4 — initialises users at random positions and fills
        the state window with the initial state.
        """
        self._rng = np.random.RandomState(seed)

        # --- Create physical space ---
        obstacles = self.obstacle_list if self.include_obstacles else None
        self.physical_space = PhysicalSpace(
            width=self.room_size, height=self.room_size,
            obstacles=obstacles,
        )

        # --- Create virtual space ---
        self.virtual_space = VirtualSpace(
            width=100.0, height=100.0,
            obstacles=obstacles if self.include_obstacles else None,
        )

        # --- Create users ---
        self.users = {}
        for i in range(self.num_users):
            name = f"user_{i}"
            phy_pos = self.physical_space.random_interior_point(self._rng)
            phy_heading = self._rng.uniform(0, 2 * np.pi)
            vir_pos = self.virtual_space.random_interior_point(self._rng)
            vir_heading = self._rng.uniform(0, 2 * np.pi)

            user = UserAgent(
                name=name,
                init_phy_pos=(phy_pos.x, phy_pos.y),
                init_phy_heading=phy_heading,
                init_vir_pos=(vir_pos.x, vir_pos.y),
                init_vir_heading=vir_heading,
            )
            user.reset()
            # Assign first target
            user.current_target = self.virtual_space.generate_next_target(
                user.vir_point, (1.0, 0.0),
                mode=self._get_current_mode(),
                rng=self._rng,
            )
            self.users[name] = user

        # --- Post-reset collision grace (per user) ---
        self._grace_frames = {name: 0 for name in self.users}

        # --- Initial partition (no offsets yet) ---
        seeds = np.array([[u.phy_pos[0], u.phy_pos[1]] for u in self.users.values()])
        self._subspaces, self._shutters, self._centroids = self.partitioner.partition(
            self.physical_space.walkable_area, self.num_users, seed_points=seeds,
        )
        # Set initial shutters without shrinking walkable area
        self.physical_space._shutters = []
        for edge in self._shutters:
            shutter_body = edge.buffer(SHUTTER_WIDTH / 2.0, cap_style="flat")
            self.physical_space._shutters.append((edge, shutter_body))

        # --- Initial state ---
        init_state = self._build_state_vector()
        self._state_window = [init_state.copy() for _ in range(LSTM_SEQ_LEN)]
        self._current_step = 0

        obs = np.stack(self._state_window, axis=0).astype(np.float64)
        return obs, {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Execute one OSP step per Algorithm 1.

        Parameters
        ----------
        action: np.ndarray of shape (num_users * 2,)
            RL-predicted seed-point offsets in [-1, 1].

        Returns
        -------
        (observation, reward, terminated, truncated, info)
        """
        action = np.asarray(action, dtype=np.float64).flatten()

        # --- Step 1: Apply hard constraint on offsets (Section 3.3) ---
        offsets = self._apply_offset_constraint(action)

        # --- Step 2: Compute seed points = user_pos + offset ---
        seeds = np.array([
            [u.phy_pos[0], u.phy_pos[1]] for u in self.users.values()
        ], dtype=np.float64)
        seeds += offsets.reshape(self.num_users, 2)

        # --- Step 3: Voronoi partition ---
        room = self.physical_space.walkable_area
        subspaces, shutters, centroids = self.partitioner.partition(
            room, self.num_users, seed_points=seeds,
        )
        self._subspaces = subspaces
        self._shutters = shutters
        self._centroids = centroids

        # Update shutters for collision checking (keep on the physical space)
        # NOTE: We do NOT call set_shutters which shrinks walkable_area.
        # Boundary and shutter checks are independent (Section 3.2).
        shutter_edges = [s for s in shutters]
        self.physical_space._shutters = []
        for edge in shutter_edges:
            shutter_body = edge.buffer(SHUTTER_WIDTH / 2.0, cap_style="flat")
            self.physical_space._shutters.append((edge, shutter_body))

        # --- Step 4: Run RD controller per user + step ---
        total_phy_walk = 0.0
        had_boundary_reset = False
        had_shutter_reset = False

        user_list = list(self.users.values())
        for i, user in enumerate(user_list):
            # Get user's subspace
            if i < len(subspaces):
                sub = subspaces[i]
                cent = centroids[i] if i < len(centroids) else np.array([0.0, 0.0])
            else:
                sub = room
                cent = np.array([float(room.centroid.x), float(room.centroid.y)])

            # Apply controller gains
            self.rd_controller.apply(user, sub, cent,
                                     shutter_edges=shutter_edges)

            # Step user
            user.step()
            total_phy_walk += user.phy_walk_distance

            # --- Step 5: Check collisions (boundary and shutter independently) ---
            if not user.is_resetting:
                if self._grace_frames[user.name] > 0:
                    # Post-reset grace: let the user walk away from the wall
                    # before collisions are re-evaluated (RESET_GRACE_FRAMES).
                    self._grace_frames[user.name] -= 1
                else:
                    # Boundary collision — check against ORIGINAL boundary (no shutter cuts)
                    boundary_collision = self.physical_space.check_boundary_collision(
                        user.phy_point
                    )
                    shutter_collision = self.physical_space.check_shutter_collision(
                        user.phy_point
                    )

                    if boundary_collision:
                        had_boundary_reset = True
                        if i < len(centroids):
                            self.reset_executor.trigger(user, centroids[i], "boundary")
                        self._grace_frames[user.name] = RESET_GRACE_FRAMES
                    elif shutter_collision:
                        had_shutter_reset = True
                        if i < len(centroids):
                            self.reset_executor.trigger(user, centroids[i], "shutter")
                        self._grace_frames[user.name] = RESET_GRACE_FRAMES

            # --- Check target reached ---
            if user.current_target is not None:
                if self.virtual_space.is_target_reached(user.vir_point, user.current_target):
                    user.targets_collected += 1
                    user.current_target = self.virtual_space.generate_next_target(
                        user.vir_point, tuple(user.vir_fwd),
                        mode=self._get_current_mode(),
                        rng=self._rng,
                    )

        # --- Step 6: Compute reward (Equations 3–7) ---
        reward = self._compute_reward(
            total_phy_walk, had_boundary_reset, had_shutter_reset
        )

        # --- Step 7: Update state window ---
        new_state = self._build_state_vector()
        self._state_window.pop(0)
        self._state_window.append(new_state)
        self._current_step += 1

        # --- Step 8: termination ---
        terminated = self._current_step >= self.episode_steps

        obs = np.stack(self._state_window, axis=0).astype(np.float64)

        info = {
            "total_resets": [u.cumulative_resets for u in user_list],
            "boundary_resets": [u.cumulative_boundary_resets for u in user_list],
            "shutter_resets": [u.cumulative_shutter_resets for u in user_list],
            "total_walk": total_phy_walk,
            "step": self._current_step,
        }

        return obs, float(reward), terminated, False, info

    # ------------------------------------------------------------------
    # Action-offset hard constraint  (Section 3.3)
    # ------------------------------------------------------------------

    def _apply_offset_constraint(self, raw_action: np.ndarray) -> np.ndarray:
        """Apply the inter-user distance hard constraint to action offsets.

        Section 3.3 (Algorithm 1, line 718):
          Qm = min(||u_i - u_j||)  for i ≠ j
          qt = (Qm - ζ)/2 - ε,   ζ = shutter width, ε = user radius
          If ||δ_i|| > qt, scale δ_i to magnitude qt.

        The division by two is what keeps the seed inside the "stable
        location" range (Fig. 5(a)): both users may move half of the gap.
        Without it one user's sub-space can swallow the other's current
        position and every subsequent step triggers a reset.
        """
        offsets = raw_action.reshape(self.num_users, 2).copy()

        # Scale from [-1, 1] to real offset range
        scale = 2.0  # max offset magnitude in metres
        offsets = offsets * scale

        user_list = list(self.users.values())

        # Compute minimum inter-user distance Qm
        min_dist = float("inf")
        for i in range(self.num_users):
            for j in range(i + 1, self.num_users):
                d = float(np.linalg.norm(user_list[i].phy_pos - user_list[j].phy_pos))
                if d < min_dist:
                    min_dist = d

        if min_dist < 1e9 and min_dist > 0:
            qt = max(0.0, (min_dist - SHUTTER_WIDTH) / 2.0 - USER_RADIUS)
            for i in range(self.num_users):
                offset_norm = float(np.linalg.norm(offsets[i]))
                if offset_norm > qt and offset_norm > 1e-9:
                    offsets[i] = offsets[i] * (qt / offset_norm)

        return offsets.flatten()

    # ------------------------------------------------------------------
    # Reward computation  (Equations 3–7)
    # ------------------------------------------------------------------

    def _compute_reward(
        self,
        total_phy_walk: float,
        had_boundary_reset: bool,
        had_shutter_reset: bool,
    ) -> float:
        """Compute reward per Equations 3–7.

        Equation 3: no-reset reward = ω_b × total_walk + R₀
        Equations 5 & 7: reset penalty
        """
        if had_boundary_reset or had_shutter_reset:
            Rk = 1.0 if had_boundary_reset else 0.0
            Rh = 1.0 if had_shutter_reset else 0.0

            # Equation 8: fairness penalty — sum of POSITIVE deviations only
            # (users reset more often than the group average).  R_d is the
            # negative of that sum in the paper; here we keep it positive
            # and subtract it, which is the same thing.
            cumulative = np.array(
                [u.cumulative_resets for u in self.users.values()],
                dtype=np.float64,
            )
            mean_resets = float(np.mean(cumulative))
            Rd = float(np.sum(np.maximum(cumulative - mean_resets, 0.0)))

            reward = -(PENALTY_BOUNDARY_WEIGHT * Rk
                       + PENALTY_SHUTTER_WEIGHT * Rh
                       + PENALTY_FAIRNESS_WEIGHT * Rd)
        else:
            reward = REWARD_WALK_WEIGHT * total_phy_walk + REWARD_BASE

        return float(reward) * REWARD_SCALE

    # ------------------------------------------------------------------
    # State vector construction  (Section 3.3)
    # ------------------------------------------------------------------

    def _build_state_vector(self) -> np.ndarray:
        """Concatenate full state vectors for all users."""
        vectors = []
        user_list = list(self.users.values())
        for i, user in enumerate(user_list):
            phy_eight = self.physical_space.compute_eight_way_distances(
                user.phy_point
            )
            vir_eight = self.virtual_space.compute_eight_way_distances(
                user.vir_point
            )
            if i < len(self._subspaces):
                area = float(self._subspaces[i].area)
            else:
                area = float(self.physical_space.walkable_area.area)

            vectors.append(user.full_state_vector(
                subspace_area=area,
                phy_eight=phy_eight,
                vir_eight=vir_eight,
            ))
        return np.concatenate(vectors).astype(np.float64)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_current_mode(self) -> str:
        """Map the environment's path_mode to a VirtualSpace mode name."""
        if self.path_mode == "mixed_exploration":
            idx = self._current_step % 3000
            if idx < 1000:
                return "small_exploration"
            elif idx < 2000:
                return "large_exploration"
            else:
                return "idling" if self._rng and self._rng.rand() > 0.5 else "small_exploration"
        return self.path_mode

    @property
    def subspaces(self) -> List[Polygon]:
        return self._subspaces

    @property
    def shutters(self) -> List:
        return self._shutters

    @property
    def centroids(self) -> List[np.ndarray]:
        return self._centroids

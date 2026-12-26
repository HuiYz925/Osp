"""Main training loop for OSP agent.

Section 3.5 of Jeon et al. 2022.
Orchestrates:
  - Environment stepping with RL actions
  - Sequence replay buffer population
  - SAC training updates
  - Curriculum learning phase progression
  - Logging and checkpointing
"""

from __future__ import annotations

import csv
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from config.constants import (
    EPISODE_STEPS,
    LSTM_SEQ_LEN,
    TOTAL_TRAIN_STEPS,
    TOTAL_TRAIN_EPISODES,
    RL_BATCH_SIZE,
    REPLAY_MIN_SIZE,
    CURRICULUM_PHASE_EPISODES,
    TRAIN_UPDATE_INTERVAL,
)
from rl.osp_gym_env import OSPGymEnv
from rl.networks import OSPPolicy, create_osp_policy
from rl.sequence_replay import SequenceReplayBuffer
from rl.sac_agent import SACAgent
from training.curriculum_scheduler import CurriculumScheduler

logger = logging.getLogger(__name__)


class OSPTrainer:
    """Full training pipeline for OSP agent.

    Section 3.5 — runs the 4-phase curriculum, populates the replay
    buffer, executes SAC training updates, and saves checkpoints.

    Parameters
    ----------
    num_users: int
        Number of concurrent users.
    room_size: float
        Physical room dimension in metres.
    checkpoint_dir: str
        Directory for model checkpoints.
    device: str
        Torch device ("cpu" or "cuda").
    """

    def __init__(
        self,
        num_users: int = 3,
        room_size: float = 20.0,
        checkpoint_dir: str = "./checkpoints",
        device: str = "cpu",
        total_episodes: int = None,
        episode_steps: int = EPISODE_STEPS,
        local_controller: str = "s2c",
    ):
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for OSPTrainer")

        self.num_users = num_users
        self.room_size = room_size
        self.checkpoint_dir = checkpoint_dir
        self.device = device

        # --- Components ---
        self.episode_steps = int(episode_steps)
        # Local RD controller used inside each sub-space.  The OSP paper
        # trains a SEPARATE policy per local controller ("it needs to be
        # pre-trained in the given environmental condition ... and the given
        # redirection controller used within each sub-space", Sec. 5.3), so
        # this must match the controller used at evaluation time.
        if local_controller == "apf":
            from envs.rd_controllers.apf_sc import APFSCController
            rd_controller = APFSCController()
        elif local_controller == "s2c":
            from envs.rd_controllers.s2c import S2CController
            rd_controller = S2CController()
        else:
            raise ValueError(
                f"Unknown local_controller {local_controller!r}; use 's2c' or 'apf'")
        self.local_controller = local_controller
        self.env = OSPGymEnv(
            num_users=num_users,
            room_size=room_size,
            path_mode="large_exploration",  # Phase 1 default
            episode_steps=self.episode_steps,
            rd_controller=rd_controller,
        )
        self.policy = create_osp_policy(num_users)
        self.agent = SACAgent(
            policy=self.policy,
            state_dim=self.env.state_dim,
            action_dim=self.env.action_dim,
            device=device,
            # Inference on CPU avoids per-step GPU launch overhead (WDDM)
            inference_device="cpu" if device.startswith("cuda") else None,
        )
        self.buffer = SequenceReplayBuffer(
            state_dim=self.env.state_dim,
            action_dim=self.env.action_dim,
        )
        self.total_episodes = total_episodes or TOTAL_TRAIN_EPISODES
        self.curriculum = CurriculumScheduler(total_episodes=self.total_episodes)

        # --- State ---
        self.total_steps: int = 0
        self.episode_count: int = 0
        self.lstm_hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

        # --- Metrics ---
        self.episode_rewards: List[float] = []
        self.episode_resets: List[int] = []
        self.train_metrics: List[Dict[str, float]] = []

        os.makedirs(checkpoint_dir, exist_ok=True)

    # ------------------------------------------------------------------
    def train(
        self,
        total_episodes: int = None,
        resume: bool = False,
    ) -> Dict[str, Any]:
        """Run the full training loop.

        Parameters
        ----------
        total_episodes: int or None
            Total episodes to reach.  If None, uses self.total_episodes.
            With resume=True, training continues until this total is reached.
        resume: bool
            Continue from saved state (train_state.json + osp_final.pt in
            checkpoint_dir) instead of starting fresh.

        Returns
        -------
        summary: dict with training statistics.
        """
        if total_episodes is None:
            total_episodes = self.total_episodes
        elif total_episodes != self.total_episodes and not resume:
            self.total_episodes = total_episodes
            self.curriculum = CurriculumScheduler(total_episodes=total_episodes)

        if resume:
            self._load_train_state()
            start_ep = self.episode_count
            if start_ep >= total_episodes:
                logger.info("Already at episode %d (target %d) — nothing to do.",
                            start_ep, total_episodes)
                return self._summary()
            run_eps = total_episodes - start_ep
            csv_mode = "a"
            logger.info("Resuming OSP training at episode %d, %d more to go.",
                        start_ep, run_eps)
        else:
            start_ep = 0
            run_eps = total_episodes
            csv_mode = "w"

        logger.info("Starting OSP training: %d episodes, %d users, %.0f×%.0f m room",
                     run_eps, self.num_users, self.room_size, self.room_size)

        t_start = time.time()

        # Per-episode CSV log for convergence analysis
        csv_path = os.path.join(self.checkpoint_dir, "train_log.csv")
        csv_file = open(csv_path, csv_mode, newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        if csv_mode == "w":
            csv_writer.writerow(["episode", "total_steps", "reward", "resets",
                                 "alpha", "phase", "elapsed_sec",
                                 "critic_loss", "actor_loss", "q_mean",
                                 "action_mag"])

        final_path = os.path.join(self.checkpoint_dir, "osp_final.pt")

        last_ep = start_ep + run_eps - 1
        for ep in range(start_ep, start_ep + run_eps):
            ep_metrics = self._run_episode()
            self.episode_count += 1
            elapsed = time.time() - t_start

            csv_writer.writerow([
                self.episode_count,
                self.total_steps,
                round(ep_metrics.get("episode_reward", 0.0), 2),
                ep_metrics.get("total_resets", 0),
                round(self.agent.alpha, 6),
                self.curriculum.phase.phase_id,
                round(elapsed, 2),
                round(ep_metrics.get("critic_loss", float("nan")), 2),
                round(ep_metrics.get("actor_loss", float("nan")), 3),
                round(ep_metrics.get("q1_mean", float("nan")), 2),
                round(ep_metrics.get("action_mag", float("nan")), 4),
            ])
            csv_file.flush()

            # Logging
            if ep % 10 == 0 or ep == last_ep:
                logger.info(
                    "Ep %d/%d | steps %d | reward %.1f | resets %d | "
                    "buffer %d | α %.4f | Q %.0f | c_loss %.0f | a_loss %.1f | "
                    "|a| %.2f | phase %d | %.1fs",
                    ep, total_episodes, self.total_steps,
                    ep_metrics.get("episode_reward", 0),
                    ep_metrics.get("total_resets", 0),
                    len(self.buffer),
                    self.agent.alpha,
                    ep_metrics.get("q1_mean", float("nan")),
                    ep_metrics.get("critic_loss", float("nan")),
                    ep_metrics.get("actor_loss", float("nan")),
                    ep_metrics.get("action_mag", float("nan")),
                    self.curriculum.phase.phase_id,
                    elapsed,
                )

            # Checkpoint
            if ep % 100 == 0 and ep > 0:
                ckpt_path = os.path.join(self.checkpoint_dir, f"osp_ep{ep:05d}.pt")
                self.agent.save(ckpt_path)

            # Curriculum progression
            self.curriculum.step()
            self.env.path_mode = self.curriculum.path_mode

            # Save training state every episode (cheap crash insurance):
            # weights + counters, so --resume works from any interruption.
            self._save_train_state()
            self.agent.save(final_path)

            # Early stop if total training steps reached
            if self.total_steps >= TOTAL_TRAIN_STEPS:
                logger.info("Reached %d training steps, stopping.", TOTAL_TRAIN_STEPS)
                break

        # Final checkpoint (already saved every episode — save once more for
        # the exact end-of-training weights)
        self.agent.save(final_path)
        self._save_train_state()
        csv_file.close()

        return self._summary()

    # ------------------------------------------------------------------
    def _summary(self) -> Dict[str, Any]:
        return {
            "total_episodes": self.episode_count,
            "total_steps": self.total_steps,
            "final_alpha": self.agent.alpha,
            "episode_rewards": self.episode_rewards,
            "episode_resets": self.episode_resets,
        }

    def _save_train_state(self) -> None:
        """Persist loop state (episode/step counters, curriculum) as JSON."""
        state = {
            "episode_count": self.episode_count,
            "total_steps": self.total_steps,
            "curriculum_current_episode": self.curriculum.current_episode,
            "curriculum_phase_idx": self.curriculum._current_phase_idx,
            "local_controller": self.local_controller,
        }
        path = os.path.join(self.checkpoint_dir, "train_state.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)

    def _load_train_state(self) -> None:
        """Restore loop state and model weights (for --resume)."""
        state_path = os.path.join(self.checkpoint_dir, "train_state.json")
        ckpt_path = os.path.join(self.checkpoint_dir, "osp_final.pt")
        if not os.path.exists(state_path) or not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"Resume requires both {state_path} and {ckpt_path}"
            )
        with open(state_path, encoding="utf-8") as f:
            state = json.load(f)
        saved_ctrl = state.get("local_controller", "s2c")
        if saved_ctrl != self.local_controller:
            raise RuntimeError(
                f"Resume mismatch: the checkpoint was trained with "
                f"local_controller={saved_ctrl!r} but this run uses "
                f"{self.local_controller!r}.  Pass --local-controller "
                f"{saved_ctrl} to resume it.")
        self.episode_count = state["episode_count"]
        self.total_steps = state["total_steps"]
        self.curriculum.current_episode = state["curriculum_current_episode"]
        self.curriculum._current_phase_idx = state["curriculum_phase_idx"]
        self.env.path_mode = self.curriculum.path_mode
        self.agent.load(ckpt_path)

    # ------------------------------------------------------------------
    def _run_episode(self) -> Dict[str, Any]:
        """Execute a single episode (16200 steps).  Algorithm 1."""
        raw_obs, _ = self.env.reset()
        self.agent.normalizer.update(raw_obs[-1])
        obs = self.agent.normalize_obs(raw_obs)
        self.lstm_hidden = None

        ep_reward = 0.0
        total_resets = 0
        action_mags = []
        n_updates_start = len(self.train_metrics)
        done = False

        while not done:
            # Select action
            action_np, self.lstm_hidden = self.agent.select_action(
                obs, hidden=self.lstm_hidden, deterministic=False,
            )
            action_mags.append(float(np.abs(action_np).mean()))

            # Step environment
            raw_next_obs, reward, terminated, truncated, info = self.env.step(action_np)
            self.agent.normalizer.update(raw_next_obs[-1])
            next_obs = self.agent.normalize_obs(raw_next_obs)

            # Store transition in buffer
            # We store (last_frame_of_current, action, reward, last_frame_of_next, done)
            last_state = obs[-1]  # current frame (last in window)
            last_next = next_obs[-1]  # next frame (last in window)

            self.buffer.add(
                state=last_state,
                action=action_np,
                reward=reward,
                next_state=last_next,
                done=terminated,
                episode_end=terminated,
            )

            ep_reward += reward
            self.total_steps += 1
            obs = next_obs
            done = terminated or truncated

            # --- Train if buffer is ready (original yaml: steps_per_update 10) ---
            if self.buffer.is_ready and self.total_steps % TRAIN_UPDATE_INTERVAL == 0:
                batch = self.buffer.sample()
                m = self.agent.train_step(*batch)
                self.train_metrics.append(m)

        # Total resets = FINAL frame's per-user cumulative counts.
        # (Summing the cumulative values every frame would re-count each
        # reset 16200x — inflated metric, e.g. 582939 instead of ~70.)
        total_resets = sum(info.get("total_resets", [0]))

        self.episode_rewards.append(ep_reward)
        self.episode_resets.append(total_resets)

        # Aggregate the SAC diagnostics collected during this episode
        recent = self.train_metrics[n_updates_start:]
        # Keep only this episode's metrics so the list stays bounded
        # (≈1600 dicts instead of hundreds of thousands over a long run).
        self.train_metrics = recent
        diag = {}
        if recent:
            for key in ("critic_loss", "actor_loss", "q1_mean"):
                diag[key] = float(np.mean([m[key] for m in recent]))

        return {
            "episode_reward": ep_reward,
            "total_resets": total_resets,
            "action_mag": float(np.mean(action_mags)) if action_mags else 0.0,
            **diag,
        }

    # ------------------------------------------------------------------
    def evaluate(self, num_episodes: int = 5) -> Dict[str, float]:
        """Run evaluation episodes (deterministic actions)."""
        rewards = []
        resets_list = []
        for _ in range(num_episodes):
            raw_obs, _ = self.env.reset()
            obs = self.agent.normalize_obs(raw_obs)
            hidden = None
            ep_r = 0.0
            done = False
            while not done:
                action_np, hidden = self.agent.select_action(
                    obs, hidden=hidden, deterministic=True,
                )
                raw_obs, reward, terminated, truncated, _ = self.env.step(action_np)
                obs = self.agent.normalize_obs(raw_obs)
                ep_r += reward
                done = terminated or truncated
            rewards.append(ep_r)

            total_r = sum(u.cumulative_resets for u in self.env.users.values())
            resets_list.append(total_r)

        return {
            "mean_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "mean_resets": float(np.mean(resets_list)),
            "std_resets": float(np.std(resets_list)),
        }

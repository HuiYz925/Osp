"""Soft Actor-Critic (SAC) agent for OSP training.

Strict implementation of Haarnoja et al. 2018 (original SAC) as used
in Jeon et al. 2022, Section 3.5.

Key components:
  - Twin Q-networks (minimum for target computation)
  - Stochastic policy with re-parameterisation trick
  - Automatic entropy coefficient (α) adjustment
  - Soft target network updates (τ = 0.005)
  - Adam optimiser with lr = 3e-4
"""

from __future__ import annotations

import copy
import logging
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from config.constants import (
    RL_GAMMA,
    RL_TAU,
    RL_LR,
    LSTM_SEQ_LEN,
    LSTM_HIDDEN_DIM,
    RL_BATCH_SIZE,
)
from rl.obs_normalizer import RunningObsNormalizer

logger = logging.getLogger(__name__)


class SACAgent:
    """Soft Actor-Critic with automatic entropy tuning.

    Haarnoja et al. 2018, Section 5.
    Implements Equations 10–14 of the SAC paper.

    Parameters
    ----------
    policy: OSPPolicy
        The LSTM + Actor-Critic policy network.
    state_dim: int
    action_dim: int
    gamma: float = 0.99  (Table 1)
    tau: float = 0.005   (Table 1)
    lr: float = 3e-4     (Table 1)
    device: str
    """

    def __init__(
        self,
        policy,
        state_dim: int,
        action_dim: int,
        gamma: float = RL_GAMMA,
        tau: float = RL_TAU,
        lr: float = RL_LR,
        device: str = "cpu",
        inference_device: Optional[str] = None,
    ):
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for SACAgent")

        self.policy = policy
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.device = device

        # Optional CPU copy of the policy for per-step action selection.
        # On Windows WDDM drivers, tiny GPU ops carry ~15 ms launch/sync
        # overhead per call — running inference on CPU and training on GPU
        # is measurably faster.  Weights are synced after each train step.
        self.inference_device = inference_device
        self.policy_cpu: Optional[nn.Module] = None
        if inference_device is not None and inference_device != device:
            self.policy_cpu = copy.deepcopy(policy)  # still on CPU here
            self.policy_cpu.eval()

        self.policy.to(device)

        # --- Optimisers ---
        # Actor + LSTM parameters
        actor_params = list(self.policy.lstm.parameters()) + list(self.policy.actor.parameters())
        self.actor_optimizer = optim.Adam(actor_params, lr=lr)

        # Critic parameters (both Q networks)
        critic_params = list(self.policy.critic1.parameters()) + list(self.policy.critic2.parameters())
        self.critic_optimizer = optim.Adam(critic_params, lr=lr)

        # --- Entropy coefficient α (automatic tuning) ---
        # Target entropy = -action_dim  (Haarnoja et al. 2018)
        self.target_entropy = -float(action_dim)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=lr)
        self.alpha = float(torch.exp(self.log_alpha).detach().cpu())

        # --- Observation normalisation (ML-Agents style) ---
        self.normalizer = RunningObsNormalizer(state_dim)

        # --- Stats ---
        self.train_step_count: int = 0

    # ------------------------------------------------------------------
    def normalize_obs(self, x: np.ndarray) -> np.ndarray:
        """Normalise raw observations with the running statistics."""
        return self.normalizer.normalize(x)

    # ------------------------------------------------------------------
    def select_action(
        self,
        obs_seq: np.ndarray,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, Tuple[torch.Tensor, torch.Tensor]]:
        """Select an action for the given observation sequence.

        Parameters
        ----------
        obs_seq: (LSTM_SEQ_LEN, 1, state_dim) or (LSTM_SEQ_LEN, state_dim)
        hidden: Optional LSTM hidden state.

        Returns
        -------
        (action_np, new_hidden)
            action_np: (action_dim,) in [-1, 1]
        """
        use_policy = self.policy_cpu if self.policy_cpu is not None else self.policy
        infer_device = self.inference_device if self.policy_cpu is not None else self.device

        with torch.no_grad():
            # Ensure correct shape: (seq_len, 1, state_dim)
            obs_t = torch.as_tensor(obs_seq, dtype=torch.float32, device=infer_device)
            if obs_t.dim() == 2:
                obs_t = obs_t.unsqueeze(1)  # (seq_len, state_dim) → (seq_len, 1, state_dim)

            features, new_hidden = use_policy.encode(obs_t, hidden)
            action, _ = use_policy.act(features, deterministic=deterministic)

            return action.squeeze(0).cpu().numpy(), new_hidden

    # ------------------------------------------------------------------
    def train_step(
        self,
        obs_seq: np.ndarray,
        actions_seq: np.ndarray,
        rewards_seq: np.ndarray,
        next_obs_seq: np.ndarray,
        dones_seq: np.ndarray,
    ) -> Dict[str, float]:
        """Execute one SAC training step.

        Parameters
        ----------
        obs_seq: (batch, seq_len, state_dim)
        actions_seq: (batch, seq_len, action_dim)
        rewards_seq: (batch, seq_len, 1)
        next_obs_seq: (batch, seq_len, state_dim)
        dones_seq: (batch, seq_len, 1)

        Returns
        -------
        metrics: dict with loss values.
        """
        B, T, _ = obs_seq.shape

        # Convert to torch tensors, transpose to (seq_len, batch, dim) for LSTM
        obs_t = torch.as_tensor(obs_seq, dtype=torch.float32, device=self.device).transpose(0, 1)
        act_t = torch.as_tensor(actions_seq, dtype=torch.float32, device=self.device).transpose(0, 1)
        rew_t = torch.as_tensor(rewards_seq, dtype=torch.float32, device=self.device).transpose(0, 1)
        nxt_t = torch.as_tensor(next_obs_seq, dtype=torch.float32, device=self.device).transpose(0, 1)
        don_t = torch.as_tensor(dones_seq, dtype=torch.float32, device=self.device).transpose(0, 1)

        # --- Encode full sequence through LSTM ---
        features, _ = self.policy.encode(obs_t)  # features: (batch, LSTM_HIDDEN_DIM)

        # --- Encode next-state sequence for target Q ---
        with torch.no_grad():
            next_features, _ = self.policy.encode(nxt_t)

            # Sample next action from current policy
            next_action, next_log_prob = self.policy.act(next_features)

            # Target Q = min(Q1_target, Q2_target)
            tgt_q1, tgt_q2 = self.policy.target_q(next_features, next_action)
            tgt_q_min = torch.min(tgt_q1, tgt_q2).squeeze(-1)  # (batch,)

            # Target with entropy bonus
            alpha_val = float(self.log_alpha.exp().detach())
            target_value = tgt_q_min - alpha_val * next_log_prob

            # One-step TD target on the last transition of each sequence.
            # The LSTM features already encode the 64-step history; the
            # reward is the single-step reward of the last action, NOT the
            # sum over the whole sequence (summing 64 rewards and then
            # bootstrapping with γ inflates Q by a factor of 64 — the fixed
            # point becomes Σr/(1-γ) instead of r̄/(1-γ)).
            last_reward = rew_t[-1].squeeze(-1)          # (batch,)
            last_done = don_t[-1].squeeze(-1)            # (batch,)
            td_target = last_reward + self.gamma * (1.0 - last_done) * target_value

        # --- Update critics ---
        # Use the action from the LAST time step of the input sequence
        # (SAC uses single-step Q, but with LSTM features that encode history)
        last_action = act_t[-1]  # (batch, action_dim)

        q1 = self.policy.critic1(features, last_action).squeeze(-1)  # (batch,)
        q2 = self.policy.critic2(features, last_action).squeeze(-1)  # (batch,)

        critic1_loss = nn.functional.mse_loss(q1, td_target)
        critic2_loss = nn.functional.mse_loss(q2, td_target)
        critic_loss = critic1_loss + critic2_loss

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.policy.critic1.parameters()) + list(self.policy.critic2.parameters()),
            max_norm=10.0,
        )
        self.critic_optimizer.step()

        # --- Update actor ---
        # Re-encode (detach critic features to avoid gradient flow)
        actor_features = features.detach()
        new_action, new_log_prob = self.policy.act(actor_features)
        a_q1, a_q2 = self.policy.critic_q(actor_features, new_action)
        a_q_min = torch.min(a_q1, a_q2).squeeze(-1)

        alpha = self.log_alpha.exp().detach()
        actor_loss = (alpha * new_log_prob - a_q_min).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.policy.lstm.parameters()) + list(self.policy.actor.parameters()),
            max_norm=10.0,
        )
        self.actor_optimizer.step()

        # --- Update entropy coefficient α ---
        alpha_loss = -(self.log_alpha * (new_log_prob.detach() + self.target_entropy)).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        self.alpha = float(self.log_alpha.exp().detach().cpu())

        # --- Soft-update target networks ---
        self._soft_update(self.policy.critic1, self.policy.target_critic1)
        self._soft_update(self.policy.critic2, self.policy.target_critic2)

        self.train_step_count += 1

        # Sync the CPU inference copy with the freshly updated weights
        if self.policy_cpu is not None:
            self.policy_cpu.load_state_dict(self.policy.state_dict())

        return {
            "critic_loss": float(critic_loss.detach().cpu()),
            "actor_loss": float(actor_loss.detach().cpu()),
            "alpha_loss": float(alpha_loss.detach().cpu()),
            "alpha": self.alpha,
            "q1_mean": float(q1.mean().detach().cpu()),
            "q2_mean": float(q2.mean().detach().cpu()),
        }

    # ------------------------------------------------------------------
    def _soft_update(self, source: nn.Module, target: nn.Module) -> None:
        """Polyak averaging: target = τ * source + (1-τ) * target.  Table 1."""
        with torch.no_grad():
            for sp, tp in zip(source.parameters(), target.parameters()):
                tp.data.copy_(self.tau * sp.data + (1.0 - self.tau) * tp.data)

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Save model checkpoint."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "policy_state": self.policy.state_dict(),
            "actor_opt_state": self.actor_optimizer.state_dict(),
            "critic_opt_state": self.critic_optimizer.state_dict(),
            "alpha_opt_state": self.alpha_optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            # Store normalisation stats as tensors so the checkpoint loads
            # under torch>=2.6's default weights_only=True.
            "obs_normalizer": {
                "mean": torch.as_tensor(self.normalizer.mean, dtype=torch.float64),
                "m2": torch.as_tensor(self.normalizer.m2, dtype=torch.float64),
                "count": torch.tensor(self.normalizer.count, dtype=torch.float64),
            },
            "train_step": self.train_step_count,
        }, path)
        logger.info("Saved checkpoint to %s (step %d)", path, self.train_step_count)

    def load(self, path: str) -> None:
        """Load model checkpoint."""
        try:
            ckpt = torch.load(path, map_location=self.device)
        except Exception as exc:
            # Checkpoints written before 2026-11-07 stored the observation
            # statistics as numpy arrays, which torch>=2.6 refuses under the
            # default weights_only=True.  These are our own local files.
            logger.warning(
                "torch.load(weights_only=True) failed (%s); retrying with "
                "weights_only=False for this local checkpoint.", exc,
            )
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(ckpt["policy_state"])
        self.actor_optimizer.load_state_dict(ckpt["actor_opt_state"])
        self.critic_optimizer.load_state_dict(ckpt["critic_opt_state"])
        # Copy the loaded value INTO the existing tensor.  Re-assigning
        # self.log_alpha would leave alpha_optimizer pointing at the old
        # tensor, so α would silently never change during resumed training.
        with torch.no_grad():
            self.log_alpha.copy_(ckpt["log_alpha"].to(self.device))
        self.alpha_optimizer.load_state_dict(ckpt["alpha_opt_state"])
        self.alpha = float(self.log_alpha.exp().detach().cpu())
        if "obs_normalizer" in ckpt:
            norm = ckpt["obs_normalizer"]
            # New checkpoints store tensors; older ones stored numpy arrays.
            to_np = lambda v: v.cpu().numpy() if hasattr(v, "cpu") else np.asarray(v)
            self.normalizer.load_state_dict({
                "mean": to_np(norm["mean"]),
                "m2": to_np(norm["m2"]),
                "count": float(to_np(norm["count"])),
            })
        self.train_step_count = ckpt["train_step"]
        if self.policy_cpu is not None:
            self.policy_cpu.load_state_dict(self.policy.state_dict())
        logger.info("Loaded checkpoint from %s (step %d)", path, self.train_step_count)

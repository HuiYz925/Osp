"""Neural network architectures for OSP RL agent.

Section 3.3 and Figure 3 of Jeon et al. 2022.
Architecture: 1-layer LSTM → 4-layer FC (128 units each, Swish) → Actor / Critic heads.

Based on Table 1:
  - LSTM hidden dim = 128, sequence length = 64
  - FC layers = 4, FC hidden dim = 128
  - Activation = Swish (β=1.0)
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from config.constants import (
    LSTM_SEQ_LEN,
    LSTM_HIDDEN_DIM,
    FC_LAYERS,
    FC_HIDDEN_DIM,
    SWISH_BETA,
)


# =============================================================================
# Swish activation  (Table 1: Swish with β=1.0)
# =============================================================================

def swish(x):
    """Swish activation: x * sigmoid(β * x).  β=1.0 per Table 1."""
    return x * torch.sigmoid(SWISH_BETA * x)


class Swish(nn.Module):
    """Swish activation module.  Table 1."""
    def forward(self, x):
        return x * torch.sigmoid(SWISH_BETA * x)


# =============================================================================
# LSTM Feature Extractor  (Figure 3, left branch)
# =============================================================================

class LSTMFeatureExtractor(nn.Module):
    """Single-layer unidirectional LSTM for temporal state encoding.

    Figure 3 — processes a sequence of 64 stacked state frames.
    Input:  (seq_len, batch, input_dim)
    Output: (batch, LSTM_HIDDEN_DIM) — the last hidden state.

    Table 1:
      - LSTM seq length = 64
      - LSTM hidden dim = 128
      - Layers = 1
      - batch_first = False (seq_len first)
    """

    def __init__(self, input_dim: int, hidden_dim: int = LSTM_HIDDEN_DIM):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=False,
        )
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor,
                hidden: Tuple[torch.Tensor, torch.Tensor] = None
                ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass.

        Parameters
        ----------
        x: (seq_len, batch, input_dim)
        hidden: Optional (h0, c0) tuple.

        Returns
        -------
        (output_features, (hn, cn))
            output_features: (batch, hidden_dim) — last hidden state
        """
        out, (hn, cn) = self.lstm(x, hidden)
        # out: (seq_len, batch, hidden_dim)
        # Take the last time step's hidden output
        last_hidden = out[-1]  # (batch, hidden_dim)
        return last_hidden, (hn, cn)


# =============================================================================
# Shared FC trunk  (Figure 3, middle)
# =============================================================================

class SharedFCTrunk(nn.Module):
    """4-layer fully-connected trunk with Swish activations.

    Table 1: 4 layers × 128 units, Swish activation.
    """

    def __init__(self, input_dim: int, hidden_dim: int = FC_HIDDEN_DIM,
                 num_layers: int = FC_LAYERS):
        super().__init__()
        layers = []
        in_dim = input_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(Swish())
            in_dim = hidden_dim
        self.trunk = nn.Sequential(*layers)
        self.output_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(x)


# =============================================================================
# Actor (Policy) Network  (Figure 3, top-right)
# =============================================================================

class ActorNetwork(nn.Module):
    """Stochastic policy network — outputs action mean + log-std.

    Figure 3 — receives LSTM-encoded features → FC trunk → mean & log_std heads.

    Section 3.3 — action in [-1, 1] after tanh squash.
    Supports re-parameterisation trick for SAC training.
    """

    def __init__(self, input_dim: int, action_dim: int,
                 hidden_dim: int = FC_HIDDEN_DIM):
        super().__init__()
        self.trunk = SharedFCTrunk(input_dim, hidden_dim)
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

        # Parameter initialisation
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
        nn.init.constant_(self.mean_head.bias, 0.0)
        nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
        nn.init.constant_(self.log_std_head.bias, 0.0)

        # Log-std bounds for numerical stability
        self.LOG_STD_MIN = -20.0
        self.LOG_STD_MAX = 2.0

    def forward(self, features: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (mean, log_std) for the Gaussian policy.

        Parameters
        ----------
        features: (batch, input_dim)

        Returns
        -------
        (mean, log_std) — both (batch, action_dim)
        """
        trunk_out = self.trunk(features)
        mean = self.mean_head(trunk_out)
        log_std = self.log_std_head(trunk_out)
        log_std = torch.clamp(log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mean, log_std

    def sample(
        self,
        features: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample an action using re-parameterisation.

        Returns
        -------
        (action, log_prob)
            action: (batch, action_dim) in [-1, 1]
            log_prob: (batch,)
        """
        mean, log_std = self.forward(features)
        std = torch.exp(log_std)

        if deterministic:
            z = mean
        else:
            eps = torch.randn_like(std)
            z = mean + std * eps  # re-parameterisation trick

        # Squash to [-1, 1] via tanh
        action = torch.tanh(z)

        # Log-prob with tanh correction  (Haarnoja et al. 2018, Eq. 21)
        log_prob = self._gaussian_log_prob(z, mean, log_std)
        log_prob -= torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1)  # sum over action dims

        return action, log_prob

    @staticmethod
    def _gaussian_log_prob(z: torch.Tensor, mean: torch.Tensor,
                           log_std: torch.Tensor) -> torch.Tensor:
        """Log-probability of *z* under diagonal Gaussian N(mean, std²)."""
        std = torch.exp(log_std)
        var = std.pow(2)
        log_prob = -0.5 * (
            math.log(2 * math.pi)
            + log_std * 2
            + ((z - mean).pow(2) / (var + 1e-8))
        )
        return log_prob  # (batch, action_dim)


# =============================================================================
# Critic (Q) Network  (Figure 3, bottom-right)
# =============================================================================

class CriticNetwork(nn.Module):
    """Q-value network — outputs a scalar Q(s, a).

    Figure 3 — concatenates features + action → FC trunk → scalar Q.
    Table 1: 4 layers × 128 units, Swish activation.

    SAC uses twin Q-networks (two independent instances) to reduce
    over-estimation bias.
    """

    def __init__(self, state_dim: int, action_dim: int,
                 hidden_dim: int = FC_HIDDEN_DIM):
        super().__init__()
        self.trunk = SharedFCTrunk(state_dim + action_dim, hidden_dim)
        self.q_head = nn.Linear(hidden_dim, 1)

        nn.init.orthogonal_(self.q_head.weight, gain=1.0)
        nn.init.constant_(self.q_head.bias, 0.0)

    def forward(self, features: torch.Tensor,
                action: torch.Tensor) -> torch.Tensor:
        """Return Q-value for state-action pair.

        Parameters
        ----------
        features: (batch, state_dim)
        action: (batch, action_dim)

        Returns
        -------
        q_value: (batch, 1)
        """
        x = torch.cat([features, action], dim=-1)
        x = self.trunk(x)
        return self.q_head(x)


# =============================================================================
# Full OSP Policy  (LSTM + Actor + Critic combo)
# =============================================================================

class OSPPolicy(nn.Module):
    """Complete OSP policy: LSTM encoder → Actor + Twin Critics.

    Figure 3 of Jeon et al. 2022.

    Parameters
    ----------
    state_dim: int
        Flat state dimension per frame (STATE_DIM_PER_USER * num_users).
    action_dim: int
        Flat action dimension (ACTION_DIM_PER_USER * num_users).
    lstm_hidden_dim: int
        LSTM hidden size (128 per Table 1).
    fc_hidden_dim: int
        FC hidden size (128 per Table 1).
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lstm_hidden_dim: int = LSTM_HIDDEN_DIM,
        fc_hidden_dim: int = FC_HIDDEN_DIM,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim

        # LSTM encoder
        self.lstm = LSTMFeatureExtractor(state_dim, lstm_hidden_dim)

        # Actor
        self.actor = ActorNetwork(lstm_hidden_dim, action_dim, fc_hidden_dim)

        # Twin critics
        self.critic1 = CriticNetwork(lstm_hidden_dim, action_dim, fc_hidden_dim)
        self.critic2 = CriticNetwork(lstm_hidden_dim, action_dim, fc_hidden_dim)

        # Target critics (soft-updated)
        self.target_critic1 = CriticNetwork(lstm_hidden_dim, action_dim, fc_hidden_dim)
        self.target_critic2 = CriticNetwork(lstm_hidden_dim, action_dim, fc_hidden_dim)
        self._hard_update_targets()

    def _hard_update_targets(self) -> None:
        """Copy current critic weights to target critics (used at init)."""
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

    def encode(self, obs_seq: torch.Tensor,
               hidden: Tuple[torch.Tensor, torch.Tensor] = None
               ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Encode observation sequence → feature vector.

        Parameters
        ----------
        obs_seq: (seq_len, batch, state_dim)

        Returns
        -------
        (features, (hn, cn))
        """
        return self.lstm(obs_seq, hidden)

    def act(self, features: torch.Tensor,
            deterministic: bool = False
            ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample action from current features."""
        return self.actor.sample(features, deterministic)

    def critic_q(self, features: torch.Tensor,
                 action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return Q-values from both critics."""
        q1 = self.critic1(features, action)
        q2 = self.critic2(features, action)
        return q1, q2

    def target_q(self, features: torch.Tensor,
                 action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return Q-values from target critics."""
        q1 = self.target_critic1(features, action)
        q2 = self.target_critic2(features, action)
        return q1, q2


# =============================================================================
# Factory helper
# =============================================================================

def create_osp_policy(num_users: int) -> OSPPolicy:
    """Create an OSPPolicy with paper-specified dimensions.

    Parameters
    ----------
    num_users: int
        Number of concurrent users.

    Returns
    -------
    OSPPolicy instance
    """
    from config.constants import STATE_DIM_PER_USER, ACTION_DIM_PER_USER
    state_dim = STATE_DIM_PER_USER * num_users
    action_dim = ACTION_DIM_PER_USER * num_users
    return OSPPolicy(state_dim, action_dim)

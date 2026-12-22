"""Recurrent Actor-Critic policy with Action Embeddings, Residual MLP, GRU, and factored controller heads.

Designed for fast CPU-only inference (<0.5 ms/step) in online PPO rollouts, while
exposing a clean `bc_loss()` method so Behavioral Cloning pretraining on `.slp`
replays can be plugged into the exact same backbone later.
"""

from __future__ import annotations

from dataclasses import asdict
import os
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from melee_rl.config import ModelConfig

ACTION_DIMS: Tuple[int, int, int] = (17, 5, 6)  # (main_stick, c_stick, button)


class ResBlock(nn.Module):
    """Pre-norm Residual MLP block with SiLU activation."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm(x)))
        h = self.fc2(h)
        return x + h


class RecurrentActorCritic(nn.Module):
    """Recurrent Actor-Critic for Melee with factored MultiDiscrete controller heads.

    Observation dict inputs:
      - `continuous`: float tensor of shape `(..., obs_dim)`
      - `action_ids`: long tensor of shape `(..., 2)` -> `[self_action_id, opp_action_id]`
    """

    def __init__(
        self,
        continuous_dim: int,
        action_dims: Tuple[int, ...] = ACTION_DIMS,
        config: ModelConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        self.continuous_dim = continuous_dim
        self.action_dims = tuple(action_dims)

        self.action_embed = nn.Embedding(
            self.config.action_vocab_size, self.config.action_embed_dim
        )
        in_dim = continuous_dim + 2 * self.config.action_embed_dim

        self.input_norm = nn.LayerNorm(in_dim)
        self.input_proj = nn.Linear(in_dim, self.config.hidden_dim)
        self.res_blocks = nn.ModuleList(
            [ResBlock(self.config.hidden_dim) for _ in range(self.config.num_res_blocks)]
        )
        self.gru = nn.GRU(
            input_size=self.config.hidden_dim,
            hidden_size=self.config.hidden_dim,
            num_layers=self.config.gru_layers,
            batch_first=True,
        )
        self.out_norm = nn.LayerNorm(self.config.hidden_dim)

        # Factored actor heads: main_stick, c_stick, button
        self.actor_heads = nn.ModuleList(
            [nn.Linear(self.config.hidden_dim, n) for n in self.action_dims]
        )
        # Value head
        self.critic_head = nn.Linear(self.config.hidden_dim, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for name, param in self.named_parameters():
            if "weight" in name and param.ndim >= 2:
                if "actor_heads" in name:
                    nn.init.orthogonal_(param, gain=0.01)
                elif "critic_head" in name:
                    nn.init.orthogonal_(param, gain=1.0)
                else:
                    nn.init.orthogonal_(param, gain=2**0.5)
            elif "bias" in name:
                nn.init.zeros_(param)

    def initial_hidden(
        self, batch_size: int, device: torch.device | str = "cpu"
    ) -> torch.Tensor:
        return torch.zeros(
            self.config.gru_layers,
            batch_size,
            self.config.hidden_dim,
            device=device,
            dtype=torch.float32,
        )

    def _encode(
        self, continuous: torch.Tensor, action_ids: torch.Tensor
    ) -> torch.Tensor:
        # Clamp action IDs safely inside embedding vocab
        clamped = action_ids.clamp(0, self.config.action_vocab_size - 1)
        emb = self.action_embed(clamped)  # (..., 2, embed_dim)
        emb_flat = emb.reshape(*continuous.shape[:-1], -1)
        x = torch.cat([continuous, emb_flat], dim=-1)
        x = F.silu(self.input_proj(self.input_norm(x)))
        for block in self.res_blocks:
            x = block(x)
        return x

    def forward_sequence(
        self,
        continuous: torch.Tensor,
        action_ids: torch.Tensor,
        hidden: torch.Tensor,
        dones: torch.Tensor | None = None,
    ) -> Tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Forward pass over a sequence `(B, T, ...)` with optional episode-done masking.

        `dones` has shape `(B, T)` where `dones[b, t] == 1.0` means step `t` begins
        a new episode (so hidden state is reset *before* processing step `t`).
        """
        enc = self._encode(continuous, action_ids)  # (B, T, H)

        if dones is None or not torch.any(dones > 0.5):
            gru_out, next_hidden = self.gru(enc, hidden)
        else:
            # Step-wise reset only when episodes terminate inside the chunk
            B, T, _ = enc.shape
            outputs = []
            h = hidden
            for t in range(T):
                mask = (1.0 - dones[:, t]).view(1, B, 1)
                h = h * mask
                out_t, h = self.gru(enc[:, t : t + 1, :], h)
                outputs.append(out_t)
            gru_out = torch.cat(outputs, dim=1)
            next_hidden = h

        features = self.out_norm(gru_out)
        logits = [head(features) for head in self.actor_heads]
        values = self.critic_head(features).squeeze(-1)  # (B, T)
        return logits, values, next_hidden

    @torch.no_grad()
    def act(
        self,
        continuous: torch.Tensor,
        action_ids: torch.Tensor,
        hidden: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step inference for batched envs `(B, ...)`.

        Returns `(actions [B, 3], log_probs [B], values [B], next_hidden)`.
        """
        logits, values, next_hidden = self.forward_sequence(
            continuous.unsqueeze(1), action_ids.unsqueeze(1), hidden
        )
        actions_list = []
        log_prob_sum = torch.zeros(continuous.shape[0], device=continuous.device)
        for head_logits in logits:
            dist = Categorical(logits=head_logits.squeeze(1))
            a = dist.probs.argmax(dim=-1) if deterministic else dist.sample()
            actions_list.append(a)
            log_prob_sum = log_prob_sum + dist.log_prob(a)

        actions = torch.stack(actions_list, dim=-1)  # (B, 3)
        return actions, log_prob_sum, values.squeeze(1), next_hidden

    def evaluate_actions(
        self,
        continuous: torch.Tensor,
        action_ids: torch.Tensor,
        actions: torch.Tensor,
        hidden: torch.Tensor,
        dones: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate log-probs, entropy, and values for PPO sequence chunks `(B, T, ...)`."""
        logits, values, _ = self.forward_sequence(continuous, action_ids, hidden, dones)
        log_prob_sum = torch.zeros_like(values)
        entropy_sum = torch.zeros_like(values)
        for i, head_logits in enumerate(logits):
            dist = Categorical(logits=head_logits)
            log_prob_sum = log_prob_sum + dist.log_prob(actions[..., i])
            entropy_sum = entropy_sum + dist.entropy()
        return log_prob_sum, entropy_sum, values

    def bc_loss(
        self,
        continuous: torch.Tensor,
        action_ids: torch.Tensor,
        target_actions: torch.Tensor,
        hidden: torch.Tensor | None = None,
        dones: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Behavioral Cloning cross-entropy loss over factored controller targets `(B, T, 3)`."""
        if hidden is None:
            hidden = self.initial_hidden(continuous.shape[0], device=continuous.device)
        logits, _, _ = self.forward_sequence(continuous, action_ids, hidden, dones)
        loss = torch.tensor(0.0, device=continuous.device)
        for i, head_logits in enumerate(logits):
            loss = loss + F.cross_entropy(
                head_logits.reshape(-1, head_logits.shape[-1]),
                target_actions[..., i].reshape(-1).long(),
            )
        return loss

    def save(self, path: str, metadata: dict | None = None) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        torch.save(
            {
                "state_dict": self.state_dict(),
                "continuous_dim": self.continuous_dim,
                "action_dims": self.action_dims,
                "model_config": asdict(self.config),
                "metadata": metadata or {},
            },
            tmp_path,
        )
        os.replace(tmp_path, target)

    @classmethod
    def load(
        cls, path: str, device: torch.device | str = "cpu"
    ) -> Tuple["RecurrentActorCritic", dict]:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = ModelConfig(**ckpt["model_config"])
        model = cls(
            continuous_dim=ckpt["continuous_dim"],
            action_dims=tuple(ckpt["action_dims"]),
            config=cfg,
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        return model, ckpt.get("metadata", {})

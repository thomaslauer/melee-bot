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


class ConditionedHead(nn.Module):
    """Small nonlinear MLP head for state-dependent autoregressive action conditioning."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(F.silu(self.fc(x)))


class RecurrentActorCritic(nn.Module):
    """Recurrent Actor-Critic for Melee with factored MultiDiscrete controller heads.

    Observation dict inputs:
      - `continuous`: float tensor of shape `(..., obs_dim)`
      - `action_ids`: long tensor of shape `(..., 2)` -> `[self_action_id, opp_action_id]`

    When `config.autoregressive_heads=True`, the 3 factored heads condition
    sequentially in `button -> main_stick -> c_stick` order while preserving
    canonical `(main_stick, c_stick, button)` external tensor ordering.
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
        self.autoregressive_heads = bool(self.config.autoregressive_heads)
        if self.autoregressive_heads and len(self.action_dims) != 3:
            raise ValueError(
                f"autoregressive_heads requires 3 action dims, got {self.action_dims}"
            )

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

        # Factored actor heads indexed in canonical order: [0: main_stick, 1: c_stick, 2: button]
        if self.autoregressive_heads:
            e_dim = self.config.ar_embed_dim
            ar_h = self.config.ar_hidden_dim
            self.ar_btn_embed = nn.Embedding(self.action_dims[2], e_dim)
            self.ar_main_embed = nn.Embedding(self.action_dims[0], e_dim)
            self.actor_heads = nn.ModuleList(
                [
                    ConditionedHead(self.config.hidden_dim + e_dim, ar_h, self.action_dims[0]),
                    ConditionedHead(self.config.hidden_dim + 2 * e_dim, ar_h, self.action_dims[1]),
                    nn.Linear(self.config.hidden_dim, self.action_dims[2]),
                ]
            )
        else:
            self.ar_btn_embed = None
            self.ar_main_embed = None
            self.actor_heads = nn.ModuleList(
                [nn.Linear(self.config.hidden_dim, n) for n in self.action_dims]
            )

        # Value head
        self.critic_head = nn.Linear(self.config.hidden_dim, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for name, param in self.named_parameters():
            if "weight" in name and param.ndim >= 2:
                if "actor_heads" in name and (not name.endswith(".fc.weight")):
                    nn.init.orthogonal_(param, gain=0.01)
                elif "critic_head" in name:
                    nn.init.orthogonal_(param, gain=1.0)
                else:
                    nn.init.orthogonal_(param, gain=2**0.5)
            elif "bias" in name:
                nn.init.zeros_(param)

        # Optional positive prior on neutral button (None) and neutral C-stick
        # so early pure-RL exploration actually dashes, runs, and spaces cleanly.
        bias_val = float(self.config.neutral_action_bias)
        if bias_val != 0.0 and len(self.actor_heads) == 3:
            c_head = self.actor_heads[1]
            btn_head = self.actor_heads[2]
            with torch.no_grad():
                if isinstance(c_head, ConditionedHead):
                    c_head.out.bias[0] = bias_val
                else:
                    c_head.bias[0] = bias_val
                if isinstance(btn_head, ConditionedHead):
                    btn_head.out.bias[0] = bias_val
                else:
                    btn_head.bias[0] = bias_val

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

    def _forward_backbone(
        self,
        continuous: torch.Tensor,
        action_ids: torch.Tensor,
        hidden: torch.Tensor,
        dones: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run encoder + GRU + output norm + value head over `(B, T, ...)`."""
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
        values = self.critic_head(features).squeeze(-1)  # (B, T)
        return features, values, next_hidden

    def _logits_from_features(
        self,
        features: torch.Tensor,
        actions: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Compute canonical `[main_logits, c_logits, btn_logits]` from trunk features."""
        if not self.autoregressive_heads:
            return [head(features) for head in self.actor_heads]

        assert self.ar_btn_embed is not None and self.ar_main_embed is not None
        btn_logits = self.actor_heads[2](features)
        if actions is not None:
            btn_idx = actions[..., 2].long().clamp(0, self.action_dims[2] - 1)
            main_idx = actions[..., 0].long().clamp(0, self.action_dims[0] - 1)
            btn_emb = self.ar_btn_embed(btn_idx)
            main_logits = self.actor_heads[0](torch.cat([features, btn_emb], dim=-1))
            main_emb = self.ar_main_embed(main_idx)
            c_logits = self.actor_heads[1](torch.cat([features, btn_emb, main_emb], dim=-1))
        else:
            btn_idx = btn_logits.argmax(dim=-1)
            btn_emb = self.ar_btn_embed(btn_idx)
            main_logits = self.actor_heads[0](torch.cat([features, btn_emb], dim=-1))
            main_idx = main_logits.argmax(dim=-1)
            main_emb = self.ar_main_embed(main_idx)
            c_logits = self.actor_heads[1](torch.cat([features, btn_emb, main_emb], dim=-1))
        return [main_logits, c_logits, btn_logits]

    def forward_sequence(
        self,
        continuous: torch.Tensor,
        action_ids: torch.Tensor,
        hidden: torch.Tensor,
        dones: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
    ) -> Tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Forward pass over a sequence `(B, T, ...)` with optional episode-done masking.

        `dones` has shape `(B, T)` where `dones[b, t] == 1.0` means step `t` begins
        a new episode (so hidden state is reset *before* processing step `t`).
        When `autoregressive_heads=True`, pass `actions` of shape `(B, T, 3)` for
        teacher-forced conditioning; otherwise greedy argmax conditioning is used.
        """
        features, values, next_hidden = self._forward_backbone(
            continuous, action_ids, hidden, dones
        )
        logits = self._logits_from_features(features, actions=actions)
        return logits, values, next_hidden

    @torch.no_grad()
    def act_with_diagnostics(
        self,
        continuous: torch.Tensor,
        action_ids: torch.Tensor,
        hidden: torch.Tensor,
        deterministic: bool = False,
    ) -> dict[str, object]:
        """Single-step inference returning actions, critic value, head probs, and entropies."""
        features, values, next_hidden = self._forward_backbone(
            continuous.unsqueeze(1), action_ids.unsqueeze(1), hidden
        )
        feat = features.squeeze(1)  # (B, H)

        if not self.autoregressive_heads:
            actions_list = []
            probs_list = []
            entropies_list = []
            log_prob_sum = torch.zeros(continuous.shape[0], device=continuous.device)
            for head in self.actor_heads:
                dist = Categorical(logits=head(feat))
                a = dist.probs.argmax(dim=-1) if deterministic else dist.sample()
                actions_list.append(a)
                probs_list.append(dist.probs)
                entropies_list.append(dist.entropy())
                log_prob_sum = log_prob_sum + dist.log_prob(a)
            actions = torch.stack(actions_list, dim=-1)
            return {
                "actions": actions,
                "log_probs": log_prob_sum,
                "values": values.squeeze(1),
                "next_hidden": next_hidden,
                "probs": probs_list,
                "entropies": entropies_list,
            }

        assert self.ar_btn_embed is not None and self.ar_main_embed is not None
        dist_btn = Categorical(logits=self.actor_heads[2](feat))
        a_btn = dist_btn.probs.argmax(dim=-1) if deterministic else dist_btn.sample()
        btn_emb = self.ar_btn_embed(a_btn)

        dist_main = Categorical(logits=self.actor_heads[0](torch.cat([feat, btn_emb], dim=-1)))
        a_main = dist_main.probs.argmax(dim=-1) if deterministic else dist_main.sample()
        main_emb = self.ar_main_embed(a_main)

        dist_c = Categorical(
            logits=self.actor_heads[1](torch.cat([feat, btn_emb, main_emb], dim=-1))
        )
        a_c = dist_c.probs.argmax(dim=-1) if deterministic else dist_c.sample()

        actions = torch.stack([a_main, a_c, a_btn], dim=-1)
        log_prob_sum = (
            dist_btn.log_prob(a_btn)
            + dist_main.log_prob(a_main)
            + dist_c.log_prob(a_c)
        )
        return {
            "actions": actions,
            "log_probs": log_prob_sum,
            "values": values.squeeze(1),
            "next_hidden": next_hidden,
            "probs": [dist_main.probs, dist_c.probs, dist_btn.probs],
            "entropies": [dist_main.entropy(), dist_c.entropy(), dist_btn.entropy()],
        }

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
        out = self.act_with_diagnostics(
            continuous, action_ids, hidden, deterministic=deterministic
        )
        return (
            out["actions"],  # type: ignore[return-value]
            out["log_probs"],  # type: ignore[return-value]
            out["values"],  # type: ignore[return-value]
            out["next_hidden"],  # type: ignore[return-value]
        )

    def evaluate_actions(
        self,
        continuous: torch.Tensor,
        action_ids: torch.Tensor,
        actions: torch.Tensor,
        hidden: torch.Tensor,
        dones: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate log-probs, entropy, and values for PPO sequence chunks `(B, T, ...)`."""
        logits, values, _ = self.forward_sequence(
            continuous, action_ids, hidden, dones, actions=actions
        )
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
        logits, _, _ = self.forward_sequence(
            continuous, action_ids, hidden, dones, actions=target_actions
        )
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

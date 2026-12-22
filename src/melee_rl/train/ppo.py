"""Recurrent PPO with truncated BPTT, CPU curriculum, and PFSP self-play."""

from __future__ import annotations

import random
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import mlflow
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from melee_rl.config import DolphinConfig, EnvConfig, ModelConfig, PPOConfig
from melee_rl.env.observation import continuous_obs_dim
from melee_rl.env.vec_env import MeleeVecEnv
from melee_rl.model.policy import ACTION_DIMS, RecurrentActorCritic


class RecurrentRolloutBuffer:
    """Stores `(T, N)` rollout transitions plus GRU hidden states for truncated BPTT."""

    def __init__(
        self,
        rollout_steps: int,
        num_workers: int,
        continuous_dim: int,
        hidden_dim: int,
        gru_layers: int = 1,
    ) -> None:
        self.T = rollout_steps
        self.N = num_workers
        self.continuous = np.zeros((rollout_steps, num_workers, continuous_dim), dtype=np.float32)
        self.action_ids = np.zeros((rollout_steps, num_workers, 2), dtype=np.int64)
        self.actions = np.zeros((rollout_steps, num_workers, 3), dtype=np.int64)
        self.log_probs = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.rewards = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.dones = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.values = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.hiddens = np.zeros(
            (rollout_steps, gru_layers, num_workers, hidden_dim), dtype=np.float32
        )
        self.advantages = np.zeros((rollout_steps, num_workers), dtype=np.float32)
        self.returns = np.zeros((rollout_steps, num_workers), dtype=np.float32)

    def compute_gae(
        self,
        last_values: np.ndarray,
        last_dones: np.ndarray,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        last_gae = np.zeros(self.N, dtype=np.float32)
        for t in reversed(range(self.T)):
            if t == self.T - 1:
                next_non_terminal = 1.0 - last_dones
                next_val = last_values
            else:
                next_non_terminal = 1.0 - self.dones[t + 1]
                next_val = self.values[t + 1]
            delta = self.rewards[t] + gamma * next_val * next_non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            self.advantages[t] = last_gae
        self.returns = self.advantages + self.values


def ppo_update(
    policy: RecurrentActorCritic,
    optimizer: torch.optim.Optimizer,
    buf: RecurrentRolloutBuffer,
    cfg: PPOConfig,
    ent_coef: float,
    device: torch.device,
) -> Dict[str, float]:
    """Perform Recurrent PPO epochs over `(num_chunks, seq_len)` sequences."""
    T, N = buf.T, buf.N
    seq_len = min(cfg.seq_len, T)
    assert T % seq_len == 0, f"rollout_steps ({T}) must be divisible by seq_len ({seq_len})"
    num_time_chunks = T // seq_len
    total_chunks = num_time_chunks * N

    # Normalize advantages across the full rollout batch
    adv = buf.advantages
    adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

    # Reshape (T, N, ...) -> (num_time_chunks, seq_len, N, ...) -> (total_chunks, seq_len, ...)
    def to_chunks(arr: np.ndarray) -> torch.Tensor:
        reshaped = arr.reshape(num_time_chunks, seq_len, N, *arr.shape[2:])
        transposed = np.transpose(reshaped, (0, 2, 1, *range(3, reshaped.ndim)))
        flat = transposed.reshape(total_chunks, seq_len, *arr.shape[2:])
        return torch.as_tensor(flat, device=device)

    b_cont = to_chunks(buf.continuous)
    b_act_ids = to_chunks(buf.action_ids)
    b_actions = to_chunks(buf.actions)
    b_log_probs = to_chunks(buf.log_probs)
    b_dones = to_chunks(buf.dones)
    b_values = to_chunks(buf.values)
    b_adv = to_chunks(adv_norm)
    b_returns = to_chunks(buf.returns)

    # Initial hidden state for each chunk: buf.hiddens[chunk_start_t] -> (L, N, H)
    chunk_starts = np.arange(0, T, seq_len)
    h_starts = buf.hiddens[chunk_starts]  # (num_time_chunks, L, N, H)
    h_starts = np.transpose(h_starts, (0, 2, 1, 3)).reshape(
        total_chunks, buf.hiddens.shape[1], buf.hiddens.shape[3]
    )  # (total_chunks, L, H)
    b_hiddens = torch.as_tensor(h_starts, device=device)

    minibatch_size = max(1, total_chunks // cfg.num_minibatches)
    pg_losses, v_losses, entropies, approx_kls = [], [], [], []
    grad_steps_taken = 0

    policy.train()
    for _ in range(cfg.num_epochs):
        perm = torch.randperm(total_chunks, device=device)
        for start in range(0, total_chunks, minibatch_size):
            mb_idx = perm[start : start + minibatch_size]
            mb_h = b_hiddens[mb_idx].transpose(0, 1).contiguous()  # (L, B, H)

            new_log_prob, entropy, new_value = policy.evaluate_actions(
                b_cont[mb_idx],
                b_act_ids[mb_idx],
                b_actions[mb_idx],
                mb_h,
                b_dones[mb_idx],
            )
            log_ratio = new_log_prob - b_log_probs[mb_idx]
            ratio = log_ratio.exp()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                approx_kls.append(approx_kl)

            mb_adv = b_adv[mb_idx]
            pg_loss1 = -mb_adv * ratio
            pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()

            # Clipped value loss
            v_pred_clipped = b_values[mb_idx] + torch.clamp(
                new_value - b_values[mb_idx], -cfg.clip_coef, cfg.clip_coef
            )
            v_loss_unclipped = (new_value - b_returns[mb_idx]) ** 2
            v_loss_clipped = (v_pred_clipped - b_returns[mb_idx]) ** 2
            v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

            ent_loss = entropy.mean()
            loss = pg_loss - ent_coef * ent_loss + cfg.vf_coef * v_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            optimizer.step()
            grad_steps_taken += 1

            pg_losses.append(pg_loss.item())
            v_losses.append(v_loss.item())
            entropies.append(ent_loss.item())

    return {
        "pg_loss": float(np.mean(pg_losses)),
        "v_loss": float(np.mean(v_losses)),
        "entropy": float(np.mean(entropies)),
        "approx_kl": float(np.mean(approx_kls)),
        "grad_steps": float(grad_steps_taken),
    }


class CurriculumManager:
    """Manages CPU level progression (Lv1 -> Lv9) and PFSP self-play checkpoint pool."""

    def __init__(self, cfg: PPOConfig) -> None:
        self.cfg = cfg
        self.level_idx = 0
        self.win_history: Deque[float] = deque(maxlen=cfg.curriculum_window)
        self.checkpoints: List[str] = []
        self.self_play_active = False

    @property
    def current_cpu_level(self) -> int:
        return self.cfg.curriculum_levels[self.level_idx]

    def record_episode(self, won: bool) -> bool:
        """Record a completed episode. Returns True if CPU level advanced."""
        self.win_history.append(1.0 if won else 0.0)
        if (
            len(self.win_history) >= self.cfg.curriculum_window
            and float(np.mean(self.win_history)) >= self.cfg.curriculum_win_threshold
        ):
            if self.level_idx + 1 < len(self.cfg.curriculum_levels):
                self.level_idx += 1
                self.win_history.clear()
                if self.current_cpu_level >= self.cfg.enable_self_play_after_level:
                    self.self_play_active = True
                return True
            self.self_play_active = True
        return False

    def register_checkpoint(self, path: str) -> None:
        if path not in self.checkpoints:
            self.checkpoints.append(path)

    def state_dict(self) -> dict:
        return {
            "level_idx": self.level_idx,
            "win_history": list(self.win_history),
            "checkpoints": list(self.checkpoints),
            "self_play_active": self.self_play_active,
        }

    def load_state_dict(self, state: dict) -> None:
        max_idx = max(0, len(self.cfg.curriculum_levels) - 1)
        self.level_idx = int(min(max(0, state.get("level_idx", 0)), max_idx))
        self.win_history = deque(
            [float(x) for x in state.get("win_history", [])],
            maxlen=self.cfg.curriculum_window,
        )
        self.checkpoints = [
            p for p in state.get("checkpoints", []) if Path(p).exists()
        ]
        self.self_play_active = bool(state.get("self_play_active", False))

    def restore_cpu_level(self, cpu_level: int) -> None:
        """Fallback restoration for older checkpoints storing only `cpu_level`."""
        for idx, lvl in enumerate(self.cfg.curriculum_levels):
            if lvl >= cpu_level:
                self.level_idx = idx
                break
        else:
            self.level_idx = len(self.cfg.curriculum_levels) - 1
        if self.current_cpu_level >= self.cfg.enable_self_play_after_level:
            self.self_play_active = True

    def sample_opponent_spec(self) -> dict:
        if (
            self.self_play_active
            and self.checkpoints
            and random.random() < self.cfg.self_play_ratio
        ):
            # PFSP-style bias toward more recent checkpoints
            weights = np.linspace(0.5, 2.0, len(self.checkpoints))
            weights /= weights.sum()
            chosen = str(np.random.choice(self.checkpoints, p=weights))
            return {"kind": "checkpoint", "path": chosen}
        return {"kind": "cpu", "level": self.current_cpu_level}


def compute_schedules(
    global_step: int, ppo_cfg: PPOConfig, base_shaping_scale: float
) -> Tuple[float, float, float]:
    """Return `(lr_now, ent_now, shaping_now)` as a continuous function of `global_step`."""
    frac = min(1.0, max(0.0, global_step / max(1, ppo_cfg.total_steps)))
    lr_now = ppo_cfg.learning_rate + frac * (ppo_cfg.lr_end - ppo_cfg.learning_rate)
    ent_now = ppo_cfg.ent_coef_start + frac * (ppo_cfg.ent_coef_end - ppo_cfg.ent_coef_start)
    shaping_frac = max(0.0, 1.0 - global_step / max(1, ppo_cfg.shaping_anneal_steps))
    shaping_now = shaping_frac * base_shaping_scale
    return float(lr_now), float(ent_now), float(shaping_now)


def train_ppo(
    dolphin_cfg: DolphinConfig,
    env_cfg: EnvConfig,
    model_cfg: ModelConfig,
    ppo_cfg: PPOConfig,
    resume_from: Optional[str] = None,
) -> Path:
    """Run full Recurrent PPO training loop and return path to latest checkpoint."""
    random.seed(ppo_cfg.seed)
    np.random.seed(ppo_cfg.seed)
    torch.manual_seed(ppo_cfg.seed)

    save_dir = Path(ppo_cfg.save_dir)
    ckpt_dir = save_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(save_dir / "tb"))

    mlflow_ctx = nullcontext()
    if ppo_cfg.enable_mlflow:
        Path("runs").mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(ppo_cfg.mlflow_tracking_uri)
        mlflow.set_experiment(ppo_cfg.mlflow_experiment)
        mlflow_ctx = mlflow.start_run(run_name=ppo_cfg.mlflow_run_name or save_dir.name)

    device = torch.device(ppo_cfg.device)
    cont_dim = continuous_obs_dim(env_cfg.max_projectiles)

    resume_meta: dict = {}
    if resume_from:
        policy, resume_meta = RecurrentActorCritic.load(resume_from, device=device)
    else:
        policy = RecurrentActorCritic(
            continuous_dim=cont_dim, action_dims=ACTION_DIMS, config=model_cfg
        ).to(device)

    optimizer = torch.optim.Adam(policy.parameters(), lr=ppo_cfg.learning_rate, eps=1e-5)
    if "optimizer_state_dict" in resume_meta:
        optimizer.load_state_dict(resume_meta["optimizer_state_dict"])

    curriculum = CurriculumManager(ppo_cfg)
    if "curriculum_state" in resume_meta:
        curriculum.load_state_dict(resume_meta["curriculum_state"])
    elif "cpu_level" in resume_meta:
        curriculum.restore_cpu_level(int(resume_meta["cpu_level"]))
    # Also pick up any existing checkpoints in save_dir/checkpoints/
    for existing_ckpt in sorted(ckpt_dir.glob("ckpt_step_*.pt")):
        curriculum.register_checkpoint(str(existing_ckpt))

    env_cfg.cpu_level = curriculum.current_cpu_level

    vec_env = MeleeVecEnv(
        num_workers=ppo_cfg.num_workers,
        dolphin_config=dolphin_cfg,
        env_config=env_cfg,
    )

    buf = RecurrentRolloutBuffer(
        rollout_steps=ppo_cfg.rollout_steps,
        num_workers=ppo_cfg.num_workers,
        continuous_dim=cont_dim,
        hidden_dim=model_cfg.hidden_dim,
        gru_layers=model_cfg.gru_layers,
    )

    steps_per_update = ppo_cfg.rollout_steps * ppo_cfg.num_workers
    start_step = int(resume_meta.get("global_step", 0))
    start_update = int(resume_meta.get("update", 0))
    grad_step = int(resume_meta.get("grad_step", start_update * ppo_cfg.num_epochs * ppo_cfg.num_minibatches))
    global_step = start_step
    remaining_steps = max(0, ppo_cfg.total_steps - start_step)
    num_updates = max(1, remaining_steps // steps_per_update) if remaining_steps > 0 else 0
    total_updates = start_update + num_updates
    latest_path = save_dir / "latest.pt"

    if resume_from:
        lr_init, ent_init, shaping_init = compute_schedules(
            global_step, ppo_cfg, env_cfg.shaping_scale
        )
        print(
            f"Resumed from {resume_from} at step={global_step} (update={start_update}) | "
            f"LR={lr_init:.2e} | Ent={ent_init:.4f} | Shaping={shaping_init:.3f} | "
            f"CPU=Lv{curriculum.current_cpu_level} | "
            f"OptimizerRestored={'optimizer_state_dict' in resume_meta}",
            flush=True,
        )

    with mlflow_ctx:
        if ppo_cfg.enable_mlflow:
            params = {
                **{f"env.{k}": v for k, v in asdict(env_cfg).items()},
                **{f"model.{k}": v for k, v in asdict(model_cfg).items()},
                **{
                    f"ppo.{k}": str(v) if isinstance(v, list) else v
                    for k, v in asdict(ppo_cfg).items()
                    if not k.startswith("mlflow_")
                },
                "resume.from": str(resume_from) if resume_from else "",
                "resume.start_step": start_step,
            }
            mlflow.log_params(params)

        try:
            obs = vec_env.reset()
            hidden = policy.initial_hidden(ppo_cfg.num_workers, device=device)
            next_done = np.zeros(ppo_cfg.num_workers, dtype=np.float32)

            recent_wins: Deque[float] = deque(maxlen=50)
            recent_stock_diffs: Deque[float] = deque(maxlen=50)
            start_time = time.perf_counter()

            for update in range(start_update + 1, total_updates + 1):
                lr_now, ent_now, shaping_now = compute_schedules(
                    global_step, ppo_cfg, env_cfg.shaping_scale
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                vec_env.set_shaping_scale(shaping_now)

                policy.eval()
                for t in range(ppo_cfg.rollout_steps):
                    buf.continuous[t] = obs["continuous"]
                    buf.action_ids[t] = obs["action_ids"]
                    buf.dones[t] = next_done
                    buf.hiddens[t] = hidden.detach().cpu().numpy()

                    cont_t = torch.from_numpy(obs["continuous"]).to(device)
                    act_ids_t = torch.from_numpy(obs["action_ids"]).to(device)
                    # Reset hidden states for envs that just started a new episode
                    done_mask = torch.from_numpy(1.0 - next_done).to(device).view(1, -1, 1)
                    hidden = hidden * done_mask

                    actions_t, log_probs_t, values_t, hidden = policy.act(
                        cont_t, act_ids_t, hidden, deterministic=False
                    )
                    actions_np = actions_t.cpu().numpy()

                    next_obs, rewards, dones, infos = vec_env.step(actions_np)

                    buf.actions[t] = actions_np
                    buf.log_probs[t] = log_probs_t.cpu().numpy()
                    buf.rewards[t] = rewards
                    buf.values[t] = values_t.cpu().numpy()

                    for w_idx, info in enumerate(infos):
                        if "episode" in info:
                            ep = info["episode"]
                            recent_wins.append(1.0 if ep["won"] else 0.0)
                            recent_stock_diffs.append(float(ep["stock_diff"]))
                            advanced = curriculum.record_episode(ep["won"])
                            if advanced:
                                vec_env.set_all_cpu_level(curriculum.current_cpu_level)
                            elif curriculum.self_play_active:
                                vec_env.set_opponent(w_idx, curriculum.sample_opponent_spec())

                    obs = next_obs
                    next_done = dones
                    global_step += ppo_cfg.num_workers

                # Bootstrap final value for GAE
                with torch.no_grad():
                    cont_t = torch.from_numpy(obs["continuous"]).to(device)
                    act_ids_t = torch.from_numpy(obs["action_ids"]).to(device)
                    done_mask = torch.from_numpy(1.0 - next_done).to(device).view(1, -1, 1)
                    _, _, next_values_t, _ = policy.act(
                        cont_t, act_ids_t, hidden * done_mask, deterministic=False
                    )
                    next_values = next_values_t.cpu().numpy()

                buf.compute_gae(next_values, next_done, ppo_cfg.gamma, ppo_cfg.gae_lambda)
                metrics = ppo_update(policy, optimizer, buf, ppo_cfg, ent_now, device)
                grad_step += int(metrics["grad_steps"])

                elapsed = time.perf_counter() - start_time
                sps = (global_step - start_step) / max(1e-6, elapsed)
                fps = sps * env_cfg.frame_skip
                win_rate = float(np.mean(recent_wins)) if recent_wins else 0.0
                stock_diff = float(np.mean(recent_stock_diffs)) if recent_stock_diffs else 0.0
                mean_reward = float(buf.rewards.mean())

                log_dict = {
                    "train/pg_loss": metrics["pg_loss"],
                    "train/v_loss": metrics["v_loss"],
                    "train/entropy": metrics["entropy"],
                    "train/approx_kl": metrics["approx_kl"],
                    "train/lr": lr_now,
                    "train/mean_step_reward": mean_reward,
                    "train/ppo_update": float(update),
                    "train/grad_step": float(grad_step),
                    "perf/steps_per_sec": sps,
                    "perf/game_fps": fps,
                    "eval/win_rate": win_rate,
                    "eval/avg_stock_diff": stock_diff,
                    "curriculum/cpu_level": float(curriculum.current_cpu_level),
                }
                for k, v in log_dict.items():
                    writer.add_scalar(k, v, global_step)
                if ppo_cfg.enable_mlflow:
                    mlflow.log_metrics(log_dict, step=global_step)

                print(
                    f"[Update {update}/{total_updates} | Steps {global_step}] "
                    f"FPS={fps:.0f} | LR={lr_now:.2e} | CPU=Lv{curriculum.current_cpu_level} | "
                    f"WinRate={win_rate:.1%} | StockDiff={stock_diff:+.2f} | "
                    f"PG={metrics['pg_loss']:.4f} | V={metrics['v_loss']:.4f} | Ent={metrics['entropy']:.3f}",
                    flush=True,
                )

                meta = {
                    "global_step": global_step,
                    "update": update,
                    "grad_step": grad_step,
                    "cpu_level": curriculum.current_cpu_level,
                    "curriculum_state": curriculum.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "env_config": asdict(env_cfg),
                }
                policy.save(str(latest_path), metadata=meta)
                if update % ppo_cfg.checkpoint_interval_updates == 0 or update == total_updates:
                    ckpt_path = ckpt_dir / f"ckpt_step_{global_step}.pt"
                    policy.save(str(ckpt_path), metadata=meta)
                    curriculum.register_checkpoint(str(ckpt_path))

            if ppo_cfg.enable_mlflow and latest_path.exists():
                mlflow.log_artifact(str(latest_path), artifact_path="checkpoints")
        finally:
            vec_env.close()
            writer.close()

    return latest_path

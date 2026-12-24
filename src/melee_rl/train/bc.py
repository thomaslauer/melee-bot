"""Behavioral Cloning (BC) trainer for RecurrentActorCritic on Slippi replay shards."""

from __future__ import annotations

import random
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from melee_rl.config import ModelConfig
from melee_rl.model.policy import ACTION_DIMS, RecurrentActorCritic

BUTTON_NAMES: tuple[str, ...] = ("None", "A", "B", "Y", "Z", "L")
REQUIRED_SHARD_KEYS: tuple[str, ...] = (
    "continuous",
    "action_ids",
    "target_actions",
    "dones",
)


def load_shard(path: str | Path) -> dict[str, Any]:
    """Load and validate a single BC replay shard `.pt` dictionary."""
    shard_path = Path(path)
    data = torch.load(shard_path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict):
        raise TypeError(f"Expected shard dict in {shard_path}, got {type(data).__name__}")
    missing = [k for k in REQUIRED_SHARD_KEYS if k not in data]
    if missing:
        raise ValueError(f"Shard {shard_path} missing required keys: {missing}")

    continuous = torch.as_tensor(data["continuous"], dtype=torch.float32)
    action_ids = torch.as_tensor(data["action_ids"], dtype=torch.int64)
    target_actions = torch.as_tensor(data["target_actions"], dtype=torch.int64)
    dones = torch.as_tensor(data["dones"], dtype=torch.float32)

    n = continuous.shape[0]
    if continuous.ndim != 2:
        raise ValueError(f"continuous must be 2D (N, D), got {tuple(continuous.shape)}")
    if action_ids.shape != (n, 2):
        raise ValueError(f"action_ids must be ({n}, 2), got {tuple(action_ids.shape)}")
    if target_actions.shape != (n, 3):
        raise ValueError(f"target_actions must be ({n}, 3), got {tuple(target_actions.shape)}")
    if dones.shape != (n,):
        raise ValueError(f"dones must be ({n},), got {tuple(dones.shape)}")

    return {
        "continuous": continuous,
        "action_ids": action_ids,
        "target_actions": target_actions,
        "dones": dones,
        "meta": data.get("meta", {}),
    }


def _discover_shard_paths(shards_dir: str | Path) -> list[Path]:
    root = Path(shards_dir)
    if not root.exists():
        raise FileNotFoundError(f"Shards directory does not exist: {root}")
    paths = sorted(root.glob("shard_*.pt"))
    if not paths:
        paths = sorted(root.glob("*.pt"))
    if not paths:
        raise FileNotFoundError(f"No .pt shard files found in {root}")
    return paths


def _extract_trajectories(shards: Sequence[dict[str, Any]]) -> list[dict[str, torch.Tensor]]:
    """Split loaded shards into individual trajectories using `dones > 0.5` boundaries."""
    trajectories: list[dict[str, torch.Tensor]] = []
    for shard in shards:
        cont = shard["continuous"]
        aids = shard["action_ids"]
        tacts = shard["target_actions"]
        dones = shard["dones"].clone()
        n = cont.shape[0]
        if n == 0:
            continue
        # Every shard starts a fresh trajectory at index 0
        dones[0] = 1.0
        starts = torch.nonzero(dones > 0.5, as_tuple=False).flatten().tolist()
        if not starts or starts[0] != 0:
            starts = [0] + starts
        for idx, start in enumerate(starts):
            end = starts[idx + 1] if idx + 1 < len(starts) else n
            if end <= start:
                continue
            seg_dones = dones[start:end].clone()
            seg_dones[0] = 1.0
            trajectories.append(
                {
                    "continuous": cont[start:end],
                    "action_ids": aids[start:end],
                    "target_actions": tacts[start:end],
                    "dones": seg_dones,
                }
            )
    return trajectories


class BCDataset(Dataset):
    """Chunked sequence dataset slicing BC shards into `(seq_len, ...)` truncated-BPTT windows.

    Preserves exact `dones` flags so `RecurrentActorCritic.bc_loss()` resets the GRU
    hidden state whenever a new trajectory begins mid-chunk.
    """

    def __init__(
        self,
        shards: str | Path | dict[str, Any] | Sequence[str | Path | dict[str, Any]],
        seq_len: int = 128,
        stride: int | None = None,
    ) -> None:
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")
        self.seq_len = int(seq_len)
        self.stride = int(stride) if stride is not None else self.seq_len
        if self.stride <= 0:
            raise ValueError(f"stride must be positive, got {self.stride}")

        if isinstance(shards, (str, Path)):
            p = Path(shards)
            if p.is_dir():
                loaded = [load_shard(sp) for sp in _discover_shard_paths(p)]
            else:
                loaded = [load_shard(p)]
        elif isinstance(shards, dict):
            loaded = [shards]
        else:
            loaded = [
                load_shard(item) if isinstance(item, (str, Path)) else item for item in shards
            ]

        cont_chunks: list[torch.Tensor] = []
        aids_chunks: list[torch.Tensor] = []
        tacts_chunks: list[torch.Tensor] = []
        dones_chunks: list[torch.Tensor] = []
        continuous_dim: int | None = None

        for shard in loaded:
            cont = torch.as_tensor(shard["continuous"], dtype=torch.float32)
            aids = torch.as_tensor(shard["action_ids"], dtype=torch.int64)
            tacts = torch.as_tensor(shard["target_actions"], dtype=torch.int64)
            dones = torch.as_tensor(shard["dones"], dtype=torch.float32).clone()

            n = cont.shape[0]
            if n < self.seq_len:
                continue
            if continuous_dim is None:
                continuous_dim = int(cont.shape[1])
            elif cont.shape[1] != continuous_dim:
                raise ValueError(
                    f"Inconsistent continuous_dim across shards: {cont.shape[1]} != {continuous_dim}"
                )

            dones[0] = 1.0
            if self.stride == self.seq_len:
                num_chunks = n // self.seq_len
                usable = num_chunks * self.seq_len
                cont_chunks.append(cont[:usable].reshape(num_chunks, self.seq_len, continuous_dim))
                aids_chunks.append(aids[:usable].reshape(num_chunks, self.seq_len, 2))
                tacts_chunks.append(tacts[:usable].reshape(num_chunks, self.seq_len, 3))
                dones_chunks.append(dones[:usable].reshape(num_chunks, self.seq_len))
            else:
                for start in range(0, n - self.seq_len + 1, self.stride):
                    end = start + self.seq_len
                    cont_chunks.append(cont[start:end].unsqueeze(0))
                    aids_chunks.append(aids[start:end].unsqueeze(0))
                    tacts_chunks.append(tacts[start:end].unsqueeze(0))
                    dones_chunks.append(dones[start:end].unsqueeze(0))

        if not cont_chunks or continuous_dim is None:
            raise ValueError(
                f"No full sequence chunks of length seq_len={self.seq_len} could be formed."
            )

        if len(cont_chunks) == 1:
            self.continuous = cont_chunks[0].contiguous()
            self.action_ids = aids_chunks[0].contiguous()
            self.target_actions = tacts_chunks[0].contiguous()
            self.dones = dones_chunks[0].contiguous()
        else:
            self.continuous = torch.cat(cont_chunks, dim=0).contiguous()
            self.action_ids = torch.cat(aids_chunks, dim=0).contiguous()
            self.target_actions = torch.cat(tacts_chunks, dim=0).contiguous()
            self.dones = torch.cat(dones_chunks, dim=0).contiguous()
        self.continuous_dim = continuous_dim
        self.num_steps = int(self.continuous.shape[0] * self.seq_len)

    @classmethod
    def from_chunk_tensors(
        cls,
        continuous: torch.Tensor,
        action_ids: torch.Tensor,
        target_actions: torch.Tensor,
        dones: torch.Tensor,
    ) -> BCDataset:
        """Construct a BCDataset directly from already-sliced `(M, T, ...)` tensors."""
        obj = cls.__new__(cls)
        obj.continuous = continuous.contiguous()
        obj.action_ids = action_ids.contiguous()
        obj.target_actions = target_actions.contiguous()
        obj.dones = dones.contiguous()
        obj.seq_len = int(continuous.shape[1])
        obj.stride = obj.seq_len
        obj.continuous_dim = int(continuous.shape[2])
        obj.num_steps = int(continuous.shape[0] * obj.seq_len)
        return obj

    def __len__(self) -> int:
        return int(self.continuous.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "continuous": self.continuous[idx],
            "action_ids": self.action_ids[idx],
            "target_actions": self.target_actions[idx],
            "dones": self.dones[idx],
        }


def build_train_val_datasets(
    shards_dir: str | Path,
    seq_len: int = 128,
    val_fraction: float = 0.1,
) -> tuple[BCDataset, BCDataset, dict[str, Any]]:
    """Load shards and split cleanly into non-overlapping train/val `BCDataset`s.

    Prefers splitting whole trailing trajectories (zero game leakage between train and val),
    falling back to non-overlapping trailing chunks when fewer than 2 trajectories can form
    valid train/val chunks.
    """
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    shard_paths = _discover_shard_paths(shards_dir)
    shards = [load_shard(p) for p in shard_paths]
    total_raw_steps = sum(int(s["continuous"].shape[0]) for s in shards)
    continuous_dim = int(shards[0]["continuous"].shape[1])
    frame_skips = {
        int(s["meta"]["frame_skip"])
        for s in shards
        if isinstance(s.get("meta"), dict) and "frame_skip" in s["meta"]
    }
    if len(frame_skips) > 1:
        raise ValueError(f"Inconsistent frame_skip across shards: {sorted(frame_skips)}")
    frame_skip = next(iter(frame_skips)) if frame_skips else 1
    for s in shards[1:]:
        if int(s["continuous"].shape[1]) != continuous_dim:
            raise ValueError(
                f"Inconsistent continuous_dim: {s['continuous'].shape[1]} != {continuous_dim}"
            )

    trajectories = _extract_trajectories(shards)
    num_trajs = len(trajectories)

    # Attempt whole-trajectory split (trailing trajectories -> val)
    use_traj_split = False
    n_val_trajs = 0
    if num_trajs >= 2:
        n_val_trajs = max(1, round(num_trajs * val_fraction))
        n_val_trajs = min(n_val_trajs, num_trajs - 1)
        train_chunk_cnt = sum(
            int(t["continuous"].shape[0]) // seq_len for t in trajectories[:-n_val_trajs]
        )
        val_chunk_cnt = sum(
            int(t["continuous"].shape[0]) // seq_len for t in trajectories[-n_val_trajs:]
        )
        # If the last n_val_trajs are too short for 1 chunk, include more trailing trajectories
        while val_chunk_cnt < 1 and n_val_trajs < num_trajs - 1:
            n_val_trajs += 1
            train_chunk_cnt = sum(
                int(t["continuous"].shape[0]) // seq_len for t in trajectories[:-n_val_trajs]
            )
            val_chunk_cnt = sum(
                int(t["continuous"].shape[0]) // seq_len for t in trajectories[-n_val_trajs:]
            )
        if train_chunk_cnt >= 1 and val_chunk_cnt >= 1:
            use_traj_split = True

    if use_traj_split:
        train_ds = BCDataset(trajectories[:-n_val_trajs], seq_len=seq_len)
        val_ds = BCDataset(trajectories[-n_val_trajs:], seq_len=seq_len)
        split_mode = "trajectory"
        train_trajs = num_trajs - n_val_trajs
        val_trajs = n_val_trajs
    else:
        full_ds = BCDataset(shards, seq_len=seq_len)
        total_chunks = len(full_ds)
        if total_chunks < 2:
            raise ValueError(
                f"Need at least 2 chunks of seq_len={seq_len} to create train/val split, "
                f"got {total_chunks}"
            )
        n_val_chunks = max(1, round(total_chunks * val_fraction))
        n_val_chunks = min(n_val_chunks, total_chunks - 1)
        n_train_chunks = total_chunks - n_val_chunks
        train_ds = BCDataset.from_chunk_tensors(
            full_ds.continuous[:n_train_chunks],
            full_ds.action_ids[:n_train_chunks],
            full_ds.target_actions[:n_train_chunks],
            full_ds.dones[:n_train_chunks],
        )
        val_ds = BCDataset.from_chunk_tensors(
            full_ds.continuous[n_train_chunks:],
            full_ds.action_ids[n_train_chunks:],
            full_ds.target_actions[n_train_chunks:],
            full_ds.dones[n_train_chunks:],
        )
        split_mode = "trailing_chunks"
        train_trajs = num_trajs
        val_trajs = 0

    info = {
        "num_shards": len(shard_paths),
        "num_trajectories": num_trajs,
        "train_trajectories": train_trajs,
        "val_trajectories": val_trajs,
        "total_raw_steps": total_raw_steps,
        "train_chunks": len(train_ds),
        "val_chunks": len(val_ds),
        "train_steps": train_ds.num_steps,
        "val_steps": val_ds.num_steps,
        "continuous_dim": continuous_dim,
        "seq_len": seq_len,
        "frame_skip": frame_skip,
        "split_mode": split_mode,
    }
    return train_ds, val_ds, info


def resolve_bc_device(
    requested: str = "auto",
    continuous_dim: int = 97,
    model_config: ModelConfig | None = None,
) -> torch.device:
    """Resolve training device (`auto`, `mps`, `cpu`), verifying MPS GRU + `bc_loss()` health."""
    req = requested.lower().strip()
    if req == "cpu":
        return torch.device("cpu")

    if req in ("auto", "mps"):
        if not torch.backends.mps.is_available():
            if req == "mps":
                print(
                    "[BC] MPS requested but torch.backends.mps.is_available() is False; "
                    "falling back to cpu.",
                    flush=True,
                )
            return torch.device("cpu")

        # Verify MPS works cleanly with GRU + episode-reset dones + bc_loss backward
        try:
            dev = torch.device("mps")
            probe_cfg = model_config or ModelConfig(autoregressive_heads=True)
            probe_model = RecurrentActorCritic(
                continuous_dim=continuous_dim, action_dims=ACTION_DIMS, config=probe_cfg
            ).to(dev)
            b, t = 4, 8
            cont = torch.randn(b, t, continuous_dim, device=dev)
            aids = torch.randint(0, probe_cfg.action_vocab_size, (b, t, 2), device=dev)
            tacts = torch.stack(
                [
                    torch.randint(0, ACTION_DIMS[0], (b, t), device=dev),
                    torch.randint(0, ACTION_DIMS[1], (b, t), device=dev),
                    torch.randint(0, ACTION_DIMS[2], (b, t), device=dev),
                ],
                dim=-1,
            )
            dones = torch.zeros(b, t, device=dev)
            dones[0, 0] = 1.0
            dones[1, 4] = 1.0
            loss = probe_model.bc_loss(cont, aids, tacts, dones=dones)
            loss.backward()
            torch.mps.synchronize()
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite MPS probe loss: {loss.item()}")
            for p in probe_model.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all().item():
                    raise RuntimeError("Non-finite MPS probe gradient detected")
            return dev
        except (RuntimeError, ValueError, TypeError, NotImplementedError) as exc:
            print(
                f"[BC] MPS GRU/bc_loss verification failed ({exc}); falling back to cpu.",
                flush=True,
            )
            return torch.device("cpu")

    return torch.device(req)


@torch.no_grad()
def evaluate_bc(
    policy: RecurrentActorCritic,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate BC loss, per-head accuracies, and predicted button distribution."""
    policy.eval()
    total_tokens = 0
    loss_sum = 0.0
    head_loss_sums = [0.0, 0.0, 0.0]
    head_correct = [0, 0, 0]
    num_buttons = ACTION_DIMS[2]
    pred_btn_counts = torch.zeros(num_buttons, dtype=torch.int64)
    true_btn_counts = torch.zeros(num_buttons, dtype=torch.int64)
    pred_btn_prob_sum = torch.zeros(num_buttons, dtype=torch.float64)

    for batch in loader:
        cont = batch["continuous"].to(device, non_blocking=True)
        aids = batch["action_ids"].to(device, non_blocking=True)
        tacts = batch["target_actions"].to(device, non_blocking=True)
        dones = batch["dones"].to(device, non_blocking=True)

        # At t=0 initial_hidden is already zero, so masking dones[:, 0] is mathematically
        # identical while allowing fused GRU execution when no mid-chunk reset occurs.
        dones_eff = dones.clone()
        dones_eff[:, 0] = 0.0
        hidden = policy.initial_hidden(cont.shape[0], device=device)
        logits, _, _ = policy.forward_sequence(
            cont, aids, hidden, dones=dones_eff, actions=tacts
        )

        tokens = int(cont.shape[0] * cont.shape[1])
        total_tokens += tokens

        batch_total_loss = 0.0
        for i, head_logits in enumerate(logits):
            flat_logits = head_logits.reshape(-1, head_logits.shape[-1])
            flat_targets = tacts[..., i].reshape(-1).long()
            ce = F.cross_entropy(flat_logits, flat_targets, reduction="sum").item()
            head_loss_sums[i] += ce
            batch_total_loss += ce
            preds = flat_logits.argmax(dim=-1)
            head_correct[i] += int((preds == flat_targets).sum().item())
            if i == 2:
                pred_btn_counts += torch.bincount(
                    preds.detach().cpu(), minlength=num_buttons
                )
                true_btn_counts += torch.bincount(
                    flat_targets.detach().cpu(), minlength=num_buttons
                )
                probs = F.softmax(flat_logits, dim=-1).sum(dim=0).detach().cpu().double()
                pred_btn_prob_sum += probs
        loss_sum += batch_total_loss

    denom = max(1, total_tokens)
    pred_btn_dist = {
        BUTTON_NAMES[i]: float(pred_btn_counts[i].item() / denom)
        for i in range(num_buttons)
    }
    true_btn_dist = {
        BUTTON_NAMES[i]: float(true_btn_counts[i].item() / denom)
        for i in range(num_buttons)
    }
    pred_btn_probs = {
        BUTTON_NAMES[i]: float(pred_btn_prob_sum[i].item() / denom)
        for i in range(num_buttons)
    }

    return {
        "loss": loss_sum / denom,
        "main_loss": head_loss_sums[0] / denom,
        "c_loss": head_loss_sums[1] / denom,
        "btn_loss": head_loss_sums[2] / denom,
        "main_acc": head_correct[0] / denom,
        "c_acc": head_correct[1] / denom,
        "btn_acc": head_correct[2] / denom,
        "pred_btn_dist": pred_btn_dist,
        "true_btn_dist": true_btn_dist,
        "pred_btn_probs": pred_btn_probs,
        "num_tokens": total_tokens,
    }


def _format_btn_dist(btn_dist: dict[str, float]) -> str:
    return " ".join(f"{name}:{btn_dist[name]*100:4.1f}%" for name in BUTTON_NAMES)


def _save_cpu_checkpoint(
    state_dict_cpu: dict[str, torch.Tensor],
    continuous_dim: int,
    action_dims: tuple[int, ...],
    model_cfg: ModelConfig,
    paths: Sequence[Path],
    metadata: dict[str, Any],
) -> None:
    """Save weights on CPU via `RecurrentActorCritic.save()` without optimizer state."""
    cpu_policy = RecurrentActorCritic(
        continuous_dim=continuous_dim,
        action_dims=action_dims,
        config=model_cfg,
    )
    cpu_policy.load_state_dict(state_dict_cpu)
    for path in paths:
        cpu_policy.save(str(path), metadata=metadata)


def train_bc(
    shards_dir: str | Path,
    save_dir: str | Path = "runs/fox_fd_bc",
    *,
    epochs: int = 25,
    batch_size: int = 128,
    seq_len: int = 128,
    lr: float = 3e-4,
    lr_min: float = 1e-5,
    weight_decay: float = 1e-4,
    max_grad_norm: float = 1.0,
    val_fraction: float = 0.1,
    device: str = "auto",
    seed: int = 42,
    model_config: ModelConfig | None = None,
    autoregressive_heads: bool = True,
    enable_mlflow: bool = True,
    mlflow_tracking_uri: str = "sqlite:///runs/mlflow.db",
    mlflow_experiment: str = "melee-rl-bc",
    mlflow_run_name: str | None = None,
) -> dict[str, Any]:
    """Train a `RecurrentActorCritic` with Behavioral Cloning and save best val checkpoint."""
    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = save_path / "bc_pretrained.pt"
    latest_ckpt_path = save_path / "latest.pt"

    train_ds, val_ds, ds_info = build_train_val_datasets(
        shards_dir=shards_dir, seq_len=seq_len, val_fraction=val_fraction
    )
    continuous_dim = train_ds.continuous_dim
    model_cfg = model_config or ModelConfig(autoregressive_heads=autoregressive_heads)
    torch_device = resolve_bc_device(
        requested=device, continuous_dim=continuous_dim, model_config=model_cfg
    )

    policy = RecurrentActorCritic(
        continuous_dim=continuous_dim,
        action_dims=ACTION_DIMS,
        config=model_cfg,
    ).to(torch_device)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=weight_decay)
    total_grad_steps = max(1, epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_grad_steps, eta_min=min(lr_min, lr)
    )

    print(
        f"[BC] Device={torch_device} | continuous_dim={continuous_dim} | "
        f"frame_skip={ds_info['frame_skip']} | seq_len={seq_len} | "
        f"AR={model_cfg.autoregressive_heads} | params={sum(p.numel() for p in policy.parameters()):,}\n"
        f"[BC] Data ({ds_info['split_mode']} split): {ds_info['num_shards']} shards, "
        f"{ds_info['num_trajectories']} trajectories | "
        f"train={ds_info['train_chunks']} chunks ({ds_info['train_steps']:,} steps) | "
        f"val={ds_info['val_chunks']} chunks ({ds_info['val_steps']:,} steps)",
        flush=True,
    )

    mlflow_ctx = nullcontext()
    if enable_mlflow:
        if mlflow_tracking_uri.startswith("sqlite:///"):
            db_path = Path(mlflow_tracking_uri[len("sqlite:///") :])
            db_path.parent.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        mlflow.set_experiment(mlflow_experiment)
        mlflow_ctx = mlflow.start_run(run_name=mlflow_run_name or save_path.name)

    best_val_loss = float("inf")
    best_epoch = 0
    best_train_loss = float("inf")
    best_val_metrics: dict[str, Any] = {}
    best_state_dict: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    grad_steps_done = 0
    start_wall = time.perf_counter()

    with mlflow_ctx:
        if enable_mlflow:
            mlflow.log_params(
                {
                    **{f"model.{k}": v for k, v in asdict(model_cfg).items()},
                    "bc.shards_dir": str(shards_dir),
                    "bc.save_dir": str(save_path),
                    "bc.epochs": epochs,
                    "bc.batch_size": batch_size,
                    "bc.seq_len": seq_len,
                    "bc.lr": lr,
                    "bc.lr_min": lr_min,
                    "bc.weight_decay": weight_decay,
                    "bc.max_grad_norm": max_grad_norm,
                    "bc.val_fraction": val_fraction,
                    "bc.device": str(torch_device),
                    "bc.seed": seed,
                    "data.num_shards": ds_info["num_shards"],
                    "data.num_trajectories": ds_info["num_trajectories"],
                    "data.train_steps": ds_info["train_steps"],
                    "data.val_steps": ds_info["val_steps"],
                    "data.continuous_dim": continuous_dim,
                    "data.frame_skip": int(ds_info["frame_skip"]),
                    "data.split_mode": ds_info["split_mode"],
                }
            )

        for epoch in range(1, epochs + 1):
            t_ep = time.perf_counter()
            policy.train()
            train_loss_weighted = 0.0
            train_tokens = 0

            for batch in train_loader:
                cont = batch["continuous"].to(torch_device, non_blocking=True)
                aids = batch["action_ids"].to(torch_device, non_blocking=True)
                tacts = batch["target_actions"].to(torch_device, non_blocking=True)
                dones = batch["dones"].to(torch_device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                dones_eff = dones.clone()
                dones_eff[:, 0] = 0.0
                loss = policy.bc_loss(cont, aids, tacts, dones=dones_eff)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
                optimizer.step()
                scheduler.step()
                grad_steps_done += 1

                tokens = int(cont.shape[0] * cont.shape[1])
                train_loss_weighted += float(loss.item()) * tokens
                train_tokens += tokens

            if torch_device.type == "mps":
                torch.mps.synchronize()

            train_loss = train_loss_weighted / max(1, train_tokens)
            val_metrics = evaluate_bc(policy, val_loader, torch_device)
            val_loss = float(val_metrics["loss"])
            lr_now = float(optimizer.param_groups[0]["lr"])
            ep_sec = time.perf_counter() - t_ep

            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                best_epoch = epoch
                best_train_loss = train_loss
                best_val_metrics = val_metrics
                best_state_dict = {
                    k: v.detach().cpu().clone() for k, v in policy.state_dict().items()
                }
                # Omit optimizer_state_dict intentionally so PPO starts with a fresh Adam optimizer.
                ckpt_meta = {
                    "global_step": 0,
                    "update": 0,
                    "cpu_level": 1,
                    "frame_skip": int(ds_info["frame_skip"]),
                    "bc_epochs": epoch,
                    "bc_best_epoch": best_epoch,
                    "bc_val_loss": float(best_val_loss),
                    "bc_train_loss": float(best_train_loss),
                    "bc_steps": int(ds_info["total_raw_steps"]),
                    "bc_train_steps": int(ds_info["train_steps"]),
                    "bc_val_steps": int(ds_info["val_steps"]),
                    "bc_grad_steps": int(grad_steps_done),
                    "bc_val_main_acc": float(val_metrics["main_acc"]),
                    "bc_val_c_acc": float(val_metrics["c_acc"]),
                    "bc_val_btn_acc": float(val_metrics["btn_acc"]),
                    "bc_pred_btn_dist": val_metrics["pred_btn_dist"],
                }
                _save_cpu_checkpoint(
                    best_state_dict,
                    continuous_dim=continuous_dim,
                    action_dims=ACTION_DIMS,
                    model_cfg=model_cfg,
                    paths=(best_ckpt_path, latest_ckpt_path),
                    metadata=ckpt_meta,
                )

            ep_record = {
                "epoch": epoch,
                "lr": lr_now,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_main_loss": float(val_metrics["main_loss"]),
                "val_c_loss": float(val_metrics["c_loss"]),
                "val_btn_loss": float(val_metrics["btn_loss"]),
                "main_acc": float(val_metrics["main_acc"]),
                "c_acc": float(val_metrics["c_acc"]),
                "btn_acc": float(val_metrics["btn_acc"]),
                "pred_btn_dist": val_metrics["pred_btn_dist"],
                "epoch_sec": ep_sec,
                "is_best": is_best,
            }
            history.append(ep_record)

            if enable_mlflow:
                mlflow_metrics = {
                    "bc/train_loss": train_loss,
                    "bc/val_loss": val_loss,
                    "bc/best_val_loss": best_val_loss,
                    "bc/val_main_loss": float(val_metrics["main_loss"]),
                    "bc/val_c_loss": float(val_metrics["c_loss"]),
                    "bc/val_btn_loss": float(val_metrics["btn_loss"]),
                    "bc/val_main_acc": float(val_metrics["main_acc"]),
                    "bc/val_c_acc": float(val_metrics["c_acc"]),
                    "bc/val_btn_acc": float(val_metrics["btn_acc"]),
                    "bc/lr": lr_now,
                }
                for bname, frac in val_metrics["pred_btn_dist"].items():
                    mlflow_metrics[f"bc/pred_btn_{bname}"] = float(frac)
                mlflow.log_metrics(mlflow_metrics, step=epoch)

            best_tag = " *best*" if is_best else ""
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | lr={lr_now:.2e} | "
                f"train={train_loss:.4f} | val={val_loss:.4f} | "
                f"acc(main={val_metrics['main_acc']*100:5.2f}%, "
                f"c={val_metrics['c_acc']*100:5.2f}%, "
                f"btn={val_metrics['btn_acc']*100:5.2f}%) | "
                f"pred_btn=[{_format_btn_dist(val_metrics['pred_btn_dist'])}] | "
                f"{ep_sec:.1f}s{best_tag}",
                flush=True,
            )

        # Finalize metadata with total epochs trained while keeping best validation weights
        assert best_state_dict is not None
        final_meta = {
            "global_step": 0,
            "update": 0,
            "cpu_level": 1,
            "frame_skip": int(ds_info["frame_skip"]),
            "bc_epochs": int(epochs),
            "bc_best_epoch": int(best_epoch),
            "bc_val_loss": float(best_val_loss),
            "bc_train_loss": float(best_train_loss),
            "bc_steps": int(ds_info["total_raw_steps"]),
            "bc_train_steps": int(ds_info["train_steps"]),
            "bc_val_steps": int(ds_info["val_steps"]),
            "bc_grad_steps": int(grad_steps_done),
            "bc_val_main_acc": float(best_val_metrics["main_acc"]),
            "bc_val_c_acc": float(best_val_metrics["c_acc"]),
            "bc_val_btn_acc": float(best_val_metrics["btn_acc"]),
            "bc_pred_btn_dist": best_val_metrics["pred_btn_dist"],
            "bc_true_btn_dist": best_val_metrics["true_btn_dist"],
        }
        _save_cpu_checkpoint(
            best_state_dict,
            continuous_dim=continuous_dim,
            action_dims=ACTION_DIMS,
            model_cfg=model_cfg,
            paths=(best_ckpt_path, latest_ckpt_path),
            metadata=final_meta,
        )

    total_sec = time.perf_counter() - start_wall
    print(
        f"[BC] Finished {epochs} epochs in {total_sec:.1f}s | "
        f"Best epoch={best_epoch} | best_val_loss={best_val_loss:.4f} | "
        f"true_btn=[{_format_btn_dist(best_val_metrics['true_btn_dist'])}] | "
        f"pred_btn=[{_format_btn_dist(best_val_metrics['pred_btn_dist'])}] | "
        f"saved={best_ckpt_path}",
        flush=True,
    )

    return {
        "checkpoint_path": best_ckpt_path,
        "latest_path": latest_ckpt_path,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_train_loss": best_train_loss,
        "final_train_loss": history[-1]["train_loss"],
        "best_val_metrics": best_val_metrics,
        "history": history,
        "device": str(torch_device),
        "dataset_info": ds_info,
        "metadata": final_meta,
    }

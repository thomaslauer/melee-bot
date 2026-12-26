"""Behavioral Cloning (BC) trainer for RecurrentActorCritic on Slippi replay shards.

Supports both in-memory datasets (for small shard sets) and memory-bounded
shard-buffered streaming (`ShardBufferedLoader`) for multi-GB datasets (~10M+ steps),
along with linear warmup + cosine LR decay, early stopping, incremental PPO-ready
checkpoints, full resumable training state (`--resume-bc`), offstage recovery metrics,
JSONL, TensorBoard, and MLflow logging.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections.abc import Iterable, Iterator, Sequence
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
from torch.utils.tensorboard import SummaryWriter

from melee_rl.config import ModelConfig
from melee_rl.model.policy import ACTION_DIMS, RecurrentActorCritic

BUTTON_NAMES: tuple[str, ...] = ("None", "A", "B", "Y", "Z", "L")
BTN_IDX_B: int = 2
BTN_IDX_Y: int = 3
OFFSTAGE_FEATURE_IDX: int = 9  # `my_off_stage` in `melee_rl.env.observation._encode_player`
REQUIRED_SHARD_KEYS: tuple[str, ...] = (
    "continuous",
    "action_ids",
    "target_actions",
    "dones",
)


def _save_atomic_torch(payload: Any, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target)
    return target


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


class ShardBufferedLoader:
    """Memory-bounded streaming batch loader over many `.pt` shard files.

    Loads at most `shard_buffer_size` shards into RAM at a time, slices trajectories
    into `(seq_len, ...)` chunks, shuffles shard order and within-buffer chunks each
    epoch, and yields ready-to-train tensor batches directly without per-item collation.
    """

    def __init__(
        self,
        shard_paths: Sequence[str | Path],
        *,
        seq_len: int = 128,
        batch_size: int = 256,
        shard_buffer_size: int = 12,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        if not shard_paths:
            raise ValueError("ShardBufferedLoader requires at least one shard path.")
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if shard_buffer_size <= 0:
            raise ValueError(f"shard_buffer_size must be positive, got {shard_buffer_size}")

        self.shard_paths: list[Path] = [Path(p) for p in shard_paths]
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.shard_buffer_size = int(shard_buffer_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self._epoch_counter = 0
        self.last_epoch_buffers = 0
        self.last_epoch_max_shards = 0

    def _build_buffer_dataset(self, group_paths: Sequence[Path]) -> BCDataset | None:
        loaded = [load_shard(p) for p in group_paths]
        trajs = _extract_trajectories(loaded)
        # Prefer per-trajectory chunking (zero mid-chunk resets -> fused GPU GRU kernel),
        # falling back to linear shard chunking if all trajectories are shorter than seq_len.
        if any(int(t["continuous"].shape[0]) >= self.seq_len for t in trajs):
            return BCDataset(trajs, seq_len=self.seq_len)
        if any(int(s["continuous"].shape[0]) >= self.seq_len for s in loaded):
            return BCDataset(loaded, seq_len=self.seq_len)
        return None

    def iter_epoch(self, epoch: int = 0) -> Iterator[dict[str, torch.Tensor]]:
        """Iterate batches for a specific epoch index with reproducible shuffling."""
        paths = list(self.shard_paths)
        if self.shuffle:
            py_rng = random.Random(self.seed + 1009 * int(epoch))
            py_rng.shuffle(paths)

        gen = torch.Generator()
        gen.manual_seed(self.seed + 7919 * int(epoch) + 17)

        buffers_loaded = 0
        max_shards = 0

        for group_start in range(0, len(paths), self.shard_buffer_size):
            group = paths[group_start : group_start + self.shard_buffer_size]
            buffers_loaded += 1
            max_shards = max(max_shards, len(group))
            buf_ds = self._build_buffer_dataset(group)
            if buf_ds is None:
                continue

            num_chunks = len(buf_ds)
            if self.shuffle:
                perm = torch.randperm(num_chunks, generator=gen)
            else:
                perm = torch.arange(num_chunks, dtype=torch.int64)

            for start in range(0, num_chunks, self.batch_size):
                idx = perm[start : start + self.batch_size]
                yield {
                    "continuous": buf_ds.continuous[idx],
                    "action_ids": buf_ds.action_ids[idx],
                    "target_actions": buf_ds.target_actions[idx],
                    "dones": buf_ds.dones[idx],
                }

            del buf_ds

        self.last_epoch_buffers = buffers_loaded
        self.last_epoch_max_shards = max_shards

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        epoch_idx = self._epoch_counter
        self._epoch_counter += 1
        return self.iter_epoch(epoch_idx)


def _scan_shards_metadata(
    shard_paths: Sequence[Path], seq_len: int
) -> tuple[list[dict[str, int]], int, int]:
    """Scan shards one at a time (bounded RAM) to validate schemas and count chunks."""
    per_shard: list[dict[str, int]] = []
    continuous_dim: int | None = None
    frame_skips: set[int] = set()

    for sp in shard_paths:
        shard = load_shard(sp)
        n = int(shard["continuous"].shape[0])
        c_dim = int(shard["continuous"].shape[1])
        if continuous_dim is None:
            continuous_dim = c_dim
        elif c_dim != continuous_dim:
            raise ValueError(f"Inconsistent continuous_dim in {sp}: {c_dim} != {continuous_dim}")

        meta = shard.get("meta", {})
        if isinstance(meta, dict) and "frame_skip" in meta:
            frame_skips.add(int(meta["frame_skip"]))

        trajs = _extract_trajectories([shard])
        traj_chunks = sum(int(t["continuous"].shape[0]) // seq_len for t in trajs)
        linear_chunks = n // seq_len
        chunks = traj_chunks if traj_chunks > 0 else linear_chunks
        per_shard.append(
            {
                "raw_steps": n,
                "num_trajectories": len(trajs),
                "chunks": chunks,
            }
        )
        del shard, trajs

    if continuous_dim is None:
        raise ValueError("No valid shard tensors found.")
    if len(frame_skips) > 1:
        raise ValueError(f"Inconsistent frame_skip across shards: {sorted(frame_skips)}")
    frame_skip = next(iter(frame_skips)) if frame_skips else 1
    return per_shard, continuous_dim, frame_skip


def build_train_val_datasets(
    shards_dir: str | Path,
    seq_len: int = 128,
    val_fraction: float = 0.1,
) -> tuple[BCDataset, BCDataset, dict[str, Any]]:
    """Load shards in memory and split cleanly into non-overlapping train/val `BCDataset`s.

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
        "train_shards": len(shard_paths),
        "val_shards": len(shard_paths),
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
        "loader_mode": "in_memory",
    }
    return train_ds, val_ds, info


def build_train_val_loaders(
    shards_dir: str | Path,
    *,
    seq_len: int = 128,
    batch_size: int = 256,
    val_fraction: float = 0.1,
    shard_buffer_size: int = 12,
    seed: int = 42,
) -> tuple[DataLoader | ShardBufferedLoader, DataLoader | ShardBufferedLoader, dict[str, Any]]:
    """Build memory-safe train/val loaders, automatically streaming when shard count is large.

    Uses shard-level train/val split + `ShardBufferedLoader` whenever there are at least 5
    shards or more shards than `shard_buffer_size` (with >= 2 shards), keeping peak RAM
    bounded to `shard_buffer_size` shards while preserving zero game leakage between splits.
    Falls back to in-memory `build_train_val_datasets` on tiny shard sets.
    """
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    if shard_buffer_size <= 0:
        raise ValueError(f"shard_buffer_size must be positive, got {shard_buffer_size}")

    shard_paths = _discover_shard_paths(shards_dir)
    use_shard_stream = len(shard_paths) >= 2 and (
        len(shard_paths) > shard_buffer_size or len(shard_paths) >= 5
    )

    if use_shard_stream:
        per_shard, continuous_dim, frame_skip = _scan_shards_metadata(shard_paths, seq_len)
        n_shards = len(shard_paths)
        n_val_shards = max(1, round(n_shards * val_fraction))
        n_val_shards = min(n_val_shards, n_shards - 1)
        train_stats = per_shard[:-n_val_shards]
        val_stats = per_shard[-n_val_shards:]
        train_chunks = sum(s["chunks"] for s in train_stats)
        val_chunks = sum(s["chunks"] for s in val_stats)

        if train_chunks >= 1 and val_chunks >= 1:
            train_paths = shard_paths[:-n_val_shards]
            val_paths = shard_paths[-n_val_shards:]
            train_loader = ShardBufferedLoader(
                train_paths,
                seq_len=seq_len,
                batch_size=batch_size,
                shard_buffer_size=shard_buffer_size,
                shuffle=True,
                seed=seed,
            )
            val_loader = ShardBufferedLoader(
                val_paths,
                seq_len=seq_len,
                batch_size=batch_size,
                shard_buffer_size=shard_buffer_size,
                shuffle=False,
                seed=seed,
            )
            num_train_groups = math.ceil(len(train_paths) / shard_buffer_size)
            est_batches_per_epoch = max(
                1, math.ceil(train_chunks / batch_size) + max(0, num_train_groups - 1)
            )
            info = {
                "num_shards": n_shards,
                "train_shards": len(train_paths),
                "val_shards": len(val_paths),
                "num_trajectories": sum(s["num_trajectories"] for s in per_shard),
                "train_trajectories": sum(s["num_trajectories"] for s in train_stats),
                "val_trajectories": sum(s["num_trajectories"] for s in val_stats),
                "total_raw_steps": sum(s["raw_steps"] for s in per_shard),
                "train_chunks": train_chunks,
                "val_chunks": val_chunks,
                "train_steps": train_chunks * seq_len,
                "val_steps": val_chunks * seq_len,
                "continuous_dim": continuous_dim,
                "seq_len": seq_len,
                "frame_skip": frame_skip,
                "split_mode": "shard",
                "loader_mode": "shard_buffered",
                "shard_buffer_size": shard_buffer_size,
                "est_train_batches_per_epoch": est_batches_per_epoch,
            }
            return train_loader, val_loader, info

    train_ds, val_ds, info = build_train_val_datasets(
        shards_dir=shards_dir, seq_len=seq_len, val_fraction=val_fraction
    )
    train_loader_mem = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
    )
    val_loader_mem = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )
    info["shard_buffer_size"] = shard_buffer_size
    info["est_train_batches_per_epoch"] = max(1, len(train_loader_mem))
    return train_loader_mem, val_loader_mem, info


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


def _compute_bc_loss(
    policy: RecurrentActorCritic,
    cont: torch.Tensor,
    aids: torch.Tensor,
    tacts: torch.Tensor,
    dones_eff: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    if label_smoothing <= 0.0:
        return policy.bc_loss(cont, aids, tacts, dones=dones_eff)
    hidden = policy.initial_hidden(cont.shape[0], device=cont.device)
    logits, _, _ = policy.forward_sequence(cont, aids, hidden, dones=dones_eff, actions=tacts)
    loss = torch.tensor(0.0, device=cont.device)
    for i, head_logits in enumerate(logits):
        loss = loss + F.cross_entropy(
            head_logits.reshape(-1, head_logits.shape[-1]),
            tacts[..., i].reshape(-1).long(),
            label_smoothing=label_smoothing,
        )
    return loss


def _make_warmup_cosine_lr_lambda(
    warmup_steps: int,
    total_steps: int,
    lr: float,
    lr_min: float,
):
    min_ratio = min(1.0, lr_min / lr) if lr > 0.0 else 1.0
    eff_warmup = max(0, min(int(warmup_steps), max(0, int(total_steps) - 1)))
    decay_steps = max(1, int(total_steps) - eff_warmup)

    def lr_lambda(step: int) -> float:
        if eff_warmup > 0 and step < eff_warmup:
            return float(step + 1) / float(eff_warmup)
        progress = min(1.0, max(0.0, float(step - eff_warmup) / float(decay_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return lr_lambda


@torch.no_grad()
def evaluate_bc(
    policy: RecurrentActorCritic,
    loader: Iterable[dict[str, torch.Tensor]],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate BC loss, per-head accuracies, per-button recall, and offstage B/Y metrics."""
    policy.eval()
    total_tokens = 0
    loss_sum = 0.0
    head_loss_sums = [0.0, 0.0, 0.0]
    head_correct = [0, 0, 0]
    num_buttons = ACTION_DIMS[2]
    pred_btn_counts = torch.zeros(num_buttons, dtype=torch.int64)
    true_btn_counts = torch.zeros(num_buttons, dtype=torch.int64)
    correct_btn_counts = torch.zeros(num_buttons, dtype=torch.int64)
    pred_btn_prob_sum = torch.zeros(num_buttons, dtype=torch.float64)

    # Offstage (`continuous[..., 9] > 0.5`) recovery metrics
    offstage_frames = 0
    offstage_btn_correct = 0
    offstage_true_b = 0
    offstage_correct_b = 0
    offstage_true_y = 0
    offstage_correct_y = 0
    offstage_pred_b = 0
    offstage_pred_y = 0

    batches = loader.iter_epoch(0) if isinstance(loader, ShardBufferedLoader) else loader
    for batch in batches:
        cont = batch["continuous"].to(device, non_blocking=True)
        aids = batch["action_ids"].to(device, non_blocking=True)
        tacts = batch["target_actions"].to(device, non_blocking=True)
        dones = batch["dones"].to(device, non_blocking=True)

        # At t=0 initial_hidden is already zero, so masking dones[:, 0] is mathematically
        # identical while allowing fused GRU execution when no mid-chunk reset occurs.
        dones_eff = dones.clone()
        dones_eff[:, 0] = 0.0
        hidden = policy.initial_hidden(cont.shape[0], device=device)
        logits, _, _ = policy.forward_sequence(cont, aids, hidden, dones=dones_eff, actions=tacts)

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
            correct_mask = preds == flat_targets
            head_correct[i] += int(correct_mask.sum().item())
            if i == 2:
                preds_cpu = preds.detach().cpu()
                targets_cpu = flat_targets.detach().cpu()
                correct_cpu = correct_mask.detach().cpu()
                pred_btn_counts += torch.bincount(preds_cpu, minlength=num_buttons)
                true_btn_counts += torch.bincount(targets_cpu, minlength=num_buttons)
                if correct_cpu.any():
                    correct_btn_counts += torch.bincount(
                        targets_cpu[correct_cpu], minlength=num_buttons
                    )
                probs = F.softmax(flat_logits, dim=-1).sum(dim=0).detach().cpu().double()
                pred_btn_prob_sum += probs

                # Offstage telemetry (only if observation includes `my_off_stage` at index 9)
                if cont.shape[-1] > OFFSTAGE_FEATURE_IDX:
                    off_mask = (cont[..., OFFSTAGE_FEATURE_IDX].reshape(-1) > 0.5).detach().cpu()
                    n_off = int(off_mask.sum().item())
                    if n_off > 0:
                        offstage_frames += n_off
                        off_preds = preds_cpu[off_mask]
                        off_targs = targets_cpu[off_mask]
                        offstage_btn_correct += int((off_preds == off_targs).sum().item())
                        off_b_mask = off_targs == BTN_IDX_B
                        off_y_mask = off_targs == BTN_IDX_Y
                        offstage_true_b += int(off_b_mask.sum().item())
                        offstage_correct_b += int((off_preds[off_b_mask] == BTN_IDX_B).sum().item())
                        offstage_true_y += int(off_y_mask.sum().item())
                        offstage_correct_y += int((off_preds[off_y_mask] == BTN_IDX_Y).sum().item())
                        offstage_pred_b += int((off_preds == BTN_IDX_B).sum().item())
                        offstage_pred_y += int((off_preds == BTN_IDX_Y).sum().item())
        loss_sum += batch_total_loss

    denom = max(1, total_tokens)
    pred_btn_dist = {
        BUTTON_NAMES[i]: float(pred_btn_counts[i].item() / denom) for i in range(num_buttons)
    }
    true_btn_dist = {
        BUTTON_NAMES[i]: float(true_btn_counts[i].item() / denom) for i in range(num_buttons)
    }
    pred_btn_probs = {
        BUTTON_NAMES[i]: float(pred_btn_prob_sum[i].item() / denom) for i in range(num_buttons)
    }
    btn_recall = {
        BUTTON_NAMES[i]: (
            float(correct_btn_counts[i].item() / true_btn_counts[i].item())
            if true_btn_counts[i].item() > 0
            else 0.0
        )
        for i in range(num_buttons)
    }

    offstage_by_true = offstage_true_b + offstage_true_y
    offstage_by_correct = offstage_correct_b + offstage_correct_y
    offstage_btn_acc = float(offstage_btn_correct / offstage_frames) if offstage_frames > 0 else 0.0
    offstage_b_acc = float(offstage_correct_b / offstage_true_b) if offstage_true_b > 0 else 0.0
    offstage_y_acc = float(offstage_correct_y / offstage_true_y) if offstage_true_y > 0 else 0.0
    offstage_by_acc = (
        float(offstage_by_correct / offstage_by_true) if offstage_by_true > 0 else 0.0
    )
    offstage_pred_b_rate = float(offstage_pred_b / offstage_frames) if offstage_frames > 0 else 0.0
    offstage_pred_y_rate = float(offstage_pred_y / offstage_frames) if offstage_frames > 0 else 0.0
    offstage_true_b_rate = float(offstage_true_b / offstage_frames) if offstage_frames > 0 else 0.0
    offstage_true_y_rate = float(offstage_true_y / offstage_frames) if offstage_frames > 0 else 0.0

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
        "btn_recall": btn_recall,
        "b_recall": btn_recall["B"],
        "y_recall": btn_recall["Y"],
        "offstage_frames": offstage_frames,
        "offstage_btn_acc": offstage_btn_acc,
        "offstage_b_acc": offstage_b_acc,
        "offstage_y_acc": offstage_y_acc,
        "offstage_by_acc": offstage_by_acc,
        "offstage_pred_b_rate": offstage_pred_b_rate,
        "offstage_pred_y_rate": offstage_pred_y_rate,
        "offstage_true_b_rate": offstage_true_b_rate,
        "offstage_true_y_rate": offstage_true_y_rate,
        "num_tokens": total_tokens,
    }


def _format_btn_dist(btn_dist: dict[str, float]) -> str:
    return " ".join(f"{name}:{btn_dist[name] * 100:4.1f}%" for name in BUTTON_NAMES)


def _save_cpu_checkpoint(
    state_dict_cpu: dict[str, torch.Tensor],
    continuous_dim: int,
    action_dims: tuple[int, ...],
    model_cfg: ModelConfig,
    paths: Sequence[Path],
    metadata: dict[str, Any],
) -> None:
    """Save PPO-ready weights on CPU via `RecurrentActorCritic.save()` (no optimizer state)."""
    cpu_policy = RecurrentActorCritic(
        continuous_dim=continuous_dim,
        action_dims=action_dims,
        config=model_cfg,
    )
    cpu_policy.load_state_dict(state_dict_cpu)
    for path in paths:
        cpu_policy.save(str(path), metadata=metadata)


def _build_ckpt_metadata(
    *,
    frame_skip: int,
    epoch: int,
    best_epoch: int,
    val_loss: float,
    train_loss: float,
    ds_info: dict[str, Any],
    grad_steps_done: int,
    val_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Construct PPO-compatible BC checkpoint metadata (intentionally omitting optimizer state)."""
    return {
        "global_step": 0,
        "update": 0,
        "cpu_level": 1,
        "frame_skip": int(frame_skip),
        "bc_epochs": int(epoch),
        "bc_best_epoch": int(best_epoch),
        "bc_val_loss": float(val_loss),
        "bc_train_loss": float(train_loss),
        "bc_steps": int(ds_info["total_raw_steps"]),
        "bc_train_steps": int(ds_info["train_steps"]),
        "bc_val_steps": int(ds_info["val_steps"]),
        "bc_grad_steps": int(grad_steps_done),
        "bc_val_main_acc": float(val_metrics["main_acc"]),
        "bc_val_c_acc": float(val_metrics["c_acc"]),
        "bc_val_btn_acc": float(val_metrics["btn_acc"]),
        "bc_btn_recall": val_metrics["btn_recall"],
        "bc_offstage_b_acc": float(val_metrics["offstage_b_acc"]),
        "bc_offstage_y_acc": float(val_metrics["offstage_y_acc"]),
        "bc_offstage_by_acc": float(val_metrics["offstage_by_acc"]),
        "bc_pred_btn_dist": val_metrics["pred_btn_dist"],
        "bc_true_btn_dist": val_metrics["true_btn_dist"],
    }


def _resolve_resume_path(resume_bc: str | Path) -> Path:
    p = Path(resume_bc)
    if p.is_dir():
        p = p / "bc_resume_state.pt"
    if not p.exists():
        raise FileNotFoundError(f"BC resume state file not found: {p}")
    return p


def _append_metrics_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def train_bc(
    shards_dir: str | Path,
    save_dir: str | Path = "runs/fox_fd_bc",
    *,
    epochs: int = 25,
    batch_size: int = 256,
    seq_len: int = 128,
    lr: float = 1e-3,
    lr_min: float = 1e-5,
    warmup_epochs: int = 2,
    weight_decay: float = 1e-4,
    max_grad_norm: float = 1.0,
    label_smoothing: float = 0.0,
    patience: int = 8,
    val_fraction: float = 0.1,
    shard_buffer_size: int = 12,
    checkpoint_interval: int = 2,
    resume_bc: str | Path | None = None,
    device: str = "auto",
    seed: int = 42,
    model_config: ModelConfig | None = None,
    autoregressive_heads: bool = True,
    enable_mlflow: bool = True,
    mlflow_tracking_uri: str = "sqlite:///runs/mlflow.db",
    mlflow_experiment: str = "melee-rl-bc",
    mlflow_run_name: str | None = None,
) -> dict[str, Any]:
    """Train a `RecurrentActorCritic` with Behavioral Cloning.

    Saves:
      - `<save_dir>/bc_pretrained.pt`: best validation loss checkpoint (PPO-ready)
      - `<save_dir>/latest.pt`: latest epoch checkpoint (PPO-ready)
      - `<save_dir>/checkpoints/bc_epoch_{epoch:03d}.pt`: periodic PPO-ready checkpoints
      - `<save_dir>/bc_resume_state.pt`: full resumable training state (every epoch)
      - `<save_dir>/bc_metrics.jsonl` & `<save_dir>/tb/`: JSONL + TensorBoard metrics
    """
    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}")
    if warmup_epochs < 0:
        raise ValueError(f"warmup_epochs must be >= 0, got {warmup_epochs}")
    if not (0.0 <= label_smoothing < 1.0):
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
    if patience < 0:
        raise ValueError(f"patience must be >= 0, got {patience}")
    if checkpoint_interval < 0:
        raise ValueError(f"checkpoint_interval must be >= 0, got {checkpoint_interval}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    save_path = Path(save_dir)
    checkpoints_dir = save_path / "checkpoints"
    save_path.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = save_path / "bc_pretrained.pt"
    latest_ckpt_path = save_path / "latest.pt"
    resume_state_path = save_path / "bc_resume_state.pt"
    metrics_jsonl_path = save_path / "bc_metrics.jsonl"

    resume_payload: dict[str, Any] | None = None
    if resume_bc is not None:
        resolved_resume = _resolve_resume_path(resume_bc)
        resume_payload = torch.load(resolved_resume, map_location="cpu", weights_only=False)
        if not isinstance(resume_payload, dict) or "model_state_dict" not in resume_payload:
            raise ValueError(f"Invalid BC resume state file: {resolved_resume}")

    train_loader, val_loader, ds_info = build_train_val_loaders(
        shards_dir=shards_dir,
        seq_len=seq_len,
        batch_size=batch_size,
        val_fraction=val_fraction,
        shard_buffer_size=shard_buffer_size,
        seed=seed,
    )
    continuous_dim = int(ds_info["continuous_dim"])

    if resume_payload is not None and "model_config" in resume_payload:
        model_cfg = ModelConfig(**resume_payload["model_config"])
        if int(resume_payload.get("continuous_dim", continuous_dim)) != continuous_dim:
            raise ValueError(
                f"Resume continuous_dim ({resume_payload.get('continuous_dim')}) != "
                f"dataset continuous_dim ({continuous_dim})"
            )
    else:
        model_cfg = model_config or ModelConfig(autoregressive_heads=autoregressive_heads)

    torch_device = resolve_bc_device(
        requested=device, continuous_dim=continuous_dim, model_config=model_cfg
    )

    policy = RecurrentActorCritic(
        continuous_dim=continuous_dim,
        action_dims=ACTION_DIMS,
        config=model_cfg,
    ).to(torch_device)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=weight_decay)

    est_batches_per_epoch = int(ds_info["est_train_batches_per_epoch"])
    total_grad_steps = max(1, epochs * est_batches_per_epoch)
    warmup_steps = warmup_epochs * est_batches_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=_make_warmup_cosine_lr_lambda(
            warmup_steps=warmup_steps,
            total_steps=total_grad_steps,
            lr=lr,
            lr_min=lr_min,
        ),
    )

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    best_train_loss = float("inf")
    best_val_metrics: dict[str, Any] = {}
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_without_improve = 0
    history: list[dict[str, Any]] = []
    grad_steps_done = 0

    if resume_payload is not None:
        policy.load_state_dict(resume_payload["model_state_dict"])
        policy.to(torch_device)
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        scheduler.load_state_dict(resume_payload["scheduler_state_dict"])
        start_epoch = int(resume_payload["epoch"]) + 1
        best_val_loss = float(resume_payload.get("best_val_loss", float("inf")))
        best_epoch = int(resume_payload.get("best_epoch", 0))
        best_train_loss = float(resume_payload.get("best_train_loss", float("inf")))
        best_val_metrics = dict(resume_payload.get("best_val_metrics", {}))
        best_state_dict = resume_payload.get("best_model_state_dict") or {
            k: v.detach().cpu().clone() for k, v in policy.state_dict().items()
        }
        epochs_without_improve = int(resume_payload.get("epochs_without_improve", 0))
        history = list(resume_payload.get("history", []))
        grad_steps_done = int(resume_payload.get("grad_steps_done", 0))
        print(
            f"[BC] Resumed from {resume_bc} at epoch {start_epoch - 1}/{epochs} | "
            f"best_epoch={best_epoch} | best_val_loss={best_val_loss:.4f} | "
            f"epochs_without_improve={epochs_without_improve} | "
            f"lr={optimizer.param_groups[0]['lr']:.2e}",
            flush=True,
        )
    elif metrics_jsonl_path.exists():
        # Fresh run into an existing directory: start a clean JSONL metrics log
        metrics_jsonl_path.unlink()

    train_config = {
        "shards_dir": str(shards_dir),
        "save_dir": str(save_path),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "lr": float(lr),
        "lr_min": float(lr_min),
        "warmup_epochs": int(warmup_epochs),
        "weight_decay": float(weight_decay),
        "max_grad_norm": float(max_grad_norm),
        "label_smoothing": float(label_smoothing),
        "patience": int(patience),
        "val_fraction": float(val_fraction),
        "shard_buffer_size": int(shard_buffer_size),
        "checkpoint_interval": int(checkpoint_interval),
        "seed": int(seed),
    }

    print(
        f"[BC] Device={torch_device} | continuous_dim={continuous_dim} | "
        f"frame_skip={ds_info['frame_skip']} | seq_len={seq_len} | "
        f"AR={model_cfg.autoregressive_heads} | params={sum(p.numel() for p in policy.parameters()):,}\n"
        f"[BC] Data ({ds_info['split_mode']} split, {ds_info['loader_mode']}): "
        f"{ds_info['num_shards']} shards ({ds_info['train_shards']} train / {ds_info['val_shards']} val), "
        f"{ds_info['num_trajectories']} trajectories | "
        f"train={ds_info['train_chunks']:,} chunks ({ds_info['train_steps']:,} steps) | "
        f"val={ds_info['val_chunks']:,} chunks ({ds_info['val_steps']:,} steps)",
        flush=True,
    )

    tb_writer = SummaryWriter(log_dir=str(save_path / "tb"))
    mlflow_ctx = nullcontext()
    if enable_mlflow:
        if mlflow_tracking_uri.startswith("sqlite:///"):
            db_path = Path(mlflow_tracking_uri[len("sqlite:///") :])
            db_path.parent.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        mlflow.set_experiment(mlflow_experiment)
        mlflow_ctx = mlflow.start_run(run_name=mlflow_run_name or save_path.name)

    stopped_early = False
    last_epoch_completed = start_epoch - 1
    start_wall = time.perf_counter()

    try:
        with mlflow_ctx:
            if enable_mlflow:
                mlflow.log_params(
                    {
                        **{f"model.{k}": v for k, v in asdict(model_cfg).items()},
                        **{f"bc.{k}": v for k, v in train_config.items()},
                        "bc.device": str(torch_device),
                        "bc.resumed": resume_bc is not None,
                        "bc.start_epoch": start_epoch,
                        "data.num_shards": ds_info["num_shards"],
                        "data.train_shards": ds_info["train_shards"],
                        "data.val_shards": ds_info["val_shards"],
                        "data.num_trajectories": ds_info["num_trajectories"],
                        "data.train_steps": ds_info["train_steps"],
                        "data.val_steps": ds_info["val_steps"],
                        "data.continuous_dim": continuous_dim,
                        "data.frame_skip": int(ds_info["frame_skip"]),
                        "data.split_mode": ds_info["split_mode"],
                        "data.loader_mode": ds_info["loader_mode"],
                    }
                )

            for epoch in range(start_epoch, epochs + 1):
                t_ep = time.perf_counter()
                policy.train()
                train_loss_weighted = 0.0
                train_tokens = 0

                train_batches = (
                    train_loader.iter_epoch(epoch)
                    if isinstance(train_loader, ShardBufferedLoader)
                    else train_loader
                )
                for batch in train_batches:
                    cont = batch["continuous"].to(torch_device, non_blocking=True)
                    aids = batch["action_ids"].to(torch_device, non_blocking=True)
                    tacts = batch["target_actions"].to(torch_device, non_blocking=True)
                    dones = batch["dones"].to(torch_device, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    dones_eff = dones.clone()
                    dones_eff[:, 0] = 0.0
                    loss = _compute_bc_loss(
                        policy,
                        cont,
                        aids,
                        tacts,
                        dones_eff=dones_eff,
                        label_smoothing=label_smoothing,
                    )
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
                last_epoch_completed = epoch

                current_state_cpu = {
                    k: v.detach().cpu().clone() for k, v in policy.state_dict().items()
                }

                is_best = val_loss < best_val_loss
                if is_best:
                    best_val_loss = val_loss
                    best_epoch = epoch
                    best_train_loss = train_loss
                    best_val_metrics = val_metrics
                    best_state_dict = current_state_cpu
                    epochs_without_improve = 0
                else:
                    epochs_without_improve += 1

                # 1. Always save latest epoch PPO-ready checkpoint (`latest.pt`)
                latest_meta = _build_ckpt_metadata(
                    frame_skip=int(ds_info["frame_skip"]),
                    epoch=epoch,
                    best_epoch=best_epoch,
                    val_loss=val_loss,
                    train_loss=train_loss,
                    ds_info=ds_info,
                    grad_steps_done=grad_steps_done,
                    val_metrics=val_metrics,
                )
                latest_targets = [latest_ckpt_path]
                if checkpoint_interval > 0 and (epoch % checkpoint_interval == 0):
                    latest_targets.append(checkpoints_dir / f"bc_epoch_{epoch:03d}.pt")
                _save_cpu_checkpoint(
                    current_state_cpu,
                    continuous_dim=continuous_dim,
                    action_dims=ACTION_DIMS,
                    model_cfg=model_cfg,
                    paths=latest_targets,
                    metadata=latest_meta,
                )

                # 2. Save best val PPO-ready checkpoint (`bc_pretrained.pt`) whenever improved
                if is_best:
                    best_meta = _build_ckpt_metadata(
                        frame_skip=int(ds_info["frame_skip"]),
                        epoch=epoch,
                        best_epoch=best_epoch,
                        val_loss=best_val_loss,
                        train_loss=best_train_loss,
                        ds_info=ds_info,
                        grad_steps_done=grad_steps_done,
                        val_metrics=best_val_metrics,
                    )
                    _save_cpu_checkpoint(
                        best_state_dict,
                        continuous_dim=continuous_dim,
                        action_dims=ACTION_DIMS,
                        model_cfg=model_cfg,
                        paths=(best_ckpt_path,),
                        metadata=best_meta,
                    )

                ep_record = {
                    "epoch": epoch,
                    "lr": lr_now,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "best_val_loss": best_val_loss,
                    "val_main_loss": float(val_metrics["main_loss"]),
                    "val_c_loss": float(val_metrics["c_loss"]),
                    "val_btn_loss": float(val_metrics["btn_loss"]),
                    "main_acc": float(val_metrics["main_acc"]),
                    "c_acc": float(val_metrics["c_acc"]),
                    "btn_acc": float(val_metrics["btn_acc"]),
                    "btn_recall": val_metrics["btn_recall"],
                    "b_recall": float(val_metrics["b_recall"]),
                    "y_recall": float(val_metrics["y_recall"]),
                    "offstage_frames": int(val_metrics["offstage_frames"]),
                    "offstage_btn_acc": float(val_metrics["offstage_btn_acc"]),
                    "offstage_b_acc": float(val_metrics["offstage_b_acc"]),
                    "offstage_y_acc": float(val_metrics["offstage_y_acc"]),
                    "offstage_by_acc": float(val_metrics["offstage_by_acc"]),
                    "offstage_pred_b_rate": float(val_metrics["offstage_pred_b_rate"]),
                    "offstage_pred_y_rate": float(val_metrics["offstage_pred_y_rate"]),
                    "pred_btn_dist": val_metrics["pred_btn_dist"],
                    "epoch_sec": ep_sec,
                    "is_best": is_best,
                    "epochs_without_improve": epochs_without_improve,
                }
                history.append(ep_record)
                _append_metrics_jsonl(metrics_jsonl_path, ep_record)

                # 3. Save full resumable training state atomically every epoch
                _save_atomic_torch(
                    {
                        "model_state_dict": current_state_cpu,
                        "best_model_state_dict": best_state_dict,
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "epoch": epoch,
                        "grad_steps_done": grad_steps_done,
                        "best_epoch": best_epoch,
                        "best_val_loss": float(best_val_loss),
                        "best_train_loss": float(best_train_loss),
                        "best_val_metrics": best_val_metrics,
                        "epochs_without_improve": epochs_without_improve,
                        "history": history,
                        "model_config": asdict(model_cfg),
                        "continuous_dim": continuous_dim,
                        "action_dims": ACTION_DIMS,
                        "train_config": train_config,
                    },
                    resume_state_path,
                )

                # TensorBoard logging
                tb_writer.add_scalar("bc/train_loss", train_loss, epoch)
                tb_writer.add_scalar("bc/val_loss", val_loss, epoch)
                tb_writer.add_scalar("bc/best_val_loss", best_val_loss, epoch)
                tb_writer.add_scalar("bc/val_main_loss", float(val_metrics["main_loss"]), epoch)
                tb_writer.add_scalar("bc/val_c_loss", float(val_metrics["c_loss"]), epoch)
                tb_writer.add_scalar("bc/val_btn_loss", float(val_metrics["btn_loss"]), epoch)
                tb_writer.add_scalar("bc/val_main_acc", float(val_metrics["main_acc"]), epoch)
                tb_writer.add_scalar("bc/val_c_acc", float(val_metrics["c_acc"]), epoch)
                tb_writer.add_scalar("bc/val_btn_acc", float(val_metrics["btn_acc"]), epoch)
                tb_writer.add_scalar("bc/lr", lr_now, epoch)
                tb_writer.add_scalar(
                    "bc/offstage_btn_acc", float(val_metrics["offstage_btn_acc"]), epoch
                )
                tb_writer.add_scalar(
                    "bc/offstage_b_acc", float(val_metrics["offstage_b_acc"]), epoch
                )
                tb_writer.add_scalar(
                    "bc/offstage_y_acc", float(val_metrics["offstage_y_acc"]), epoch
                )
                tb_writer.add_scalar(
                    "bc/offstage_by_acc", float(val_metrics["offstage_by_acc"]), epoch
                )
                tb_writer.add_scalar(
                    "bc/offstage_pred_b_rate", float(val_metrics["offstage_pred_b_rate"]), epoch
                )
                tb_writer.add_scalar(
                    "bc/offstage_pred_y_rate", float(val_metrics["offstage_pred_y_rate"]), epoch
                )
                for bname, rec in val_metrics["btn_recall"].items():
                    tb_writer.add_scalar(f"bc/btn_recall_{bname}", float(rec), epoch)
                for bname, frac in val_metrics["pred_btn_dist"].items():
                    tb_writer.add_scalar(f"bc/pred_btn_{bname}", float(frac), epoch)
                tb_writer.flush()

                # MLflow logging
                if enable_mlflow:
                    mlflow_metrics = {
                        "bc/epoch": float(epoch),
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
                        "bc/offstage_btn_acc": float(val_metrics["offstage_btn_acc"]),
                        "bc/offstage_b_acc": float(val_metrics["offstage_b_acc"]),
                        "bc/offstage_y_acc": float(val_metrics["offstage_y_acc"]),
                        "bc/offstage_by_acc": float(val_metrics["offstage_by_acc"]),
                        "bc/offstage_pred_b_rate": float(val_metrics["offstage_pred_b_rate"]),
                        "bc/offstage_pred_y_rate": float(val_metrics["offstage_pred_y_rate"]),
                    }
                    for bname, rec in val_metrics["btn_recall"].items():
                        mlflow_metrics[f"bc/btn_recall_{bname}"] = float(rec)
                    for bname, frac in val_metrics["pred_btn_dist"].items():
                        mlflow_metrics[f"bc/pred_btn_{bname}"] = float(frac)
                    mlflow.log_metrics(mlflow_metrics, step=epoch)

                best_tag = " *best*" if is_best else ""
                print(
                    f"Epoch {epoch:02d}/{epochs:02d} | lr={lr_now:.2e} | "
                    f"train={train_loss:.4f} | val={val_loss:.4f} | "
                    f"acc(main={val_metrics['main_acc'] * 100:5.2f}%, "
                    f"c={val_metrics['c_acc'] * 100:5.2f}%, "
                    f"btn={val_metrics['btn_acc'] * 100:5.2f}%) | "
                    f"rec(B={val_metrics['b_recall'] * 100:4.1f}%, "
                    f"Y={val_metrics['y_recall'] * 100:4.1f}%) | "
                    f"off(B={val_metrics['offstage_b_acc'] * 100:4.1f}%, "
                    f"Y={val_metrics['offstage_y_acc'] * 100:4.1f}%, "
                    f"n={val_metrics['offstage_frames']:,}) | "
                    f"pred_btn=[{_format_btn_dist(val_metrics['pred_btn_dist'])}] | "
                    f"{ep_sec:.1f}s{best_tag}",
                    flush=True,
                )

                if patience > 0 and epochs_without_improve >= patience:
                    stopped_early = True
                    print(
                        f"[BC] Early stopping at epoch {epoch} "
                        f"(no val_loss improvement for {epochs_without_improve} epochs; "
                        f"best={best_val_loss:.4f} at epoch {best_epoch}).",
                        flush=True,
                    )
                    break

            # Finalize `bc_pretrained.pt` metadata with total epochs completed while keeping best weights
            if best_state_dict is not None and best_val_metrics:
                final_meta = _build_ckpt_metadata(
                    frame_skip=int(ds_info["frame_skip"]),
                    epoch=last_epoch_completed,
                    best_epoch=best_epoch,
                    val_loss=best_val_loss,
                    train_loss=best_train_loss,
                    ds_info=ds_info,
                    grad_steps_done=grad_steps_done,
                    val_metrics=best_val_metrics,
                )
                _save_cpu_checkpoint(
                    best_state_dict,
                    continuous_dim=continuous_dim,
                    action_dims=ACTION_DIMS,
                    model_cfg=model_cfg,
                    paths=(best_ckpt_path,),
                    metadata=final_meta,
                )
            else:
                final_meta = {}
    finally:
        tb_writer.close()

    total_sec = time.perf_counter() - start_wall
    if best_val_metrics:
        print(
            f"[BC] Finished at epoch {last_epoch_completed}/{epochs} in {total_sec:.1f}s | "
            f"Best epoch={best_epoch} | best_val_loss={best_val_loss:.4f} | "
            f"offstage(B={best_val_metrics['offstage_b_acc'] * 100:.1f}%, "
            f"Y={best_val_metrics['offstage_y_acc'] * 100:.1f}%, "
            f"B/Y={best_val_metrics['offstage_by_acc'] * 100:.1f}%) | "
            f"true_btn=[{_format_btn_dist(best_val_metrics['true_btn_dist'])}] | "
            f"pred_btn=[{_format_btn_dist(best_val_metrics['pred_btn_dist'])}] | "
            f"saved={best_ckpt_path}",
            flush=True,
        )

    return {
        "checkpoint_path": best_ckpt_path,
        "latest_path": latest_ckpt_path,
        "resume_state_path": resume_state_path,
        "metrics_jsonl_path": metrics_jsonl_path,
        "checkpoints_dir": checkpoints_dir,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_train_loss": best_train_loss,
        "final_train_loss": history[-1]["train_loss"] if history else float("inf"),
        "epochs_trained": last_epoch_completed,
        "stopped_early": stopped_early,
        "best_val_metrics": best_val_metrics,
        "history": history,
        "device": str(torch_device),
        "dataset_info": ds_info,
        "metadata": final_meta,
    }

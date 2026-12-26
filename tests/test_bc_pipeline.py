"""Unit tests for the Slippi BC data pipeline, BC trainer, and BC -> PPO warmup controls."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import melee
import numpy as np
import pytest
import torch

from melee_rl.config import DolphinConfig, EnvConfig, ModelConfig, PPOConfig
from melee_rl.data.slp_dataset import (
    BUTTON_NAMES,
    BUTTON_PRIORITY,
    BYTES_PER_GB,
    SHOULDER_THRESHOLD,
    aggregate_controller_states,
    build_bc_shards,
    controller_state_to_action,
    parse_slp_file,
    plan_replay_downloads,
    quantize_c_stick,
    quantize_main_stick,
)
from melee_rl.env.action_space import (
    ACTION_DIMS,
    C_STICK_POSITIONS,
    MAIN_STICK_POSITIONS,
    action_to_onehot,
)
from melee_rl.env.observation import continuous_obs_dim
from melee_rl.model.policy import RecurrentActorCritic
from melee_rl.train import ppo as ppo_mod
from melee_rl.train.bc import (
    OFFSTAGE_FEATURE_IDX,
    BCDataset,
    ShardBufferedLoader,
    build_train_val_datasets,
    build_train_val_loaders,
    evaluate_bc,
    load_shard,
    train_bc,
)
from melee_rl.train.ppo import CurriculumManager, RecurrentRolloutBuffer, ppo_update

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ctrl(
    main: tuple[float, float] = (0.5, 0.5),
    c: tuple[float, float] = (0.5, 0.5),
    buttons: dict[melee.Button, bool] | None = None,
    l_shoulder: float = 0.0,
    r_shoulder: float = 0.0,
) -> SimpleNamespace:
    return SimpleNamespace(
        main_stick=main,
        c_stick=c,
        button=buttons or {},
        l_shoulder=l_shoulder,
        r_shoulder=r_shoulder,
    )


def _write_synthetic_shard(
    path: Path,
    *,
    num_trajs: int = 3,
    traj_len: int = 40,
    cont_dim: int = 97,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    total = num_trajs * traj_len
    cont = rng.standard_normal((total, cont_dim)).astype(np.float32)
    action_ids = rng.integers(0, 300, size=(total, 2), dtype=np.int64)
    # Construct learnable target_actions deterministically correlated with cont[:, :3]
    # so BC smoke training reliably decreases loss. Also mark ~20% of steps offstage
    # (`cont[:, 9] = 1.0`) with B/Y targets so offstage recovery metrics are exercised.
    offstage_mask = cont[:, 2] > 0.85
    cont[:, OFFSTAGE_FEATURE_IDX] = offstage_mask.astype(np.float32)
    main_t = ((cont[:, 0] > 0.0).astype(np.int64) * 1 + (cont[:, 1] > 0.5).astype(np.int64) * 2) % ACTION_DIMS[0]
    c_t = ((cont[:, 2] > 0.8).astype(np.int64) * 1) % ACTION_DIMS[1]
    btn_t = np.where(
        offstage_mask & (cont[:, 0] >= 0.0),
        2,
        np.where(
            offstage_mask & (cont[:, 0] < 0.0),
            3,
            np.where(cont[:, 0] > 0.7, 2, np.where(cont[:, 1] > 0.7, 3, 0)),
        ),
    ).astype(np.int64)
    target_actions = np.stack([main_t, c_t, btn_t], axis=-1)
    dones = np.zeros(total, dtype=np.float32)
    for i in range(num_trajs):
        dones[i * traj_len] = 1.0

    payload = {
        "continuous": torch.from_numpy(cont),
        "action_ids": torch.from_numpy(action_ids),
        "target_actions": torch.from_numpy(target_actions),
        "dones": torch.from_numpy(dones),
        "meta": {
            "num_trajectories": num_trajs,
            "num_steps": total,
            "frame_skip": 1,
            "include_opp_ledge": True,
            "action_dims": ACTION_DIMS,
            "stage_counts": {"FINAL_DESTINATION": num_trajs},
            "button_counts": {name: int((btn_t == i).sum()) for i, name in enumerate(BUTTON_NAMES)},
        },
    }
    torch.save(payload, path)
    return payload


def _make_synthetic_buffer(
    cont_dim: int,
    hidden_dim: int,
    rollout_steps: int = 16,
    num_workers: int = 2,
    seed: int = 123,
) -> RecurrentRolloutBuffer:
    rng = np.random.default_rng(seed)
    buf = RecurrentRolloutBuffer(
        rollout_steps=rollout_steps,
        num_workers=num_workers,
        continuous_dim=cont_dim,
        hidden_dim=hidden_dim,
    )
    buf.continuous[:] = rng.standard_normal((rollout_steps, num_workers, cont_dim)).astype(
        np.float32
    )
    buf.action_ids[:] = rng.integers(0, 200, size=(rollout_steps, num_workers, 2))
    for i, dim in enumerate(ACTION_DIMS):
        buf.actions[:, :, i] = rng.integers(0, dim, size=(rollout_steps, num_workers))
    buf.log_probs[:] = -3.0
    # Deterministic non-zero returns signal so critic_head can clearly reduce MSE loss
    buf.rewards[:] = 0.5 + 0.25 * buf.continuous[:, :, 0]
    buf.values[:] = 0.0
    buf.dones[8, 0] = 1.0
    buf.compute_gae(
        np.zeros(num_workers, dtype=np.float32),
        np.zeros(num_workers, dtype=np.float32),
        gamma=0.99,
        gae_lambda=0.95,
    )
    return buf


def _snapshot_params(
    policy: RecurrentActorCritic,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    critic_ids = {id(p) for p in policy.critic_head.parameters()}
    frozen: dict[str, torch.Tensor] = {}
    critic: dict[str, torch.Tensor] = {}
    for name, p in policy.named_parameters():
        if id(p) in critic_ids:
            critic[name] = p.detach().clone()
        else:
            frozen[name] = p.detach().clone()
    return frozen, critic


# ---------------------------------------------------------------------------
# 1. Action quantization & 2-frame window aggregation tests
# ---------------------------------------------------------------------------


def test_stick_quantization_nearest_neighbor_and_sanitization() -> None:
    # Every canonical main-stick position maps cleanly to its own index (exact and slightly perturbed)
    for idx, (mx, my) in enumerate(MAIN_STICK_POSITIONS):
        assert quantize_main_stick(mx, my) == idx
        assert quantize_main_stick(min(1.0, max(0.0, mx + 0.01)), min(1.0, max(0.0, my - 0.01))) == idx

    # Every canonical C-stick position maps cleanly to its own index
    for idx, (cx, cy) in enumerate(C_STICK_POSITIONS):
        assert quantize_c_stick(cx, cy) == idx
        assert quantize_c_stick(min(1.0, max(0.0, cx - 0.02)), min(1.0, max(0.0, cy + 0.02))) == idx

    # Non-finite / out-of-range coordinates sanitize cleanly without raising
    assert quantize_main_stick(float("nan"), float("inf")) == 0
    assert quantize_c_stick(float("nan"), -float("inf")) == 0
    assert quantize_main_stick(1.5, 0.5) == 1  # clamped to (1.0, 0.5) = full right
    assert quantize_c_stick(-0.5, 0.5) == 3  # clamped to (0.0, 0.5) = left


def test_controller_state_to_action_folding_and_priority() -> None:
    # Neutral frame -> (0, 0, 0)
    assert controller_state_to_action(_ctrl()) == (0, 0, 0)

    # X folds to Y (index 3)
    assert controller_state_to_action(_ctrl(buttons={melee.Button.BUTTON_X: True}))[2] == 3
    assert controller_state_to_action(_ctrl(buttons={melee.Button.BUTTON_Y: True}))[2] == 3

    # R digital folds to L (index 5)
    assert controller_state_to_action(_ctrl(buttons={melee.Button.BUTTON_R: True}))[2] == 5
    assert controller_state_to_action(_ctrl(buttons={melee.Button.BUTTON_L: True}))[2] == 5

    # Analog shoulders > SHOULDER_THRESHOLD fold to L; <= threshold stay None
    assert controller_state_to_action(_ctrl(l_shoulder=SHOULDER_THRESHOLD + 0.05))[2] == 5
    assert controller_state_to_action(_ctrl(r_shoulder=SHOULDER_THRESHOLD + 0.05))[2] == 5
    assert controller_state_to_action(_ctrl(l_shoulder=SHOULDER_THRESHOLD))[2] == 0
    assert controller_state_to_action(_ctrl(r_shoulder=0.1))[2] == 0

    # Melee injects synthetic l_shoulder=0.35 on Z presses -> must still resolve to Z (4), not L (5)
    z_with_synth_shoulder = _ctrl(
        buttons={melee.Button.BUTTON_Z: True, melee.Button.BUTTON_A: True},
        l_shoulder=0.35,
    )
    assert controller_state_to_action(z_with_synth_shoulder)[2] == 4

    # Priority ordering check: BUTTON_PRIORITY = (2:B, 3:Y, 4:Z, 5:L, 1:A, 0:None)
    assert BUTTON_PRIORITY == (2, 3, 4, 5, 1, 0)
    # B beats Y, Z, L, A
    assert (
        controller_state_to_action(
            _ctrl(
                buttons={
                    melee.Button.BUTTON_A: True,
                    melee.Button.BUTTON_B: True,
                    melee.Button.BUTTON_X: True,
                    melee.Button.BUTTON_Z: True,
                    melee.Button.BUTTON_R: True,
                }
            )
        )[2]
        == 2
    )
    # Y (via X) beats Z, L, A
    assert (
        controller_state_to_action(
            _ctrl(
                buttons={
                    melee.Button.BUTTON_A: True,
                    melee.Button.BUTTON_X: True,
                    melee.Button.BUTTON_Z: True,
                    melee.Button.BUTTON_L: True,
                }
            )
        )[2]
        == 3
    )
    # Z beats L and A (shield-grab presses L + Z -> Z)
    assert (
        controller_state_to_action(
            _ctrl(
                buttons={
                    melee.Button.BUTTON_A: True,
                    melee.Button.BUTTON_Z: True,
                    melee.Button.BUTTON_L: True,
                }
            )
        )[2]
        == 4
    )
    # L beats A
    assert (
        controller_state_to_action(
            _ctrl(buttons={melee.Button.BUTTON_A: True, melee.Button.BUTTON_R: True})
        )[2]
        == 5
    )


def test_aggregate_controller_states_2frame_window_preserves_taps_and_directions() -> None:
    # 1-frame short-hop tap on frame 2 (after neutral frame 1) is preserved
    f_neutral = _ctrl()
    f_shorthop = _ctrl(buttons={melee.Button.BUTTON_X: True})
    assert aggregate_controller_states([f_neutral, f_shorthop]) == (0, 0, 3)
    assert aggregate_controller_states([f_shorthop, f_neutral]) == (0, 0, 3)

    # 1-frame L-cancel analog tap on frame 1 is preserved
    f_lcancel = _ctrl(l_shoulder=0.6)
    assert aggregate_controller_states([f_lcancel, f_neutral])[2] == 5

    # Directional Up-B synchronization:
    # Frame 1 holds full right with no button; Frame 2 holds full up + B.
    # Winning button is B, and main stick MUST come from Frame 2 (UP=3), not Frame 1 (RIGHT=1)!
    up_idx = quantize_main_stick(0.5, 1.0)
    right_idx = quantize_main_stick(1.0, 0.5)
    assert up_idx != right_idx
    f_dash_right = _ctrl(main=(1.0, 0.5))
    f_up_b = _ctrl(main=(0.5, 1.0), buttons={melee.Button.BUTTON_B: True})
    assert aggregate_controller_states([f_dash_right, f_up_b]) == (up_idx, 0, 2)

    # 1-frame C-stick flick (e.g. bair/dair) is preserved even if other frame is neutral
    c_down_idx = quantize_c_stick(0.5, 0.0)
    f_c_flick = _ctrl(c=(0.5, 0.0))
    assert aggregate_controller_states([f_neutral, f_c_flick]) == (0, c_down_idx, 0)
    assert aggregate_controller_states([f_c_flick, f_neutral]) == (0, c_down_idx, 0)

    # When both frames have no button, pick main stick with larger deflection (dash beats walk/neutral)
    f_walk_right = _ctrl(main=(0.75, 0.5))
    assert aggregate_controller_states([f_walk_right, f_dash_right]) == (right_idx, 0, 0)

    # Multi-button across 2 frames resolves by BUTTON_PRIORITY (B on frame 2 beats A on frame 1)
    f_a = _ctrl(main=(1.0, 0.5), buttons={melee.Button.BUTTON_A: True})
    f_shine = _ctrl(main=(0.5, 0.0), buttons={melee.Button.BUTTON_B: True})
    down_idx = quantize_main_stick(0.5, 0.0)
    assert aggregate_controller_states([f_a, f_shine]) == (down_idx, 0, 2)

    # Empty & single-element edge cases
    assert aggregate_controller_states([]) == (0, 0, 0)
    assert aggregate_controller_states([f_shine]) == (down_idx, 0, 2)


# ---------------------------------------------------------------------------
# 2. Shard format, BCDataset, train_bc smoke test & checkpoint compatibility
# ---------------------------------------------------------------------------


def test_shard_validation_bc_dataset_and_train_val_splits(tmp_path: Path) -> None:
    cont_dim = continuous_obs_dim(4, include_opp_ledge=True)
    assert cont_dim == 97

    shard0 = tmp_path / "shard_000.pt"
    shard1 = tmp_path / "shard_001.pt"
    _write_synthetic_shard(shard0, num_trajs=4, traj_len=32, cont_dim=cont_dim, seed=1)
    _write_synthetic_shard(shard1, num_trajs=4, traj_len=32, cont_dim=cont_dim, seed=2)

    loaded = load_shard(shard0)
    assert loaded["continuous"].shape == (128, 97)
    assert loaded["continuous"].dtype == torch.float32
    assert loaded["action_ids"].shape == (128, 2)
    assert loaded["action_ids"].dtype == torch.int64
    assert loaded["target_actions"].shape == (128, 3)
    assert loaded["target_actions"].dtype == torch.int64
    assert loaded["dones"].shape == (128,)
    assert loaded["dones"].dtype == torch.float32
    assert loaded["dones"][0].item() == 1.0

    # Missing key raises ValueError
    bad_shard = tmp_path / "bad.pt"
    torch.save({"continuous": torch.zeros(10, 97)}, bad_shard)
    with pytest.raises(ValueError, match="missing required keys"):
        load_shard(bad_shard)
    bad_shard.unlink()

    # BCDataset preserves mid-chunk dones boundaries (traj_len=32, seq_len=64 -> done at t=0 and t=32)
    ds = BCDataset(shard0, seq_len=64)
    assert len(ds) == 2
    sample0 = ds[0]
    assert sample0["continuous"].shape == (64, 97)
    assert sample0["action_ids"].shape == (64, 2)
    assert sample0["target_actions"].shape == (64, 3)
    assert sample0["dones"].shape == (64,)
    assert sample0["dones"][0].item() == 1.0
    assert sample0["dones"][32].item() == 1.0
    assert float(sample0["dones"].sum().item()) == 2.0

    # Whole-trajectory train/val split on 8 trajectories
    train_ds, val_ds, info = build_train_val_datasets(tmp_path, seq_len=32, val_fraction=0.25)
    assert info["split_mode"] == "trajectory"
    assert info["train_trajectories"] == 6
    assert info["val_trajectories"] == 2
    assert len(train_ds) == 6
    assert len(val_ds) == 2

    # Fallback to trailing_chunks when only 1 trajectory exists
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    _write_synthetic_shard(
        single_dir / "shard_000.pt", num_trajs=1, traj_len=128, cont_dim=cont_dim, seed=3
    )
    tr_s, va_s, info_s = build_train_val_datasets(single_dir, seq_len=32, val_fraction=0.25)
    assert info_s["split_mode"] == "trailing_chunks"
    assert len(tr_s) == 3
    assert len(va_s) == 1


def test_train_bc_smoke_and_checkpoint_load_compatibility(tmp_path: Path) -> None:
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    cont_dim = continuous_obs_dim(4, include_opp_ledge=True)
    _write_synthetic_shard(shards_dir / "shard_000.pt", num_trajs=6, traj_len=64, cont_dim=cont_dim, seed=10)
    _write_synthetic_shard(shards_dir / "shard_001.pt", num_trajs=6, traj_len=64, cont_dim=cont_dim, seed=11)

    save_dir = tmp_path / "bc_out"
    result = train_bc(
        shards_dir=shards_dir,
        save_dir=save_dir,
        epochs=6,
        batch_size=4,
        seq_len=32,
        lr=3e-3,
        device="cpu",
        seed=42,
        model_config=ModelConfig(hidden_dim=64, autoregressive_heads=True),
        enable_mlflow=False,
    )

    best_ckpt = Path(result["checkpoint_path"])
    latest_ckpt = Path(result["latest_path"])
    assert best_ckpt.name == "bc_pretrained.pt" and best_ckpt.exists()
    assert latest_ckpt.name == "latest.pt" and latest_ckpt.exists()

    # Training loss must decrease on the learnable synthetic dataset
    losses = [ep["train_loss"] for ep in result["history"]]
    assert losses[-1] < losses[0], f"Expected BC train_loss to decrease, got {losses}"
    assert np.isfinite(result["best_val_loss"])

    # Checkpoint loads cleanly via RecurrentActorCritic.load() with exact PPO-compatible metadata
    policy, meta = RecurrentActorCritic.load(str(best_ckpt), device="cpu")
    assert policy.continuous_dim == 97
    assert policy.action_dims == ACTION_DIMS
    assert policy.autoregressive_heads is True
    assert meta["global_step"] == 0
    assert meta["update"] == 0
    assert meta["cpu_level"] == 1
    assert meta["frame_skip"] == 1
    assert "optimizer_state_dict" not in meta, "BC checkpoint must omit optimizer_state_dict for PPO!"
    assert "bc_val_loss" in meta and np.isfinite(meta["bc_val_loss"])
    assert "bc_pred_btn_dist" in meta

    # Loaded policy supports single-step inference and evaluate_actions cleanly
    policy.eval()
    h = policy.initial_hidden(2)
    actions, log_probs, values, next_h = policy.act(
        torch.randn(2, 97), torch.zeros(2, 2, dtype=torch.long), h, deterministic=True
    )
    assert actions.shape == (2, 3)
    assert log_probs.shape == (2,)
    assert values.shape == (2,)
    assert next_h.shape == h.shape


def test_real_bc_shard_contract_if_present() -> None:
    checked_any = False
    for shard0 in (
        Path("data/bc_shards/shard_000.pt"),
        Path("data/bc_shards_2gb/shard_000.pt"),
    ):
        if not shard0.exists():
            continue
        checked_any = True

        data = load_shard(shard0)
        cont = data["continuous"]
        aids = data["action_ids"]
        tacts = data["target_actions"]
        dones = data["dones"]
        meta = data["meta"]

        assert cont.shape[1] == 97
        assert aids.shape == (cont.shape[0], 2)
        assert int(aids.min().item()) >= 0
        assert torch.isfinite(cont).all()
        assert dones[0].item() == 1.0
        assert int((dones > 0.5).sum().item()) == int(meta["num_trajectories"])
        assert meta["frame_skip"] == 1
        assert meta["include_opp_ledge"] is True
        assert tuple(meta["action_dims"]) == ACTION_DIMS

        for i, dim in enumerate(ACTION_DIMS):
            assert int(tacts[:, i].min().item()) >= 0
            assert int(tacts[:, i].max().item()) < dim

        # Verify prev_action one-hot (last 28 floats of continuous) matches target_actions[t-1]
        # and resets to (0, 0, 0) whenever dones[t] == 1.0 (zero target leakage!).
        zero_oh = torch.from_numpy(action_to_onehot((0, 0, 0)))
        assert torch.allclose(cont[0, -28:], zero_oh)
        if cont.shape[0] > 1 and dones[1].item() < 0.5:
            prev_expected = torch.from_numpy(action_to_onehot(tacts[0].tolist()))
            assert torch.allclose(cont[1, -28:], prev_expected)

    if not checked_any:
        pytest.skip("No real BC shards present under data/bc_shards*.")


def test_plan_replay_downloads_target_gb_budgeting() -> None:
    half_gb = BYTES_PER_GB // 2
    remote = [
        ("FOX/batch_00/game_01 (FD).slp", half_gb),
        ("FOX/batch_00/game_02 (BF).slp", half_gb),
        ("FOX/batch_00/game_03 (FD).slp", half_gb),
        ("FOX/batch_01/game_03 (FD).slp", half_gb),  # duplicate filename across batch
        ("FOX/batch_01/game_04 (DL).slp", half_gb),
        ("FOX/batch_01/game_05 (FD).slp", half_gb),
        ("FOX/batch_01/readme.txt", 1024),  # non-.slp ignored
    ]
    existing = {"game_01 (FD).slp": half_gb, "empty.slp": 0}

    # Target 1.5 GiB with 0.5 GiB already on disk -> should pick exactly 2 new files (game_02, game_03)
    plan = plan_replay_downloads(remote, existing_files=existing, target_gb=1.5)
    assert plan["existing_count"] == 1
    assert plan["existing_bytes"] == half_gb
    assert [p for p, _ in plan["to_download"]] == [
        "FOX/batch_00/game_02 (BF).slp",
        "FOX/batch_00/game_03 (FD).slp",
    ]
    assert plan["projected_total_files"] == 3
    assert plan["projected_total_bytes"] == 3 * half_gb

    # Duplicate filename game_03 is skipped when needing 2.0 GiB (picks game_04 instead)
    plan_2gb = plan_replay_downloads(remote, existing_files=existing, target_gb=2.0)
    assert [p for p, _ in plan_2gb["to_download"]] == [
        "FOX/batch_00/game_02 (BF).slp",
        "FOX/batch_00/game_03 (FD).slp",
        "FOX/batch_01/game_04 (DL).slp",
    ]

    # Already satisfied budget -> empty download plan
    plan_done = plan_replay_downloads(remote, existing_files=existing, target_gb=0.4)
    assert plan_done["to_download"] == []
    assert plan_done["planned_new_bytes"] == 0

    # fd_only selects only (FD) replays (skipping game_02 BF and game_04 DL)
    plan_fd = plan_replay_downloads(remote, existing_files=existing, target_gb=1.5, fd_only=True)
    assert [p for p, _ in plan_fd["to_download"]] == [
        "FOX/batch_00/game_03 (FD).slp",
        "FOX/batch_01/game_05 (FD).slp",
    ]

    # max_files caps total files (existing + new)
    plan_cap = plan_replay_downloads(remote, existing_files=existing, max_files=2)
    assert len(plan_cap["to_download"]) == 1
    assert plan_cap["projected_total_files"] == 2

    with pytest.raises(ValueError, match="target_gb"):
        plan_replay_downloads(remote, target_gb=0.0)


def test_shard_buffered_loader_and_offstage_metrics(tmp_path: Path) -> None:
    cont_dim = continuous_obs_dim(4, include_opp_ledge=True)
    for i in range(6):
        _write_synthetic_shard(
            tmp_path / f"shard_{i:03d}.pt",
            num_trajs=2,
            traj_len=64,
            cont_dim=cont_dim,
            seed=100 + i,
        )

    train_loader, val_loader, info = build_train_val_loaders(
        tmp_path,
        seq_len=32,
        batch_size=4,
        val_fraction=0.2,
        shard_buffer_size=2,
        seed=42,
    )
    assert isinstance(train_loader, ShardBufferedLoader)
    assert isinstance(val_loader, ShardBufferedLoader)
    assert info["loader_mode"] == "shard_buffered"
    assert info["split_mode"] == "shard"
    assert info["train_shards"] == 5
    assert info["val_shards"] == 1
    assert set(train_loader.shard_paths).isdisjoint(set(val_loader.shard_paths))

    # Bounded RAM buffer: at most 2 shards loaded at once across 5 train shards -> 3 buffers
    batches_ep1 = list(train_loader.iter_epoch(1))
    assert train_loader.last_epoch_max_shards == 2
    assert train_loader.last_epoch_buffers == 3
    total_chunks = sum(int(b["continuous"].shape[0]) for b in batches_ep1)
    assert total_chunks == info["train_chunks"]

    # Deterministic shuffling for the same epoch index
    batches_ep1_repeat = list(train_loader.iter_epoch(1))
    assert torch.equal(batches_ep1[0]["continuous"], batches_ep1_repeat[0]["continuous"])

    # evaluate_bc computes finite per-button recall and offstage B/Y metrics on ShardBufferedLoader
    policy = RecurrentActorCritic(
        cont_dim, ACTION_DIMS, ModelConfig(hidden_dim=32, autoregressive_heads=True)
    )
    metrics = evaluate_bc(policy, val_loader, torch.device("cpu"))
    assert metrics["offstage_frames"] > 0
    assert set(metrics["btn_recall"].keys()) == set(BUTTON_NAMES)
    for k in (
        "loss",
        "main_acc",
        "c_acc",
        "btn_acc",
        "b_recall",
        "y_recall",
        "offstage_btn_acc",
        "offstage_b_acc",
        "offstage_y_acc",
        "offstage_by_acc",
        "offstage_pred_b_rate",
        "offstage_pred_y_rate",
    ):
        assert 0.0 <= float(metrics[k]) or k == "loss"
        assert np.isfinite(metrics[k])


def test_train_bc_incremental_checkpoints_resume_and_early_stopping(tmp_path: Path) -> None:
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    cont_dim = continuous_obs_dim(4, include_opp_ledge=True)
    for i in range(6):
        _write_synthetic_shard(
            shards_dir / f"shard_{i:03d}.pt",
            num_trajs=3,
            traj_len=64,
            cont_dim=cont_dim,
            seed=200 + i,
        )

    save_dir = tmp_path / "bc_run"
    res1 = train_bc(
        shards_dir=shards_dir,
        save_dir=save_dir,
        epochs=4,
        batch_size=8,
        seq_len=32,
        lr=3e-3,
        lr_min=1e-4,
        warmup_epochs=1,
        label_smoothing=0.05,
        patience=8,
        shard_buffer_size=2,
        checkpoint_interval=2,
        device="cpu",
        seed=42,
        model_config=ModelConfig(hidden_dim=32, autoregressive_heads=True),
        enable_mlflow=False,
    )

    assert res1["epochs_trained"] == 4
    assert res1["stopped_early"] is False
    assert res1["dataset_info"]["loader_mode"] == "shard_buffered"

    # Incremental PPO-ready checkpoints exist at epoch 2 and epoch 4 without optimizer state
    ep2_ckpt = save_dir / "checkpoints" / "bc_epoch_002.pt"
    ep4_ckpt = save_dir / "checkpoints" / "bc_epoch_004.pt"
    assert ep2_ckpt.exists() and ep4_ckpt.exists()
    assert not (save_dir / "checkpoints" / "bc_epoch_001.pt").exists()
    p_ep2, meta_ep2 = RecurrentActorCritic.load(str(ep2_ckpt), device="cpu")
    assert p_ep2.continuous_dim == 97
    assert meta_ep2["bc_epochs"] == 2
    assert "optimizer_state_dict" not in meta_ep2
    assert "bc_offstage_b_acc" in meta_ep2 and "bc_offstage_y_acc" in meta_ep2

    # Resume state, JSONL metrics, and TensorBoard directory exist
    resume_state_path = save_dir / "bc_resume_state.pt"
    jsonl_path = save_dir / "bc_metrics.jsonl"
    tb_files = list((save_dir / "tb").glob("events.out.tfevents.*"))
    assert resume_state_path.exists()
    assert jsonl_path.exists()
    assert len(tb_files) >= 1

    resume_blob = torch.load(resume_state_path, map_location="cpu", weights_only=False)
    for req_key in (
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "epoch",
        "best_val_loss",
        "epochs_without_improve",
        "history",
        "model_config",
        "train_config",
    ):
        assert req_key in resume_blob
    assert resume_blob["epoch"] == 4

    lines1 = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["epoch"] for r in lines1] == [1, 2, 3, 4]
    assert all("offstage_b_acc" in r and "offstage_y_acc" in r and "btn_recall" in r for r in lines1)

    # Resume training cleanly from epoch 4 -> epoch 6
    res2 = train_bc(
        shards_dir=shards_dir,
        save_dir=save_dir,
        epochs=6,
        batch_size=8,
        seq_len=32,
        lr=3e-3,
        lr_min=1e-4,
        warmup_epochs=1,
        label_smoothing=0.05,
        patience=8,
        shard_buffer_size=2,
        checkpoint_interval=2,
        resume_bc=resume_state_path,
        device="cpu",
        seed=42,
        enable_mlflow=False,
    )
    assert res2["epochs_trained"] == 6
    assert len(res2["history"]) == 6
    assert (save_dir / "checkpoints" / "bc_epoch_006.pt").exists()
    lines2 = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["epoch"] for r in lines2] == [1, 2, 3, 4, 5, 6]

    # Early stopping triggers when patience=1 and LR=0 (so val_loss cannot improve after epoch 1)
    es_dir = tmp_path / "bc_early_stop"
    res_es = train_bc(
        shards_dir=shards_dir,
        save_dir=es_dir,
        epochs=6,
        batch_size=8,
        seq_len=32,
        lr=0.0,
        lr_min=0.0,
        warmup_epochs=0,
        patience=1,
        shard_buffer_size=2,
        checkpoint_interval=0,
        device="cpu",
        seed=42,
        model_config=ModelConfig(hidden_dim=32, autoregressive_heads=True),
        enable_mlflow=False,
    )
    assert res_es["stopped_early"] is True
    assert res_es["epochs_trained"] == 2


def test_60hz_defaults_across_config_data_and_bc() -> None:
    env_cfg = EnvConfig()
    assert env_cfg.frame_skip == 1
    assert env_cfg.max_episode_steps == 28800

    ppo_cfg = PPOConfig()
    assert ppo_cfg.rollout_steps == 1024
    assert ppo_cfg.seq_len == 128
    assert np.isclose(ppo_cfg.gamma, 0.9975)

    assert inspect.signature(parse_slp_file).parameters["frame_skip"].default == 1
    assert inspect.signature(build_bc_shards).parameters["frame_skip"].default == 1
    assert inspect.signature(BCDataset.__init__).parameters["seq_len"].default == 128
    assert inspect.signature(train_bc).parameters["seq_len"].default == 128


# ---------------------------------------------------------------------------
# 3. PPO critic-only warmup & --start-cpu-level curriculum override tests
# ---------------------------------------------------------------------------


def test_ppo_critic_warmup_preserves_actor_and_trunk_bit_for_bit() -> None:
    torch.manual_seed(0)
    cont_dim = continuous_obs_dim(4, include_opp_ledge=True)
    assert cont_dim == 97
    m_cfg = ModelConfig(hidden_dim=64, autoregressive_heads=True)
    p_cfg = PPOConfig(
        num_workers=2,
        rollout_steps=16,
        seq_len=8,
        num_epochs=3,
        num_minibatches=2,
        target_kl=0.0001,  # Must be ignored during critic_only updates
    )
    policy = RecurrentActorCritic(cont_dim, ACTION_DIMS, m_cfg)
    buf = _make_synthetic_buffer(cont_dim, hidden_dim=64)

    # 1. Dedicated critic optimizer: actor + trunk stay bit-for-bit identical, v_loss decreases
    critic_opt = torch.optim.Adam(policy.critic_head.parameters(), lr=1e-2, eps=1e-5)
    frozen_before, critic_before = _snapshot_params(policy)

    v_losses = []
    for _ in range(5):
        metrics = ppo_update(
            policy,
            critic_opt,
            buf,
            p_cfg,
            ent_coef=0.01,
            device=torch.device("cpu"),
            critic_only=True,
        )
        assert metrics["pg_loss"] == 0.0
        assert metrics["approx_kl"] == 0.0
        assert metrics["v_loss"] > 0.0
        assert metrics["entropy"] > 0.0
        assert metrics["grad_steps"] == float(p_cfg.num_epochs * p_cfg.num_minibatches)
        v_losses.append(metrics["v_loss"])

    assert v_losses[-1] < v_losses[0], f"Expected v_loss to decrease, got {v_losses}"

    frozen_after, critic_after = _snapshot_params(policy)
    for name, before in frozen_before.items():
        assert torch.equal(before, frozen_after[name]), (
            f"Non-critic parameter {name} changed during critic_only update!"
        )
    assert any(
        not torch.equal(before, critic_after[name]) for name, before in critic_before.items()
    ), "Expected critic_head parameters to update during critic_only update"

    # All requires_grad flags must be restored to True after critic_only update
    assert all(p.requires_grad for p in policy.parameters())

    # 2. Even with a full AdamW optimizer (weight_decay > 0 & warm momentum),
    #    non-critic weights must remain bit-for-bit identical during critic_only=True.
    full_opt = torch.optim.AdamW(policy.parameters(), lr=1e-2, weight_decay=0.1)
    # Prime AdamW state on all parameters via one standard update
    ppo_update(
        policy,
        full_opt,
        buf,
        p_cfg,
        ent_coef=0.01,
        device=torch.device("cpu"),
        critic_only=False,
    )
    frozen_before_full, critic_before_full = _snapshot_params(policy)

    metrics_full = ppo_update(
        policy,
        full_opt,
        buf,
        p_cfg,
        ent_coef=0.01,
        device=torch.device("cpu"),
        critic_only=True,
    )
    assert metrics_full["pg_loss"] == 0.0
    assert metrics_full["approx_kl"] == 0.0
    frozen_after_full, critic_after_full = _snapshot_params(policy)
    for name, before in frozen_before_full.items():
        assert torch.equal(before, frozen_after_full[name]), (
            f"Non-critic parameter {name} drifted with full AdamW during critic_only=True!"
        )
    assert any(
        not torch.equal(before, critic_after_full[name])
        for name, before in critic_before_full.items()
    )


def test_start_cpu_level_curriculum_override() -> None:
    cfg_lv5 = PPOConfig(
        curriculum_levels=[1, 3, 5, 7, 9],
        curriculum_window=4,
        enable_self_play_after_level=7,
        start_cpu_level=5,
    )
    cur = CurriculumManager(cfg_lv5)
    assert cur.current_cpu_level == 5
    assert len(cur.win_history) == 0
    assert cur.self_play_active is False

    # Intermediate level snaps to first curriculum level >= requested level
    cfg_lv4 = PPOConfig(curriculum_levels=[1, 3, 5, 7, 9], start_cpu_level=4)
    assert CurriculumManager(cfg_lv4).current_cpu_level == 5

    # Level at or above self-play threshold enables self-play
    cfg_lv7 = PPOConfig(
        curriculum_levels=[1, 3, 5, 7, 9],
        enable_self_play_after_level=7,
        start_cpu_level=7,
    )
    cur7 = CurriculumManager(cfg_lv7)
    assert cur7.current_cpu_level == 7
    assert cur7.self_play_active is True

    # restore_cpu_level clears pre-existing win_history
    cur.record_episode(True)
    cur.record_episode(False)
    assert len(cur.win_history) == 2
    cur.restore_cpu_level(3)
    assert cur.current_cpu_level == 3
    assert len(cur.win_history) == 0
    assert cur.self_play_active is False


def test_train_ppo_bc_resume_warmup_and_start_cpu_level(tmp_path: Path, monkeypatch) -> None:
    torch.manual_seed(7)
    cont_dim = continuous_obs_dim(4, include_opp_ledge=True)
    bc_policy = RecurrentActorCritic(
        cont_dim, ACTION_DIMS, ModelConfig(hidden_dim=32, autoregressive_heads=True)
    )
    bc_ckpt = tmp_path / "bc_pretrained.pt"
    # Save BC-style checkpoint (no optimizer_state_dict, no curriculum_state, global_step=0)
    bc_policy.save(
        str(bc_ckpt),
        metadata={
            "global_step": 0,
            "update": 0,
            "cpu_level": 1,
            "bc_epochs": 5,
            "bc_val_loss": 1.23,
        },
    )
    bc_frozen_init, bc_critic_init = _snapshot_params(bc_policy)

    captured_env_cfgs: list[EnvConfig] = []

    class DummyVecEnv:
        def __init__(self, num_workers: int, dolphin_config: DolphinConfig, env_config: EnvConfig):
            self.num_workers = num_workers
            captured_env_cfgs.append(env_config)
            self._rng = np.random.default_rng(0)

        def reset(self):
            return {
                "continuous": self._rng.standard_normal((self.num_workers, cont_dim)).astype(
                    np.float32
                ),
                "action_ids": np.zeros((self.num_workers, 2), dtype=np.int64),
            }

        def step(self, actions):
            obs = self.reset()
            rewards = np.full(self.num_workers, 0.25, dtype=np.float32)
            dones = np.zeros(self.num_workers, dtype=np.float32)
            infos = [{} for _ in range(self.num_workers)]
            return obs, rewards, dones, infos

        def set_shaping_scale(self, scale: float) -> None:
            pass

        def set_all_cpu_level(self, level: int) -> None:
            pass

        def set_opponent(self, worker_idx: int, spec: dict) -> None:
            pass

        def close(self) -> None:
            pass

    update_snapshots: list[tuple[bool, dict[str, torch.Tensor], dict[str, torch.Tensor]]] = []
    real_ppo_update = ppo_mod.ppo_update

    def spy_ppo_update(policy, optimizer, buf, cfg, ent_coef, device, critic_only=False):
        out = real_ppo_update(
            policy, optimizer, buf, cfg, ent_coef, device, critic_only=critic_only
        )
        frozen_now, critic_now = _snapshot_params(policy)
        update_snapshots.append((critic_only, frozen_now, critic_now))
        return out

    monkeypatch.setattr(ppo_mod, "MeleeVecEnv", DummyVecEnv)
    monkeypatch.setattr(ppo_mod, "ppo_update", spy_ppo_update)

    save_dir = tmp_path / "ppo_run"
    ppo_cfg = PPOConfig(
        num_workers=2,
        rollout_steps=8,
        seq_len=4,
        total_steps=48,  # 3 updates (16 steps each)
        num_epochs=2,
        num_minibatches=2,
        critic_warmup_updates=2,
        start_cpu_level=5,
        save_dir=str(save_dir),
        enable_mlflow=False,
        device="cpu",
    )
    latest = ppo_mod.train_ppo(
        dolphin_cfg=DolphinConfig(),
        env_cfg=EnvConfig(include_opp_ledge=False),  # should be auto-overridden to True
        model_cfg=ModelConfig(),
        ppo_cfg=ppo_cfg,
        resume_from=str(bc_ckpt),
    )
    assert latest.exists()
    assert len(captured_env_cfgs) == 1
    assert captured_env_cfgs[0].include_opp_ledge is True
    assert captured_env_cfgs[0].cpu_level == 5

    assert [flag for flag, _, _ in update_snapshots] == [True, True, False]

    # After updates 1 & 2 (warmup): actor + trunk bit-for-bit identical to BC ckpt; critic updated
    for idx in (0, 1):
        _, frozen_u, critic_u = update_snapshots[idx]
        for name, init_t in bc_frozen_init.items():
            assert torch.equal(init_t, frozen_u[name]), (
                f"Warmup update {idx + 1} modified frozen param {name}!"
            )
        assert any(
            not torch.equal(init_t, critic_u[name]) for name, init_t in bc_critic_init.items()
        )

    # After update 3 (full PPO): actor/trunk parameters DO update
    _, frozen_u3, _ = update_snapshots[2]
    assert any(
        not torch.equal(init_t, frozen_u3[name]) for name, init_t in bc_frozen_init.items()
    ), "Expected non-critic parameters to update once critic warmup finishes"

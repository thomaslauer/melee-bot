"""Unit tests for observation encoding, action space, RecurrentActorCritic, and PPO updates."""

from __future__ import annotations

from types import SimpleNamespace

import melee
import numpy as np
import torch

from melee_rl.config import ModelConfig, PPOConfig
from melee_rl.env.action_space import ACTION_DIMS, action_to_onehot, apply_action, make_action_space
from melee_rl.env.observation import continuous_obs_dim, encode_gamestate, make_observation_space
from melee_rl.model.policy import RecurrentActorCritic
from melee_rl.train.ppo import (
    CurriculumManager,
    RecurrentRolloutBuffer,
    compute_schedules,
    ppo_update,
)


def _fake_gamestate() -> SimpleNamespace:
    def _player(x: float, y: float, pct: float, stock: int, act_val: int) -> SimpleNamespace:
        return SimpleNamespace(
            position=SimpleNamespace(x=x, y=y),
            facing=True,
            speed_air_x_self=0.5,
            speed_y_self=-0.2,
            speed_x_attack=0.0,
            speed_y_attack=0.0,
            speed_ground_x_self=1.1,
            on_ground=True,
            off_stage=False,
            percent=pct,
            stock=stock,
            jumps_left=2,
            shield_strength=60.0,
            invulnerable=False,
            invulnerability_left=0,
            hitstun_frames_left=0,
            hitlag_left=0,
            action=SimpleNamespace(value=act_val),
            action_frame=5,
        )

    proj = SimpleNamespace(
        position=SimpleNamespace(x=10.0, y=5.0),
        speed=SimpleNamespace(x=2.0, y=0.0),
        owner=1,
    )
    return SimpleNamespace(
        players={1: _player(-20.0, 0.0, 35.0, 4, 14), 2: _player(25.0, 10.0, 62.0, 3, 25)},
        projectiles=[proj],
        stage=melee.Stage.FINAL_DESTINATION,
        frame=1200,
    )


def test_observation_encoding_shapes_and_bounds() -> None:
    gs = _fake_gamestate()
    obs_space = make_observation_space(max_projectiles=4)
    obs = encode_gamestate(gs, my_port=1, opp_port=2, prev_action=(3, 1, 2), max_projectiles=4)

    assert obs["continuous"].shape == (continuous_obs_dim(4),)
    assert obs["continuous"].dtype == np.float32
    assert obs["action_ids"].shape == (2,)
    assert obs["action_ids"].tolist() == [14, 25]
    assert obs_space.contains(obs)


def test_action_space_and_apply_action() -> None:
    space = make_action_space()
    assert tuple(space.nvec.tolist()) == ACTION_DIMS

    oh = action_to_onehot((5, 2, 3))
    assert oh.shape == (sum(ACTION_DIMS),)
    assert oh.sum() == 3.0

    calls = []

    class DummyController:
        def release_all(self) -> None:
            calls.append(("release_all",))

        def tilt_analog(self, btn, x, y) -> None:
            calls.append(("tilt", btn, x, y))

        def press_button(self, btn) -> None:
            calls.append(("press", btn))

        def press_shoulder(self, btn, val) -> None:
            calls.append(("shoulder", btn, val))

        def flush(self) -> None:
            calls.append(("flush",))

    apply_action(DummyController(), (1, 2, 5))  # L shield button
    assert calls[0] == ("release_all",)
    assert ("press", melee.Button.BUTTON_L) in calls
    assert ("shoulder", melee.Button.BUTTON_L, 1.0) in calls
    assert calls[-1] == ("flush",)


def test_recurrent_policy_forward_done_masking_and_bc_loss() -> None:
    cont_dim = continuous_obs_dim(4)
    model = RecurrentActorCritic(cont_dim, ACTION_DIMS, ModelConfig(hidden_dim=64))
    B, T = 3, 8
    cont = torch.randn(B, T, cont_dim)
    act_ids = torch.randint(0, 380, (B, T, 2))
    h0 = model.initial_hidden(B)
    dones = torch.zeros(B, T)
    dones[1, 4] = 1.0

    logits, values, h_next = model.forward_sequence(cont, act_ids, h0, dones=dones)
    assert len(logits) == 3
    assert [lg.shape for lg in logits] == [(B, T, 17), (B, T, 5), (B, T, 6)]
    assert values.shape == (B, T)
    assert h_next.shape == (1, B, 64)

    # Verify BC loss backpropagates cleanly
    targets = torch.stack(
        [torch.randint(0, d, (B, T)) for d in ACTION_DIMS], dim=-1
    )
    loss = model.bc_loss(cont, act_ids, targets, h0, dones)
    assert torch.isfinite(loss)
    loss.backward()


def test_ppo_update_and_curriculum() -> None:
    cont_dim = continuous_obs_dim(4)
    m_cfg = ModelConfig(hidden_dim=64)
    p_cfg = PPOConfig(
        num_workers=2,
        rollout_steps=16,
        seq_len=8,
        num_epochs=2,
        num_minibatches=2,
        curriculum_levels=[1, 3, 5],
        curriculum_window=4,
        curriculum_win_threshold=0.75,
    )
    policy = RecurrentActorCritic(cont_dim, ACTION_DIMS, m_cfg)
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    buf = RecurrentRolloutBuffer(16, 2, cont_dim, hidden_dim=64)

    # Populate synthetic rollout
    buf.continuous[:] = np.random.randn(16, 2, cont_dim).astype(np.float32)
    buf.action_ids[:] = np.random.randint(0, 200, size=(16, 2, 2))
    for i, d in enumerate(ACTION_DIMS):
        buf.actions[:, :, i] = np.random.randint(0, d, size=(16, 2))
    buf.log_probs[:] = -3.0
    buf.rewards[:] = np.random.randn(16, 2).astype(np.float32) * 0.1
    buf.dones[8, 0] = 1.0
    buf.compute_gae(np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.float32), 0.99, 0.95)

    metrics = ppo_update(policy, opt, buf, p_cfg, ent_coef=0.01, device=torch.device("cpu"))
    assert all(np.isfinite(v) for v in metrics.values())

    cur = CurriculumManager(p_cfg)
    assert cur.current_cpu_level == 1
    assert not cur.record_episode(True)
    assert not cur.record_episode(True)
    assert not cur.record_episode(False)
    assert cur.record_episode(True)  # 3/4 = 75% -> advance to Lv3
    assert cur.current_cpu_level == 3


def test_stateful_checkpoint_resume_and_schedules(tmp_path) -> None:
    cont_dim = continuous_obs_dim(4)
    m_cfg = ModelConfig(hidden_dim=32)
    p_cfg = PPOConfig(
        total_steps=1_000_000,
        learning_rate=3e-4,
        lr_end=5e-5,
        ent_coef_start=0.02,
        ent_coef_end=0.002,
        shaping_anneal_steps=500_000,
        curriculum_levels=[1, 3, 5, 7, 9],
        curriculum_window=4,
        curriculum_win_threshold=0.75,
    )
    policy = RecurrentActorCritic(cont_dim, ACTION_DIMS, m_cfg)
    opt = torch.optim.Adam(policy.parameters(), lr=p_cfg.learning_rate)

    # Take one optimizer step so Adam state buffers are populated
    cont = torch.randn(2, 4, cont_dim)
    act_ids = torch.zeros(2, 4, 2, dtype=torch.long)
    targets = torch.zeros(2, 4, 3, dtype=torch.long)
    loss = policy.bc_loss(cont, act_ids, targets)
    opt.zero_grad()
    loss.backward()
    opt.step()

    cur = CurriculumManager(p_cfg)
    for _ in range(4):
        cur.record_episode(True)
    assert cur.current_cpu_level == 3

    ckpt_file = tmp_path / "latest.pt"
    policy.save(
        str(ckpt_file),
        metadata={
            "global_step": 500_000,
            "update": 244,
            "cpu_level": cur.current_cpu_level,
            "curriculum_state": cur.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
        },
    )

    loaded_policy, meta = RecurrentActorCritic.load(str(ckpt_file))
    loaded_opt = torch.optim.Adam(loaded_policy.parameters(), lr=p_cfg.learning_rate)
    loaded_opt.load_state_dict(meta["optimizer_state_dict"])
    assert len(loaded_opt.state) == len(opt.state)

    loaded_cur = CurriculumManager(p_cfg)
    loaded_cur.load_state_dict(meta["curriculum_state"])
    assert loaded_cur.current_cpu_level == 3

    lr_now, ent_now, shaping_now = compute_schedules(meta["global_step"], p_cfg, 1.0)
    assert np.isclose(lr_now, 1.75e-4)  # exact midpoint between 3e-4 and 5e-5
    assert np.isclose(ent_now, 0.011)   # exact midpoint between 0.02 and 0.002
    assert np.isclose(shaping_now, 0.0) # fully annealed at 500k steps

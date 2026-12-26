"""Unit tests for observation encoding, action space, RecurrentActorCritic, and PPO updates."""

from __future__ import annotations

from types import SimpleNamespace

import melee
import numpy as np
import torch

from melee_rl.config import ModelConfig, PPOConfig
from melee_rl.env.action_space import ACTION_DIMS, action_to_onehot, apply_action, make_action_space
from melee_rl.env.melee_env import (
    MeleeEnv,
    _css_cpu_slider_x,
    _is_css_player_ready,
    _needs_custom_controller_toggle,
    _needs_custom_slider_grab,
)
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

    # Verify reset_schedule / schedule_start_step anneals cleanly over resumed span
    resumed_cfg = PPOConfig(
        total_steps=6_000_000,
        schedule_start_step=2_000_000,
        learning_rate=8e-5,
        lr_end=2e-5,
        ent_coef_start=0.0008,
        ent_coef_end=0.0002,
        shaping_anneal_steps=1_000_000,
    )
    lr0, ent0, sh0 = compute_schedules(2_000_000, resumed_cfg, 1.0)
    assert np.isclose(lr0, 8e-5) and np.isclose(ent0, 0.0008) and np.isclose(sh0, 0.0)
    lr_mid, ent_mid, _ = compute_schedules(4_000_000, resumed_cfg, 1.0)
    assert np.isclose(lr_mid, 5e-5) and np.isclose(ent_mid, 0.0005)


def test_autoregressive_heads_conditioning_ppo_and_checkpoint(tmp_path) -> None:
    torch.manual_seed(0)
    cont_dim = continuous_obs_dim(4)
    m_cfg = ModelConfig(
        hidden_dim=64,
        autoregressive_heads=True,
        ar_embed_dim=16,
        ar_hidden_dim=32,
    )
    policy = RecurrentActorCritic(cont_dim, ACTION_DIMS, m_cfg)
    policy.eval()

    B, T = 3, 6
    cont = torch.randn(B, T, cont_dim)
    act_ids = torch.randint(0, 380, (B, T, 2))
    h0 = policy.initial_hidden(B)
    dones = torch.zeros(B, T)

    # 1. Verify true autoregressive conditioning:
    #    - button logits invariant to main/c actions
    #    - main_stick logits depend on button
    #    - c_stick logits depend on both button and main_stick
    a_base = torch.zeros(B, T, 3, dtype=torch.long)
    a_diff_btn = a_base.clone()
    a_diff_btn[..., 2] = 3  # change button
    a_diff_main = a_base.clone()
    a_diff_main[..., 0] = 5  # change main_stick

    logits_base, _, _ = policy.forward_sequence(cont, act_ids, h0, dones, actions=a_base)
    logits_btn, _, _ = policy.forward_sequence(cont, act_ids, h0, dones, actions=a_diff_btn)
    logits_main, _, _ = policy.forward_sequence(cont, act_ids, h0, dones, actions=a_diff_main)

    assert [lg.shape for lg in logits_base] == [(B, T, 17), (B, T, 5), (B, T, 6)]
    assert torch.allclose(logits_base[2], logits_btn[2])
    assert torch.allclose(logits_base[2], logits_main[2])
    assert not torch.allclose(logits_base[0], logits_btn[0])
    assert torch.allclose(logits_base[0], logits_main[0])
    assert not torch.allclose(logits_base[1], logits_btn[1])
    assert not torch.allclose(logits_base[1], logits_main[1])

    # 2. Verify exact act() <-> evaluate_actions() log-prob match (PPO ratio == 1.0)
    sampled_actions, act_log_probs, act_vals, _ = policy.act(
        cont[:, 0], act_ids[:, 0], h0, deterministic=False
    )
    eval_log_probs, eval_ent, eval_vals = policy.evaluate_actions(
        cont[:, :1],
        act_ids[:, :1],
        sampled_actions.unsqueeze(1),
        h0,
        dones[:, :1],
    )
    assert torch.allclose(act_log_probs, eval_log_probs.squeeze(1), atol=1e-5)
    assert torch.allclose(act_vals, eval_vals.squeeze(1), atol=1e-5)
    assert torch.all(eval_ent > 0.0)

    # 3. Verify BC loss + full PPO update
    loss = policy.bc_loss(cont, act_ids, a_diff_btn, h0, dones)
    assert torch.isfinite(loss)
    loss.backward()

    p_cfg = PPOConfig(num_workers=2, rollout_steps=16, seq_len=8, num_epochs=2, num_minibatches=2)
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    buf = RecurrentRolloutBuffer(16, 2, cont_dim, hidden_dim=64)
    buf.continuous[:] = np.random.randn(16, 2, cont_dim).astype(np.float32)
    buf.action_ids[:] = np.random.randint(0, 200, size=(16, 2, 2))
    for i, d in enumerate(ACTION_DIMS):
        buf.actions[:, :, i] = np.random.randint(0, d, size=(16, 2))
    buf.log_probs[:] = -3.0
    buf.rewards[:] = np.random.randn(16, 2).astype(np.float32) * 0.1
    buf.compute_gae(np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.float32), 0.99, 0.95)
    metrics = ppo_update(policy, opt, buf, p_cfg, ent_coef=0.01, device=torch.device("cpu"))
    assert all(np.isfinite(v) for v in metrics.values())

    # 4. Save/load round-trip preserves autoregressive_heads=True and exact outputs
    ckpt_file = tmp_path / "ar_policy.pt"
    policy.save(str(ckpt_file))
    loaded, _ = RecurrentActorCritic.load(str(ckpt_file))
    loaded.eval()
    assert loaded.autoregressive_heads is True
    assert loaded.config.autoregressive_heads is True
    a1, lp1, v1, _ = policy.act(cont[:, 0], act_ids[:, 0], h0, deterministic=True)
    a2, lp2, v2, _ = loaded.act(cont[:, 0], act_ids[:, 0], h0, deterministic=True)
    assert torch.equal(a1, a2)
    assert torch.allclose(lp1, lp2)
    assert torch.allclose(v1, v2)

    # 5. Legacy checkpoint dict missing new ModelConfig fields still loads cleanly
    legacy_policy = RecurrentActorCritic(cont_dim, ACTION_DIMS, ModelConfig(hidden_dim=32))
    legacy_ckpt = tmp_path / "legacy.pt"
    torch.save(
        {
            "state_dict": legacy_policy.state_dict(),
            "continuous_dim": cont_dim,
            "action_dims": ACTION_DIMS,
            "model_config": {
                "action_vocab_size": 400,
                "action_embed_dim": 16,
                "hidden_dim": 32,
                "gru_layers": 1,
                "num_res_blocks": 2,
            },
            "metadata": {},
        },
        legacy_ckpt,
    )
    loaded_legacy, _ = RecurrentActorCritic.load(str(legacy_ckpt))
    assert loaded_legacy.autoregressive_heads is False


def test_css_player_readiness_gate() -> None:
    def _p(char, coin, status, lvl, slider=False):
        return SimpleNamespace(
            character=char,
            coin_down=coin,
            controller_status=status,
            cpu_level=lvl,
            is_holding_cpu_slider=slider,
        )

    cpu = melee.ControllerStatus.CONTROLLER_CPU
    hmn = melee.ControllerStatus.CONTROLLER_HUMAN

    # Must NOT be ready while still HUMAN or at wrong CPU level or dragging slider
    assert not _is_css_player_ready(_p(melee.Character.FOX, True, hmn, 0), melee.Character.FOX, 3)
    assert not _is_css_player_ready(_p(melee.Character.FOX, True, cpu, 1), melee.Character.FOX, 3)
    assert not _is_css_player_ready(
        _p(melee.Character.FOX, True, cpu, 3, slider=True), melee.Character.FOX, 3
    )
    assert not _is_css_player_ready(_p(melee.Character.FOX, False, cpu, 3), melee.Character.FOX, 3)
    assert _is_css_player_ready(_p(melee.Character.FOX, True, cpu, 3), melee.Character.FOX, 3)

    # Self-play (target_cpu_level=0) requires HUMAN
    assert not _is_css_player_ready(_p(melee.Character.FOX, True, cpu, 1), melee.Character.FOX, 0)
    assert _is_css_player_ready(_p(melee.Character.FOX, True, hmn, 0), melee.Character.FOX, 0)

    # Custom slider grab triggers only when changing from a non-Lv1 CPU level
    assert not _needs_custom_slider_grab(_p(melee.Character.FOX, True, cpu, 1), melee.Character.FOX, 5)
    assert _needs_custom_slider_grab(_p(melee.Character.FOX, True, cpu, 3), melee.Character.FOX, 5)
    assert not _needs_custom_slider_grab(
        _p(melee.Character.FOX, True, cpu, 3, slider=True), melee.Character.FOX, 5
    )
    assert not _needs_custom_slider_grab(_p(melee.Character.FOX, True, cpu, 5), melee.Character.FOX, 5)
    assert _css_cpu_slider_x(2, 1) < _css_cpu_slider_x(2, 3) < _css_cpu_slider_x(2, 9)

    # Custom controller toggle handles both CPU->HMN and HMN->CPU (even when Melee remembers cpu_level==9)
    assert _needs_custom_controller_toggle(_p(melee.Character.FOX, True, cpu, 9), melee.Character.FOX, 0)
    assert not _needs_custom_controller_toggle(_p(melee.Character.FOX, True, hmn, 9), melee.Character.FOX, 0)
    assert not _needs_custom_controller_toggle(
        _p(melee.Character.FOX, True, cpu, 9, slider=True), melee.Character.FOX, 0
    )
    assert _needs_custom_controller_toggle(_p(melee.Character.FOX, True, hmn, 9), melee.Character.FOX, 9)
    assert _needs_custom_controller_toggle(_p(melee.Character.FOX, True, hmn, 0), melee.Character.FOX, 9)
    assert not _needs_custom_controller_toggle(_p(melee.Character.FOX, False, hmn, 9), melee.Character.FOX, 9)
    assert not _needs_custom_controller_toggle(
        _p(melee.Character.FOX, True, hmn, 9, slider=True), melee.Character.FOX, 9
    )
    assert not _needs_custom_controller_toggle(_p(melee.Character.FOX, True, cpu, 9), melee.Character.FOX, 9)


def test_forced_recovery_bonus_is_unhackable() -> None:
    from melee_rl.config import EnvConfig

    env = MeleeEnv(env_config=EnvConfig(recovery_bonus=0.20, shaping_scale=0.0))
    env._prev_my_stocks = 4
    env._prev_opp_stocks = 4
    env._prev_my_percent = 0.0
    env._prev_opp_percent = 0.0

    def _mk_state(frame, x, y, off_stage, on_ground, pct, stock, action, hitstun=0):
        p1 = SimpleNamespace(
            position=SimpleNamespace(x=x, y=y),
            off_stage=off_stage,
            on_ground=on_ground,
            percent=pct,
            stock=stock,
            action=action,
            hitstun_frames_left=hitstun,
        )
        p2 = SimpleNamespace(
            position=SimpleNamespace(x=0.0, y=0.0),
            off_stage=False,
            on_ground=True,
            percent=0.0,
            stock=4,
            action=melee.Action.STANDING,
            hitstun_frames_left=0,
        )
        return SimpleNamespace(
            frame=frame, stage=melee.Stage.FINAL_DESTINATION, players={1: p1, 2: p2}
        )

    # 1. Voluntary jump offstage + ledge grab -> NO bonus (un-farmable)
    gs = _mk_state(100, 95.0, -5.0, True, False, 0.0, 4, melee.Action.FALLING, hitstun=0)
    assert env._compute_frame_reward(gs, gs.players[1], gs.players[2]) == 0.0
    assert not env._needs_recovery
    gs = _mk_state(105, 85.5, -2.0, True, False, 0.0, 4, melee.Action.EDGE_CATCHING, hitstun=0)
    assert env._compute_frame_reward(gs, gs.players[1], gs.players[2]) == 0.0

    # 2. Knocked offstage by opponent -> grabs ledge -> pays +0.20 ONCE
    gs = _mk_state(200, 95.0, 10.0, True, False, 15.0, 4, melee.Action.TUMBLING, hitstun=20)
    r_hit = env._compute_frame_reward(gs, gs.players[1], gs.players[2])
    assert r_hit < 0.0  # took 15% damage
    assert env._needs_recovery
    gs = _mk_state(230, 85.5, -2.0, True, False, 15.0, 4, melee.Action.EDGE_CATCHING, hitstun=0)
    assert np.isclose(env._compute_frame_reward(gs, gs.players[1], gs.players[2]), 0.20)
    assert not env._needs_recovery

    # Immediately dropping off ledge and re-grabbing does NOT pay again
    gs = _mk_state(235, 90.0, -5.0, True, False, 15.0, 4, melee.Action.FALLING, hitstun=0)
    assert env._compute_frame_reward(gs, gs.players[1], gs.players[2]) == 0.0
    gs = _mk_state(240, 85.5, -2.0, True, False, 15.0, 4, melee.Action.EDGE_CATCHING, hitstun=0)
    assert env._compute_frame_reward(gs, gs.players[1], gs.players[2]) == 0.0

    # 3. Knocked offstage and lands directly onstage (skipping ledge) -> pays +0.20
    gs = _mk_state(300, 100.0, 5.0, True, False, 30.0, 4, melee.Action.TUMBLING, hitstun=15)
    env._compute_frame_reward(gs, gs.players[1], gs.players[2])
    assert env._needs_recovery
    gs = _mk_state(340, 50.0, 0.0, False, True, 30.0, 4, melee.Action.LANDING, hitstun=0)
    assert np.isclose(env._compute_frame_reward(gs, gs.players[1], gs.players[2]), 0.20)
    assert not env._needs_recovery

    # 4. Knocked offstage and dies -> disarms with NO bonus
    gs = _mk_state(400, 105.0, -20.0, True, False, 45.0, 4, melee.Action.TUMBLING, hitstun=10)
    env._compute_frame_reward(gs, gs.players[1], gs.players[2])
    assert env._needs_recovery
    gs = _mk_state(440, 105.0, -140.0, True, False, 45.0, 3, melee.Action.DEAD_DOWN, hitstun=0)
    r_die = env._compute_frame_reward(gs, gs.players[1], gs.players[2])
    assert np.isclose(r_die, -1.0)
    assert not env._needs_recovery


def test_act_with_diagnostics_and_live_hud() -> None:
    import urllib.request

    from melee_rl.eval.live_hud import LiveHudServer, TerminalHud

    cont_dim = continuous_obs_dim(4)
    for ar in (False, True):
        model = RecurrentActorCritic(
            cont_dim, ACTION_DIMS, ModelConfig(hidden_dim=32, autoregressive_heads=ar)
        )
        model.eval()
        cont = torch.randn(1, cont_dim)
        aids = torch.zeros(1, 2, dtype=torch.long)
        h = model.initial_hidden(1)
        diag = model.act_with_diagnostics(cont, aids, h, deterministic=True)
        assert diag["actions"].shape == (1, 3)
        assert diag["values"].shape == (1,)
        assert [p.shape for p in diag["probs"]] == [(1, 17), (1, 5), (1, 6)]
        for p in diag["probs"]:
            assert torch.allclose(p.sum(dim=-1), torch.ones(1), atol=1e-5)

    # Verify TerminalHud & LiveHudServer render/publish without error
    sample_meta = {
        "type": "meta",
        "checkpoint": "runs/fox_fd_ar/latest.pt",
        "trained_step": 123456,
        "cpu_level": 5,
        "autoregressive": True,
        "deterministic": False,
    }
    sample_step = {
        "type": "step",
        "frame": 300,
        "p1_stocks": 4,
        "p2_stocks": 3,
        "p1_pct": 42.0,
        "p2_pct": 88.0,
        "p1_action": "UPSMASH",
        "p2_action": "SHIELD",
        "p1_offstage": False,
        "p2_offstage": False,
        "action": [1, 2, 5],
        "main_probs": [1.0 / 17.0] * 17,
        "c_probs": [0.2] * 5,
        "btn_probs": [0.1, 0.1, 0.1, 0.1, 0.1, 0.5],
        "value": 0.42,
        "ent_main": 2.0,
        "ent_c": 1.1,
        "ent_btn": 0.9,
        "ent_total": 4.0,
        "event": "cpu_ko",
    }
    thud = TerminalHud(refresh_hz=10.0)
    try:
        thud.publish(sample_meta)
        thud.publish({"type": "reset", "game": 1, "total_games": 1})
        thud.publish(sample_step)
    finally:
        thud.close()

    server = LiveHudServer(port=0)
    try:
        server.publish(sample_meta)
        server.publish(sample_step)
        with urllib.request.urlopen(server.url, timeout=3) as resp:
            body = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "Melee RL" in body
    finally:
        server.close()


def test_v3_upgrades_neutral_prior_opp_ledge_offstage_ent_and_cpu_gating() -> None:
    # 1. Opponent ledge distances add +2 continuous features cleanly
    gs = _fake_gamestate()
    obs_v1 = encode_gamestate(gs, 1, 2, max_projectiles=4, include_opp_ledge=False)
    obs_v3 = encode_gamestate(gs, 1, 2, max_projectiles=4, include_opp_ledge=True)
    assert obs_v1["continuous"].shape == (continuous_obs_dim(4, include_opp_ledge=False),)
    assert obs_v3["continuous"].shape == (continuous_obs_dim(4, include_opp_ledge=True),)
    assert obs_v3["continuous"].shape[0] == obs_v1["continuous"].shape[0] + 2
    assert make_observation_space(4, include_opp_ledge=True).contains(obs_v3)

    # 2. Neutral action bias puts ~45-55% initial prob on button=None and c_stick=Neutral
    cont_dim = continuous_obs_dim(4, include_opp_ledge=True)
    for ar in (False, True):
        model = RecurrentActorCritic(
            cont_dim,
            ACTION_DIMS,
            ModelConfig(hidden_dim=64, autoregressive_heads=ar, neutral_action_bias=1.5),
        )
        model.eval()
        diag = model.act_with_diagnostics(
            torch.zeros(1, cont_dim), torch.zeros(1, 2, dtype=torch.long), model.initial_hidden(1)
        )
        p_c_neutral = float(diag["probs"][1][0, 0].item())
        p_btn_none = float(diag["probs"][2][0, 0].item())
        assert 0.40 < p_btn_none < 0.55
        assert 0.45 < p_c_neutral < 0.60

    # 3. PPO update with offstage_ent_mult and target_kl runs cleanly
    p_cfg = PPOConfig(
        num_workers=2,
        rollout_steps=16,
        seq_len=8,
        num_epochs=4,
        num_minibatches=2,
        offstage_ent_mult=2.5,
        target_kl=0.02,
        curriculum_levels=[1, 3, 5, 7, 9],
        curriculum_window=4,
        curriculum_win_threshold=0.75,
        enable_self_play_after_level=9,
    )
    policy = RecurrentActorCritic(
        cont_dim,
        ACTION_DIMS,
        ModelConfig(hidden_dim=64, autoregressive_heads=True, neutral_action_bias=1.5),
    )
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    buf = RecurrentRolloutBuffer(16, 2, cont_dim, hidden_dim=64)
    buf.continuous[:] = np.random.randn(16, 2, cont_dim).astype(np.float32)
    buf.continuous[:4, :, 9] = 1.0  # mark first 4 steps offstage
    for i, d in enumerate(ACTION_DIMS):
        buf.actions[:, :, i] = np.random.randint(0, d, size=(16, 2))
    buf.log_probs[:] = -3.0
    buf.rewards[:] = np.random.randn(16, 2).astype(np.float32) * 0.1
    buf.compute_gae(np.zeros(2, np.float32), np.zeros(2, np.float32), 0.99, 0.95)
    metrics = ppo_update(policy, opt, buf, p_cfg, ent_coef=0.004, device=torch.device("cpu"))
    assert all(np.isfinite(v) for v in metrics.values())

    # 4. Self-play wins do NOT advance CPU curriculum levels; only CPU wins do
    cur = CurriculumManager(p_cfg)
    for _ in range(10):
        assert not cur.record_episode(True, is_cpu_match=False)
    assert cur.current_cpu_level == 1
    assert len(cur.win_history) == 0
    for _ in range(3):
        assert not cur.record_episode(True, is_cpu_match=True)
    assert cur.record_episode(True, is_cpu_match=True)
    assert cur.current_cpu_level == 3


def test_opponent_metric_tracker() -> None:
    from melee_rl.train.ppo import OpponentMetricTracker

    tracker = OpponentMetricTracker(window=10)
    tracker.record("cpu_lv5", True, 2.0)
    tracker.record("cpu_lv5", True, 1.0)
    tracker.record("cpu_lv7", False, -2.0)
    tracker.record("self_play", True, 1.0)

    log = tracker.to_log_dict()
    assert np.isclose(log["eval/win_rate"], 0.75)
    assert np.isclose(log["eval/avg_stock_diff"], 0.5)
    assert np.isclose(log["eval/win_rate_cpu_lv5"], 1.0)
    assert np.isclose(log["eval/stock_diff_cpu_lv5"], 1.5)
    assert np.isclose(log["eval/win_rate_cpu_lv7"], 0.0)
    assert np.isclose(log["eval/stock_diff_cpu_lv7"], -2.0)
    assert np.isclose(log["eval/win_rate_self_play"], 1.0)
    assert "eval/win_rate_cpu_lv9" not in log

    wr, sd, n = tracker.stats_for("cpu_lv5")
    assert np.isclose(wr, 1.0) and np.isclose(sd, 1.5) and n == 2

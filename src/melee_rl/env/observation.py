"""Egocentric observation encoding from `melee.GameState`."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import gymnasium as gym
import melee
import numpy as np

from melee_rl.env.action_space import ACTION_ONEHOT_DIM, action_to_onehot

# Per-player continuous features (20 floats)
PLAYER_FEAT_DIM = 20
# Relative & stage features (7 base floats, +2 when include_opp_ledge=True)
CONTEXT_FEAT_DIM = 7
OPP_LEDGE_FEAT_DIM = 2
# Per-projectile features (5 floats: rel_x, rel_y, vx, vy, is_mine)
PROJ_FEAT_DIM = 5


def continuous_obs_dim(max_projectiles: int = 4, include_opp_ledge: bool = False) -> int:
    ctx_dim = CONTEXT_FEAT_DIM + (OPP_LEDGE_FEAT_DIM if include_opp_ledge else 0)
    return (
        2 * PLAYER_FEAT_DIM
        + ctx_dim
        + max_projectiles * PROJ_FEAT_DIM
        + ACTION_ONEHOT_DIM
    )


def make_observation_space(
    max_projectiles: int = 4,
    action_vocab_size: int = 400,
    include_opp_ledge: bool = False,
) -> gym.spaces.Dict:
    cont_dim = continuous_obs_dim(max_projectiles, include_opp_ledge=include_opp_ledge)
    return gym.spaces.Dict(
        {
            "continuous": gym.spaces.Box(
                low=-10.0, high=10.0, shape=(cont_dim,), dtype=np.float32
            ),
            "action_ids": gym.spaces.Box(
                low=0, high=action_vocab_size - 1, shape=(2,), dtype=np.int64
            ),
        }
    )


def _encode_player(p: melee.PlayerState | None) -> Tuple[np.ndarray, int]:
    """Encode a single `PlayerState` into 20 normalized floats + integer action ID."""
    if p is None:
        return np.zeros(PLAYER_FEAT_DIM, dtype=np.float32), 0

    pos_x = float(getattr(p.position, "x", 0.0)) if p.position is not None else 0.0
    pos_y = float(getattr(p.position, "y", 0.0)) if p.position is not None else 0.0
    action_val = int(p.action.value) if hasattr(p.action, "value") else int(p.action or 0)
    is_dead = 1.0 if action_val <= 10 else 0.0

    feats = np.array(
        [
            np.clip(pos_x / 100.0, -3.0, 3.0),
            np.clip(pos_y / 100.0, -3.0, 3.0),
            1.0 if p.facing else -1.0,
            np.clip(float(p.speed_air_x_self) / 5.0, -5.0, 5.0),
            np.clip(float(p.speed_y_self) / 5.0, -5.0, 5.0),
            np.clip(float(p.speed_x_attack) / 5.0, -5.0, 5.0),
            np.clip(float(p.speed_y_attack) / 5.0, -5.0, 5.0),
            np.clip(float(p.speed_ground_x_self) / 5.0, -5.0, 5.0),
            1.0 if p.on_ground else 0.0,
            1.0 if p.off_stage else 0.0,
            np.clip(float(p.percent) / 100.0, 0.0, 5.0),
            float(p.stock) / 4.0,
            float(p.jumps_left) / 2.0,
            np.clip(float(p.shield_strength) / 60.0, 0.0, 1.5),
            1.0 if p.invulnerable else 0.0,
            np.clip(float(p.invulnerability_left) / 60.0, 0.0, 3.0),
            np.clip(float(p.hitstun_frames_left) / 60.0, 0.0, 3.0),
            np.clip(float(p.hitlag_left) / 20.0, 0.0, 3.0),
            np.clip(float(p.action_frame) / 60.0, 0.0, 5.0),
            is_dead,
        ],
        dtype=np.float32,
    )
    return feats, max(0, action_val)


def encode_gamestate(
    gamestate: melee.GameState | None,
    my_port: int,
    opp_port: int,
    prev_action: Sequence[int] = (0, 0, 0),
    max_projectiles: int = 4,
    action_vocab_size: int = 400,
    include_opp_ledge: bool = False,
) -> Dict[str, np.ndarray]:
    """Build canonical egocentric observation dict for `my_port` vs `opp_port`."""
    cont_dim = continuous_obs_dim(max_projectiles, include_opp_ledge=include_opp_ledge)
    if gamestate is None or not gamestate.players:
        return {
            "continuous": np.zeros(cont_dim, dtype=np.float32),
            "action_ids": np.zeros(2, dtype=np.int64),
        }

    me = gamestate.players.get(my_port)
    opp = gamestate.players.get(opp_port)
    my_feats, my_act = _encode_player(me)
    opp_feats, opp_act = _encode_player(opp)

    my_x = float(me.position.x) if (me and me.position) else 0.0
    my_y = float(me.position.y) if (me and me.position) else 0.0
    opp_x = float(opp.position.x) if (opp and opp.position) else 0.0
    opp_y = float(opp.position.y) if (opp and opp.position) else 0.0

    dx = (opp_x - my_x) / 100.0
    dy = (opp_y - my_y) / 100.0
    dist = float(np.hypot(dx, dy))

    edge_pos = float(melee.stages.EDGE_GROUND_POSITION.get(gamestate.stage, 85.5))
    dist_left_ledge = (my_x + edge_pos) / 100.0
    dist_right_ledge = (edge_pos - my_x) / 100.0
    stage_val = float(gamestate.stage.value) / 32.0 if hasattr(gamestate.stage, "value") else 0.0
    frame_norm = np.clip(float(gamestate.frame) / 28800.0, 0.0, 2.0)

    context_vals = [
        np.clip(dx, -4.0, 4.0),
        np.clip(dy, -4.0, 4.0),
        np.clip(dist, 0.0, 5.0),
        np.clip(dist_left_ledge, -3.0, 3.0),
        np.clip(dist_right_ledge, -3.0, 3.0),
        stage_val,
        frame_norm,
    ]
    if include_opp_ledge:
        opp_dist_left_ledge = (opp_x + edge_pos) / 100.0
        opp_dist_right_ledge = (edge_pos - opp_x) / 100.0
        context_vals.extend(
            [
                np.clip(opp_dist_left_ledge, -3.0, 3.0),
                np.clip(opp_dist_right_ledge, -3.0, 3.0),
            ]
        )
    context = np.array(context_vals, dtype=np.float32)

    proj_feats = np.zeros(max_projectiles * PROJ_FEAT_DIM, dtype=np.float32)
    projectiles = getattr(gamestate, "projectiles", None) or []
    for i, proj in enumerate(projectiles[:max_projectiles]):
        px = float(proj.position.x) if proj.position else 0.0
        py = float(proj.position.y) if proj.position else 0.0
        vx = float(proj.speed.x) if proj.speed else 0.0
        vy = float(proj.speed.y) if proj.speed else 0.0
        is_mine = 1.0 if getattr(proj, "owner", -1) == my_port else -1.0
        offset = i * PROJ_FEAT_DIM
        proj_feats[offset : offset + PROJ_FEAT_DIM] = [
            np.clip((px - my_x) / 100.0, -4.0, 4.0),
            np.clip((py - my_y) / 100.0, -4.0, 4.0),
            np.clip(vx / 5.0, -5.0, 5.0),
            np.clip(vy / 5.0, -5.0, 5.0),
            is_mine,
        ]

    prev_act_vec = action_to_onehot(prev_action)
    continuous = np.concatenate(
        [my_feats, opp_feats, context, proj_feats, prev_act_vec], axis=0
    ).astype(np.float32)

    action_ids = np.array(
        [
            min(my_act, action_vocab_size - 1),
            min(opp_act, action_vocab_size - 1),
        ],
        dtype=np.int64,
    )
    return {"continuous": continuous, "action_ids": action_ids}

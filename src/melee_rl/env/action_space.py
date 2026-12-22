"""Factored MultiDiscrete GameCube controller action space for Melee RL."""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import gymnasium as gym
import melee
import numpy as np

# 17 main-stick positions: neutral + 8 full-tilt (r=0.5) + 8 half-tilt (r=0.25)
# libmelee coordinates are in [0.0, 1.0] with (0.5, 0.5) as neutral.
_ANGLES_8 = [i * (math.pi / 4.0) for i in range(8)]
MAIN_STICK_POSITIONS: Tuple[Tuple[float, float], ...] = (
    (0.5, 0.5),
    *[
        (
            round(0.5 + 0.5 * math.cos(a), 4),
            round(0.5 + 0.5 * math.sin(a), 4),
        )
        for a in _ANGLES_8
    ],
    *[
        (
            round(0.5 + 0.25 * math.cos(a), 4),
            round(0.5 + 0.25 * math.sin(a), 4),
        )
        for a in _ANGLES_8
    ],
)

# 5 C-stick positions: neutral + right, up, left, down
C_STICK_POSITIONS: Tuple[Tuple[float, float], ...] = (
    (0.5, 0.5),
    (1.0, 0.5),
    (0.5, 1.0),
    (0.0, 0.5),
    (0.5, 0.0),
)

# 6 mutually exclusive primary button choices
BUTTON_CHOICES: Tuple[melee.Button | None, ...] = (
    None,
    melee.Button.BUTTON_A,
    melee.Button.BUTTON_B,
    melee.Button.BUTTON_Y,
    melee.Button.BUTTON_Z,
    melee.Button.BUTTON_L,
)

ACTION_DIMS: Tuple[int, int, int] = (
    len(MAIN_STICK_POSITIONS),
    len(C_STICK_POSITIONS),
    len(BUTTON_CHOICES),
)
ACTION_ONEHOT_DIM: int = sum(ACTION_DIMS)  # 17 + 5 + 6 = 28


def make_action_space() -> gym.spaces.MultiDiscrete:
    """Return the factored MultiDiscrete action space `[17, 5, 6]`."""
    return gym.spaces.MultiDiscrete(np.array(ACTION_DIMS, dtype=np.int64))


def action_to_onehot(action: Sequence[int]) -> np.ndarray:
    """Encode a factored action `(main_idx, c_idx, btn_idx)` into a 28-dim float32 vector."""
    vec = np.zeros(ACTION_ONEHOT_DIM, dtype=np.float32)
    m_idx = int(action[0]) % ACTION_DIMS[0]
    c_idx = int(action[1]) % ACTION_DIMS[1]
    b_idx = int(action[2]) % ACTION_DIMS[2]
    vec[m_idx] = 1.0
    vec[ACTION_DIMS[0] + c_idx] = 1.0
    vec[ACTION_DIMS[0] + ACTION_DIMS[1] + b_idx] = 1.0
    return vec


def apply_action(controller: melee.Controller, action: Sequence[int]) -> None:
    """Apply a factored `(main_idx, c_idx, btn_idx)` action to a `melee.Controller`."""
    main_idx = int(action[0])
    c_idx = int(action[1])
    btn_idx = int(action[2])

    mx, my = MAIN_STICK_POSITIONS[main_idx]
    cx, cy = C_STICK_POSITIONS[c_idx]
    chosen_btn = BUTTON_CHOICES[btn_idx]

    controller.release_all()
    controller.tilt_analog(melee.Button.BUTTON_MAIN, mx, my)
    controller.tilt_analog(melee.Button.BUTTON_C, cx, cy)

    if chosen_btn is not None:
        controller.press_button(chosen_btn)
        if chosen_btn == melee.Button.BUTTON_L:
            controller.press_shoulder(melee.Button.BUTTON_L, 1.0)
        else:
            controller.press_shoulder(melee.Button.BUTTON_L, 0.0)
    else:
        controller.press_shoulder(melee.Button.BUTTON_L, 0.0)

    controller.flush()

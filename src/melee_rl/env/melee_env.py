"""Gymnasium environment wrapping Slippi Dolphin via libmelee."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import gymnasium as gym
import melee
import numpy as np

from melee_rl.config import DolphinConfig, EnvConfig
from melee_rl.env.action_space import apply_action, make_action_space
from melee_rl.env.dolphin_launcher import create_console, start_console
from melee_rl.env.observation import encode_gamestate, make_observation_space

OpponentPolicyFn = Callable[[Dict[str, np.ndarray], bool], Sequence[int]]


def _resolve_enum(enum_cls: Any, name: str) -> Any:
    key = name.upper().replace(" ", "_")
    if hasattr(enum_cls, key):
        return getattr(enum_cls, key)
    raise ValueError(f"Unknown {enum_cls.__name__} value: {name}")


class MeleeEnv(gym.Env):
    """Super Smash Bros. Melee Gymnasium environment powered by Slippi Dolphin.

    Supports:
      - **vs-CPU** mode (`opponent_policy=None`, `cpu_level=1..9`)
      - **Self-play** mode (`opponent_policy` callable controlling Port 2)
    """

    metadata = {"render_modes": ["human", "none"]}

    def __init__(
        self,
        dolphin_config: DolphinConfig | None = None,
        env_config: EnvConfig | None = None,
        worker_id: int = 0,
        port_offset: int = 0,
        opponent_policy: OpponentPolicyFn | None = None,
    ) -> None:
        super().__init__()
        self.dolphin_config = dolphin_config or DolphinConfig()
        self.env_config = env_config or EnvConfig()
        self.worker_id = worker_id
        self.port_offset = port_offset
        self.opponent_policy = opponent_policy

        self.p1_port = 1
        self.p2_port = 2
        self.character = _resolve_enum(melee.Character, self.env_config.character)
        self.opp_character = _resolve_enum(
            melee.Character, self.env_config.opponent_character
        )
        self.stage = _resolve_enum(melee.Stage, self.env_config.stage)

        self.action_space = make_action_space()
        self.observation_space = make_observation_space(
            max_projectiles=self.env_config.max_projectiles
        )

        self.console: Optional[melee.Console] = None
        self.controller_p1: Optional[melee.Controller] = None
        self.controller_p2: Optional[melee.Controller] = None
        self.menu_helper = melee.MenuHelper()

        self._gamestate: Optional[melee.GameState] = None
        self._step_count = 0
        self._prev_action: Tuple[int, int, int] = (0, 0, 0)
        self._prev_opp_action: Tuple[int, int, int] = (0, 0, 0)
        self._prev_my_stocks = 4
        self._prev_opp_stocks = 4
        self._prev_my_percent = 0.0
        self._prev_opp_percent = 0.0
        self._prev_offstage_dist = 0.0
        self._total_dmg_dealt = 0.0
        self._total_dmg_taken = 0.0
        self._shaping_scale = self.env_config.shaping_scale

    def set_cpu_level(self, level: int) -> None:
        self.env_config.cpu_level = int(level)
        self.opponent_policy = None

    def set_opponent_policy(self, policy: OpponentPolicyFn | None) -> None:
        self.opponent_policy = policy

    def set_shaping_scale(self, scale: float) -> None:
        self._shaping_scale = float(max(0.0, scale))

    def _ensure_started(self) -> None:
        if self.console is not None:
            return
        self.console = create_console(
            self.dolphin_config,
            worker_id=self.worker_id,
            port_offset=self.port_offset,
        )
        self.controller_p1 = melee.Controller(
            console=self.console,
            port=self.p1_port,
            type=melee.ControllerType.STANDARD,
        )
        self.controller_p2 = melee.Controller(
            console=self.console,
            port=self.p2_port,
            type=melee.ControllerType.STANDARD,
        )
        start_console(
            self.console,
            self.dolphin_config,
            [self.controller_p1, self.controller_p2],
        )

    def _navigate_to_match(self, max_menu_frames: int = 4000) -> melee.GameState:
        """Step through Melee menus until IN_GAME begins with fresh stocks."""
        assert self.console is not None
        assert self.controller_p1 is not None
        assert self.controller_p2 is not None

        is_self_play = self.opponent_policy is not None
        opp_cpu_level = 0 if is_self_play else self.env_config.cpu_level

        # If we are currently mid-match (e.g. truncated episode), L+R+A+Start resets quickly
        if (
            self._gamestate is not None
            and self._gamestate.menu_state == melee.Menu.IN_GAME
            and self._gamestate.frame > 30
        ):
            self._quit_current_match()

        for _ in range(max_menu_frames):
            gs = self.console.step()
            if gs is None:
                raise RuntimeError("Slippi Dolphin closed unexpectedly during menu navigation.")
            self._gamestate = gs

            if gs.menu_state in (melee.Menu.IN_GAME, melee.Menu.SUDDEN_DEATH):
                p1 = gs.players.get(self.p1_port)
                p2 = gs.players.get(self.p2_port)
                if p1 is not None and p2 is not None and p1.stock > 0 and p2.stock > 0:
                    return gs
            else:
                # Navigate P1 (with autostart) and P2 (CPU or 2nd human for self-play)
                self.menu_helper.menu_helper_simple(
                    gs,
                    self.controller_p1,
                    self.character,
                    self.stage,
                    cpu_level=0,
                    costume=0,
                    autostart=True,
                )
                self.menu_helper.menu_helper_simple(
                    gs,
                    self.controller_p2,
                    self.opp_character,
                    self.stage,
                    cpu_level=opp_cpu_level,
                    costume=1,
                    autostart=False,
                )

        raise TimeoutError(
            f"Timed out waiting to enter IN_GAME after {max_menu_frames} menu frames."
        )

    def _quit_current_match(self) -> None:
        """Trigger pause -> L+R+A+Start to return to CSS from a truncated match."""
        assert self.console is not None and self.controller_p1 is not None
        for i in range(90):
            gs = self.console.step()
            if gs is None:
                return
            self._gamestate = gs
            if gs.menu_state != melee.Menu.IN_GAME:
                return
            self.controller_p1.release_all()
            if i < 5:
                self.controller_p1.press_button(melee.Button.BUTTON_START)
            elif 15 <= i < 30:
                for btn in (
                    melee.Button.BUTTON_L,
                    melee.Button.BUTTON_R,
                    melee.Button.BUTTON_A,
                    melee.Button.BUTTON_START,
                ):
                    self.controller_p1.press_button(btn)
            self.controller_p1.flush()

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        super().reset(seed=seed)
        if options:
            if "cpu_level" in options:
                self.set_cpu_level(int(options["cpu_level"]))
            if "opponent_policy" in options:
                self.set_opponent_policy(options["opponent_policy"])
            if "shaping_scale" in options:
                self.set_shaping_scale(float(options["shaping_scale"]))

        self._ensure_started()
        gs = self._navigate_to_match()

        p1 = gs.players[self.p1_port]
        p2 = gs.players[self.p2_port]
        self._step_count = 0
        self._prev_action = (0, 0, 0)
        self._prev_opp_action = (0, 0, 0)
        self._prev_my_stocks = int(p1.stock)
        self._prev_opp_stocks = int(p2.stock)
        self._prev_my_percent = float(p1.percent)
        self._prev_opp_percent = float(p2.percent)
        self._prev_offstage_dist = self._ledge_distance(gs, p1)
        self._total_dmg_dealt = 0.0
        self._total_dmg_taken = 0.0

        obs = encode_gamestate(
            gs,
            my_port=self.p1_port,
            opp_port=self.p2_port,
            prev_action=self._prev_action,
            max_projectiles=self.env_config.max_projectiles,
        )
        return obs, {"frame": gs.frame, "cpu_level": self.env_config.cpu_level}

    @staticmethod
    def _ledge_distance(gs: melee.GameState, player: melee.PlayerState) -> float:
        edge = float(melee.stages.EDGE_GROUND_POSITION.get(gs.stage, 85.5))
        px = float(player.position.x) if player.position else 0.0
        py = float(player.position.y) if player.position else 0.0
        nearest_edge_x = edge if px >= 0 else -edge
        return float(np.hypot(px - nearest_edge_x, py))

    def step(
        self, action: Sequence[int]
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        assert self.console is not None
        assert self.controller_p1 is not None
        assert self.controller_p2 is not None

        act_tuple = (int(action[0]), int(action[1]), int(action[2]))
        self._prev_action = act_tuple
        self._step_count += 1

        total_reward = 0.0
        terminated = False
        truncated = False
        info: Dict[str, Any] = {}

        # Optional self-play opponent action computed once per decision step
        opp_act: Optional[Tuple[int, int, int]] = None
        if self.opponent_policy is not None and self._gamestate is not None:
            opp_obs = encode_gamestate(
                self._gamestate,
                my_port=self.p2_port,
                opp_port=self.p1_port,
                prev_action=self._prev_opp_action,
                max_projectiles=self.env_config.max_projectiles,
            )
            raw_opp = self.opponent_policy(opp_obs, self._step_count == 1)
            opp_act = (int(raw_opp[0]), int(raw_opp[1]), int(raw_opp[2]))
            self._prev_opp_action = opp_act

        for _ in range(self.env_config.frame_skip):
            apply_action(self.controller_p1, act_tuple)
            if opp_act is not None:
                apply_action(self.controller_p2, opp_act)

            gs = self.console.step()
            if gs is None:
                raise RuntimeError("Slippi Dolphin terminated unexpectedly during step().")
            self._gamestate = gs

            if gs.menu_state not in (melee.Menu.IN_GAME, melee.Menu.SUDDEN_DEATH):
                terminated = True
                break

            p1 = gs.players.get(self.p1_port)
            p2 = gs.players.get(self.p2_port)
            if p1 is None or p2 is None:
                terminated = True
                break

            r_frame = self._compute_frame_reward(gs, p1, p2)
            total_reward += r_frame

            if p1.stock == 0 or p2.stock == 0:
                terminated = True
                break

        if not terminated and self._step_count >= self.env_config.max_episode_steps:
            truncated = True

        # Terminal win/loss bonus and episode summary info
        if terminated or truncated:
            won = self._prev_my_stocks > self._prev_opp_stocks
            lost = self._prev_opp_stocks > self._prev_my_stocks
            if won:
                total_reward += self.env_config.win_bonus
            elif lost:
                total_reward -= self.env_config.win_bonus

            info["episode"] = {
                "won": bool(won),
                "draw": not won and not lost,
                "stocks_a": self._prev_my_stocks,
                "stocks_b": self._prev_opp_stocks,
                "stock_diff": self._prev_my_stocks - self._prev_opp_stocks,
                "damage_a": self._total_dmg_taken,
                "damage_b": self._total_dmg_dealt,
                "steps": self._step_count,
                "frames": self._gamestate.frame if self._gamestate else 0,
            }

        obs = encode_gamestate(
            self._gamestate,
            my_port=self.p1_port,
            opp_port=self.p2_port,
            prev_action=self._prev_action,
            max_projectiles=self.env_config.max_projectiles,
        )
        return obs, float(total_reward), terminated, truncated, info

    def _compute_frame_reward(
        self, gs: melee.GameState, p1: melee.PlayerState, p2: melee.PlayerState
    ) -> float:
        cfg = self.env_config
        reward = 0.0

        my_stocks = int(p1.stock)
        opp_stocks = int(p2.stock)
        my_pct = float(p1.percent)
        opp_pct = float(p2.percent)

        # Stock deltas (core zero-sum signal)
        if opp_stocks < self._prev_opp_stocks:
            reward += cfg.stock_reward * (self._prev_opp_stocks - opp_stocks)
        if my_stocks < self._prev_my_stocks:
            reward -= cfg.stock_reward * (self._prev_my_stocks - my_stocks)

        # Damage deltas (only positive increases, ignoring respawn reset to 0%)
        dmg_dealt = max(0.0, opp_pct - self._prev_opp_percent)
        dmg_taken = max(0.0, my_pct - self._prev_my_percent)
        self._total_dmg_dealt += dmg_dealt
        self._total_dmg_taken += dmg_taken
        reward += cfg.damage_reward_scale * (dmg_dealt - dmg_taken)

        # Annealed shaping (off-stage recovery + anti-stall engagement)
        ledge_dist = self._ledge_distance(gs, p1)
        if self._shaping_scale > 0.0:
            if p1.off_stage and my_stocks == self._prev_my_stocks:
                progress = self._prev_offstage_dist - ledge_dist
                reward += self._shaping_scale * cfg.recovery_shaping * np.clip(progress, -2.0, 2.0)

            p1x = float(p1.position.x) if p1.position else 0.0
            p2x = float(p2.position.x) if p2.position else 0.0
            if abs(p1x - p2x) > cfg.engagement_distance:
                reward -= self._shaping_scale * cfg.engagement_penalty

        self._prev_my_stocks = my_stocks
        self._prev_opp_stocks = opp_stocks
        self._prev_my_percent = my_pct
        self._prev_opp_percent = opp_pct
        self._prev_offstage_dist = ledge_dist
        return float(reward)

    def close(self) -> None:
        if self.console is not None:
            try:
                self.console.stop()
            except Exception:
                pass
            self.console = None
            self.controller_p1 = None
            self.controller_p2 = None

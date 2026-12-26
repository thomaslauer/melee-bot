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


def _is_css_player_ready(
    player: melee.PlayerState | None,
    target_character: melee.Character,
    target_cpu_level: int,
) -> bool:
    """Return True iff `player` on CSS has the right character, coin, controller type, and CPU level."""
    if player is None:
        return False
    if player.character != target_character or not bool(player.coin_down):
        return False
    if target_cpu_level > 0:
        return (
            player.controller_status == melee.ControllerStatus.CONTROLLER_CPU
            and int(player.cpu_level) == int(target_cpu_level)
            and not bool(player.is_holding_cpu_slider)
        )
    return player.controller_status == melee.ControllerStatus.CONTROLLER_HUMAN


def _css_cpu_slider_x(port: int, current_cpu_level: int) -> float:
    """Return the Melee CSS x-coordinate of the CPU level slider knob for `port` and level 1..9."""
    clamped = max(1, min(9, int(current_cpu_level)))
    return -30.9 + (15.4 * (port - 1)) + (1.20 * (clamped - 1))


def _grab_css_cpu_slider(
    gs: melee.GameState,
    controller: melee.Controller,
    player: melee.PlayerState,
) -> None:
    """Move cursor to the CPU slider knob's *current* level position and tap A to pick it up.

    Works around `libmelee.MenuHelper.choose_character` hardcoding the Lv1 slider x-position,
    which misses the knob when changing CPU levels in-session (e.g., Lv3 -> Lv5 -> Lv7 -> Lv9).
    """
    target_y = -15.12
    target_x = _css_cpu_slider_x(controller.port, int(player.cpu_level))
    wiggleroom = 0.8
    cx, cy = float(player.cursor.x), float(player.cursor.y)
    controller.release_button(melee.Button.BUTTON_A)
    if cy < target_y - wiggleroom:
        controller.tilt_analog(melee.Button.BUTTON_MAIN, 0.5, 0.8)
    elif cy > target_y + wiggleroom:
        controller.tilt_analog(melee.Button.BUTTON_MAIN, 0.5, 0.2)
    elif cx < target_x - wiggleroom:
        controller.tilt_analog(melee.Button.BUTTON_MAIN, 0.8, 0.5)
    elif cx > target_x + wiggleroom:
        controller.tilt_analog(melee.Button.BUTTON_MAIN, 0.2, 0.5)
    elif gs.frame % 2 == 0:
        controller.tilt_analog(melee.Button.BUTTON_MAIN, 0.5, 0.5)
        controller.press_button(melee.Button.BUTTON_A)
    else:
        controller.release_all()


def _needs_custom_slider_grab(
    player: melee.PlayerState | None,
    target_character: melee.Character,
    target_cpu_level: int,
) -> bool:
    """True when a CPU slot needs its slider grabbed from a non-Lv1 knob position."""
    if player is None or target_cpu_level <= 0:
        return False
    return (
        player.character == target_character
        and player.controller_status == melee.ControllerStatus.CONTROLLER_CPU
        and not bool(player.is_holding_cpu_slider)
        and int(player.cpu_level) != int(target_cpu_level)
        and int(player.cpu_level) > 1
    )


def _needs_custom_controller_toggle(
    player: melee.PlayerState | None,
    target_character: melee.Character,
    target_cpu_level: int,
) -> bool:
    """True when P2's HMN/CPU toggle must be clicked directly on CSS.

    `libmelee.MenuHelper.choose_character` skips the CPU-mode toggle block whenever
    `player.cpu_level == target_cpu_level` (even if `controller_status` is still
    `CONTROLLER_HUMAN` after a self-play match, since Melee remembers the port's
    previous CPU slider value). It also never handles switching `CPU -> HUMAN`.
    """
    if player is None or bool(player.is_holding_cpu_slider):
        return False
    if target_cpu_level <= 0:
        return player.controller_status != melee.ControllerStatus.CONTROLLER_HUMAN
    return (
        player.character == target_character
        and bool(player.coin_down)
        and player.controller_status != melee.ControllerStatus.CONTROLLER_CPU
    )


def _click_css_controller_toggle(
    gs: melee.GameState,
    controller: melee.Controller,
    player: melee.PlayerState,
) -> None:
    """Move cursor to the port's HMN/CPU toggle banner and tap A (CPU <-> HMN switching)."""
    target_y = -2.2
    target_x = -32.2 + (15.82 * (controller.port - 1))
    wiggleroom = 1.0
    cx, cy = float(player.cursor.x), float(player.cursor.y)
    controller.release_button(melee.Button.BUTTON_A)
    controller.release_button(melee.Button.BUTTON_B)
    if cy < target_y - wiggleroom:
        controller.tilt_analog(melee.Button.BUTTON_MAIN, 0.5, 1.0)
    elif cy > target_y + wiggleroom:
        controller.tilt_analog(melee.Button.BUTTON_MAIN, 0.5, 0.0)
    elif cx < target_x - wiggleroom:
        controller.tilt_analog(melee.Button.BUTTON_MAIN, 1.0, 0.5)
    elif cx > target_x + wiggleroom:
        controller.tilt_analog(melee.Button.BUTTON_MAIN, 0.0, 0.5)
    elif gs.frame % 2 == 0:
        controller.tilt_analog(melee.Button.BUTTON_MAIN, 0.5, 0.5)
        controller.press_button(melee.Button.BUTTON_A)
    else:
        controller.release_all()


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
            max_projectiles=self.env_config.max_projectiles,
            include_opp_ledge=self.env_config.include_opp_ledge,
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
        self._needs_recovery = False
        self._last_hit_frame = -10_000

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

        # Clear any held buttons/sticks left over from the previous match (e.g. P2 holding B).
        self.controller_p1.release_all()
        self.controller_p2.release_all()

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
                # Gate P1 autostart on CSS until P2 has finished selecting character,
                # switching HMN/CPU, and setting the exact requested CPU level.
                p2_css = gs.players.get(self.p2_port)
                p2_ready = _is_css_player_ready(p2_css, self.opp_character, opp_cpu_level)
                p1_autostart = (gs.menu_state != melee.Menu.CHARACTER_SELECT) or p2_ready

                self.menu_helper.menu_helper_simple(
                    gs,
                    self.controller_p1,
                    self.character,
                    self.stage,
                    cpu_level=0,
                    costume=0,
                    autostart=p1_autostart,
                )
                if (
                    gs.menu_state == melee.Menu.CHARACTER_SELECT
                    and is_self_play
                    and p2_css is not None
                    and bool(p2_css.is_holding_cpu_slider)
                ):
                    if gs.frame % 2 == 0:
                        self.controller_p2.press_button(melee.Button.BUTTON_A)
                    else:
                        self.controller_p2.release_all()
                elif (
                    gs.menu_state == melee.Menu.CHARACTER_SELECT
                    and _needs_custom_controller_toggle(p2_css, self.opp_character, opp_cpu_level)
                ):
                    assert p2_css is not None
                    _click_css_controller_toggle(gs, self.controller_p2, p2_css)
                elif (
                    gs.menu_state == melee.Menu.CHARACTER_SELECT
                    and _needs_custom_slider_grab(p2_css, self.opp_character, opp_cpu_level)
                ):
                    assert p2_css is not None
                    _grab_css_cpu_slider(gs, self.controller_p2, p2_css)
                else:
                    self.menu_helper.menu_helper_simple(
                        gs,
                        self.controller_p2,
                        self.opp_character,
                        self.stage,
                        cpu_level=opp_cpu_level,
                        costume=1,
                        autostart=False,
                    )

        gs = self._gamestate
        p2_dbg = gs.players.get(self.p2_port) if gs is not None else None
        dbg = (
            f"menu={getattr(gs, 'menu_state', None)}, "
            f"ready={getattr(gs, 'ready_to_start', None)}, "
            f"is_self_play={is_self_play}, target_cpu={opp_cpu_level}, "
            f"p2=(char={getattr(p2_dbg, 'character', None)}, "
            f"status={getattr(p2_dbg, 'controller_status', None)}, "
            f"cpu_lv={getattr(p2_dbg, 'cpu_level', None)}, "
            f"coin={getattr(p2_dbg, 'coin_down', None)}, "
            f"slider={getattr(p2_dbg, 'is_holding_cpu_slider', None)}, "
            f"cursor=({getattr(getattr(p2_dbg, 'cursor', None), 'x', None)}, "
            f"{getattr(getattr(p2_dbg, 'cursor', None), 'y', None)}))"
        )
        raise TimeoutError(
            f"Timed out waiting to enter IN_GAME after {max_menu_frames} menu frames ({dbg})."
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
        self._needs_recovery = False
        self._last_hit_frame = -10_000
        self._episode_opponent = (
            "self_play"
            if self.opponent_policy is not None
            else f"cpu_lv{int(self.env_config.cpu_level)}"
        )

        obs = encode_gamestate(
            gs,
            my_port=self.p1_port,
            opp_port=self.p2_port,
            prev_action=self._prev_action,
            max_projectiles=self.env_config.max_projectiles,
            include_opp_ledge=self.env_config.include_opp_ledge,
        )
        return obs, {
            "frame": gs.frame,
            "cpu_level": self.env_config.cpu_level,
            "opponent": self._episode_opponent,
        }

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
            opp_include_ledge = getattr(
                self.opponent_policy, "include_opp_ledge", self.env_config.include_opp_ledge
            )
            opp_obs = encode_gamestate(
                self._gamestate,
                my_port=self.p2_port,
                opp_port=self.p1_port,
                prev_action=self._prev_opp_action,
                max_projectiles=self.env_config.max_projectiles,
                include_opp_ledge=bool(opp_include_ledge),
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
                "opponent": getattr(self, "_episode_opponent", f"cpu_lv{int(self.env_config.cpu_level)}"),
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
            include_opp_ledge=self.env_config.include_opp_ledge,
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
        if dmg_taken > 0.0:
            self._last_hit_frame = int(gs.frame)

        # Persistent, un-hackable forced-recovery bonus:
        # arms only when knocked offstage by the opponent, pays once on ledge-grab or onstage landing.
        action_val = int(p1.action.value) if hasattr(p1.action, "value") else int(p1.action or 0)
        is_dead_or_halo = action_val <= 10 or p1.action in (
            melee.Action.ON_HALO_DESCENT,
            melee.Action.ON_HALO_WAIT,
        )
        if my_stocks < self._prev_my_stocks or is_dead_or_halo:
            self._needs_recovery = False
            self._last_hit_frame = -10_000
        elif cfg.recovery_bonus > 0.0:
            is_on_ledge = p1.action in (
                melee.Action.EDGE_CATCHING,
                melee.Action.EDGE_HANGING,
            )
            is_safe_onstage = (not bool(p1.off_stage)) and bool(p1.on_ground)
            if self._needs_recovery:
                if is_on_ledge or is_safe_onstage:
                    reward += cfg.recovery_bonus
                    self._needs_recovery = False
                    self._last_hit_frame = -10_000
            else:
                was_hit_recently = (int(gs.frame) - self._last_hit_frame) <= 60
                in_knockback = (
                    p1.hitstun_frames_left > 0
                    or p1.action == melee.Action.TUMBLING
                    or (was_hit_recently and not bool(p1.on_ground))
                )
                if bool(p1.off_stage) and (not is_on_ledge) and in_knockback:
                    self._needs_recovery = True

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

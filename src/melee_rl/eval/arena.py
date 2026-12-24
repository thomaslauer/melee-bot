"""Parallel Slippi evaluation arena for CPU anchor calibration and agent Elo testing."""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import asdict
from typing import Dict, List, Mapping, Optional, Tuple

import melee
import torch
from rich.console import Console as RichConsole
from rich.table import Table

from melee_rl.config import DolphinConfig, EnvConfig
from melee_rl.env.dolphin_launcher import create_console, start_console
from melee_rl.env.melee_env import (
    MeleeEnv,
    _grab_css_cpu_slider,
    _is_css_player_ready,
    _needs_custom_slider_grab,
    _resolve_enum,
)
from melee_rl.env.observation import continuous_obs_dim
from melee_rl.eval.elo import (
    MatchLedger,
    MatchRecord,
    bootstrap_elo_ci,
    summarize_player_stats,
)
from melee_rl.model.policy import RecurrentActorCritic


def _run_cpu_vs_cpu_batch(
    args: Tuple[int, dict, dict, List[Tuple[int, int]], int]
) -> List[MatchRecord]:
    """Worker function: runs a list of `(cpu_lvl_a, cpu_lvl_b)` matches in one Dolphin."""
    worker_id, dolphin_dict, env_dict, pairs, port_offset = args
    d_cfg = DolphinConfig(**dolphin_dict)
    e_cfg = EnvConfig(**env_dict)
    char = _resolve_enum(melee.Character, e_cfg.character)
    stage = _resolve_enum(melee.Stage, e_cfg.stage)

    console = create_console(d_cfg, worker_id=worker_id, port_offset=port_offset)
    ctrl_p1 = melee.Controller(console=console, port=1, type=melee.ControllerType.STANDARD)
    ctrl_p2 = melee.Controller(console=console, port=2, type=melee.ControllerType.STANDARD)
    menu_helper = melee.MenuHelper()
    records: List[MatchRecord] = []

    try:
        start_console(console, d_cfg, [ctrl_p1, ctrl_p2])
        for lvl_a, lvl_b in pairs:
            # Navigate menus for CPU lvl_a vs CPU lvl_b
            in_game = False
            for _ in range(4000):
                gs = console.step()
                if gs is None:
                    raise RuntimeError("Dolphin closed during CPU-vs-CPU menu.")
                if gs.menu_state == melee.Menu.IN_GAME:
                    p1 = gs.players.get(1)
                    p2 = gs.players.get(2)
                    if p1 and p2 and p1.stock > 0 and p2.stock > 0:
                        in_game = True
                        break
                else:
                    p1_css = gs.players.get(1)
                    p2_css = gs.players.get(2)
                    both_ready = (
                        _is_css_player_ready(p1_css, char, lvl_a)
                        and _is_css_player_ready(p2_css, char, lvl_b)
                    )
                    p1_autostart = (gs.menu_state != melee.Menu.CHARACTER_SELECT) or both_ready
                    if (
                        gs.menu_state == melee.Menu.CHARACTER_SELECT
                        and _needs_custom_slider_grab(p1_css, char, lvl_a)
                    ):
                        assert p1_css is not None
                        _grab_css_cpu_slider(gs, ctrl_p1, p1_css)
                    else:
                        menu_helper.menu_helper_simple(
                            gs, ctrl_p1, char, stage, cpu_level=lvl_a, costume=0, autostart=p1_autostart
                        )
                    if (
                        gs.menu_state == melee.Menu.CHARACTER_SELECT
                        and _needs_custom_slider_grab(p2_css, char, lvl_b)
                    ):
                        assert p2_css is not None
                        _grab_css_cpu_slider(gs, ctrl_p2, p2_css)
                    else:
                        menu_helper.menu_helper_simple(
                            gs, ctrl_p2, char, stage, cpu_level=lvl_b, costume=1, autostart=False
                        )
            if not in_game:
                continue

            # Step match to completion (max 8 min = 28800 frames)
            s1, s2 = 4, 4
            dmg1, dmg2 = 0.0, 0.0
            prev_p1, prev_p2 = 0.0, 0.0
            frames = 0
            for _ in range(28800):
                gs = console.step()
                if gs is None or gs.menu_state not in (
                    melee.Menu.IN_GAME,
                    melee.Menu.SUDDEN_DEATH,
                ):
                    break
                p1 = gs.players.get(1)
                p2 = gs.players.get(2)
                if not p1 or not p2:
                    break
                s1, s2 = int(p1.stock), int(p2.stock)
                dmg1 += max(0.0, float(p1.percent) - prev_p1)
                dmg2 += max(0.0, float(p2.percent) - prev_p2)
                prev_p1, prev_p2 = float(p1.percent), float(p2.percent)
                frames = int(gs.frame)
                if s1 == 0 or s2 == 0:
                    break

            name_a, name_b = f"cpu:{lvl_a}", f"cpu:{lvl_b}"
            if s1 > s2:
                winner = name_a
            elif s2 > s1:
                winner = name_b
            else:
                winner = "DRAW"
            records.append(
                MatchRecord(
                    player_a=name_a,
                    player_b=name_b,
                    winner=winner,
                    stocks_a=s1,
                    stocks_b=s2,
                    damage_a=dmg1,
                    damage_b=dmg2,
                    frames=frames,
                    stage=e_cfg.stage,
                )
            )
    finally:
        try:
            console.stop()
        except Exception:
            pass

    return records


def _nondaemon_worker_entry(idx: int, fn, task, q) -> None:
    try:
        q.put((idx, "ok", fn(task)))
    except Exception as exc:
        q.put((idx, "err", f"{type(exc).__name__}: {exc}"))


def _run_parallel_nondaemon(fn, tasks: list) -> list:
    """Run `fn(task)` across non-daemonic spawned processes (required since libmelee spawns Dolphin)."""
    if len(tasks) == 1:
        return [fn(tasks[0])]

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()

    procs = []
    for idx, task in enumerate(tasks):
        p = ctx.Process(target=_nondaemon_worker_entry, args=(idx, fn, task, queue), daemon=False)
        p.start()
        procs.append(p)

    results = [None] * len(tasks)
    errors = []
    for _ in range(len(tasks)):
        idx, status, payload = queue.get()
        if status == "ok":
            results[idx] = payload
        else:
            errors.append(f"Worker {idx}: {payload}")

    for p in procs:
        p.join(timeout=5.0)
        if p.is_alive():
            p.terminate()

    if errors:
        raise RuntimeError("Parallel arena worker failed: " + "; ".join(errors))
    return results


def calibrate_cpu_anchors(
    levels: List[int],
    games_per_pair: int,
    dolphin_cfg: DolphinConfig,
    env_cfg: EnvConfig,
    num_workers: int = 4,
    port_offset: int = 100,
) -> List[MatchRecord]:
    """Run round-robin matches across adjacent CPU levels to calibrate anchor Elo."""
    all_pairs: List[Tuple[int, int]] = []
    sorted_lvls = sorted(levels)
    for i in range(len(sorted_lvls)):
        for j in range(i + 1, min(i + 3, len(sorted_lvls))):
            for g in range(games_per_pair):
                # Alternate port 1 / port 2 to eliminate port-priority bias
                if g % 2 == 0:
                    all_pairs.append((sorted_lvls[i], sorted_lvls[j]))
                else:
                    all_pairs.append((sorted_lvls[j], sorted_lvls[i]))

    num_workers = max(1, min(num_workers, len(all_pairs)))
    shards: List[List[Tuple[int, int]]] = [[] for _ in range(num_workers)]
    for idx, pair in enumerate(all_pairs):
        shards[idx % num_workers].append(pair)

    tasks = [
        (i, asdict(dolphin_cfg), asdict(env_cfg), shards[i], port_offset)
        for i in range(num_workers)
    ]
    results = _run_parallel_nondaemon(_run_cpu_vs_cpu_batch, tasks)
    return [r for batch in results for r in batch]


def _run_agent_eval_batch(
    args: Tuple[int, str, str, List[int], dict, dict, bool, int]
) -> List[MatchRecord]:
    """Worker function: evaluates a policy checkpoint against a list of CPU levels."""
    worker_id, ckpt_path, agent_name, cpu_levels, dolphin_dict, env_dict, deterministic, port_offset = args
    torch.set_num_threads(1)
    policy, _ = RecurrentActorCritic.load(ckpt_path, device="cpu")
    policy.eval()

    d_cfg = DolphinConfig(**dolphin_dict)
    e_cfg = EnvConfig(**env_dict)
    e_cfg.include_opp_ledge = (
        policy.continuous_dim
        == continuous_obs_dim(e_cfg.max_projectiles, include_opp_ledge=True)
    )
    env = MeleeEnv(
        dolphin_config=d_cfg,
        env_config=e_cfg,
        worker_id=worker_id,
        port_offset=port_offset,
    )
    records: List[MatchRecord] = []
    try:
        for lvl in cpu_levels:
            obs, _ = env.reset(options={"cpu_level": lvl, "shaping_scale": 0.0})
            hidden = policy.initial_hidden(1, device="cpu")
            done = False
            ep_info: Optional[dict] = None

            while not done:
                cont = torch.from_numpy(obs["continuous"]).unsqueeze(0)
                act_ids = torch.from_numpy(obs["action_ids"]).unsqueeze(0)
                actions, _, _, hidden = policy.act(
                    cont, act_ids, hidden, deterministic=deterministic
                )
                obs, _, terminated, truncated, info = env.step(actions[0].tolist())
                done = terminated or truncated
                if done:
                    ep_info = info.get("episode")

            if ep_info is not None:
                opp_name = f"cpu:{lvl}"
                if ep_info["won"]:
                    winner = agent_name
                elif ep_info["draw"]:
                    winner = "DRAW"
                else:
                    winner = opp_name
                records.append(
                    MatchRecord(
                        player_a=agent_name,
                        player_b=opp_name,
                        winner=winner,
                        stocks_a=int(ep_info["stocks_a"]),
                        stocks_b=int(ep_info["stocks_b"]),
                        damage_a=float(ep_info["damage_a"]),
                        damage_b=float(ep_info["damage_b"]),
                        frames=int(ep_info["frames"]),
                        stage=e_cfg.stage,
                    )
                )
    finally:
        env.close()

    return records


def evaluate_checkpoint_vs_cpus(
    checkpoint_path: str,
    agent_name: str,
    cpu_levels: List[int],
    games_per_level: int,
    dolphin_cfg: DolphinConfig,
    env_cfg: EnvConfig,
    num_workers: int = 4,
    deterministic: bool = False,
    port_offset: int = 200,
) -> List[MatchRecord]:
    """Evaluate an agent checkpoint in parallel against specified CPU levels."""
    schedule = [lvl for lvl in cpu_levels for _ in range(games_per_level)]
    num_workers = max(1, min(num_workers, len(schedule)))
    if dolphin_cfg.render:
        num_workers = 1

    shards: List[List[int]] = [[] for _ in range(num_workers)]
    for idx, lvl in enumerate(schedule):
        shards[idx % num_workers].append(lvl)

    tasks = [
        (
            i,
            checkpoint_path,
            agent_name,
            shards[i],
            asdict(dolphin_cfg),
            asdict(env_cfg),
            deterministic,
            port_offset,
        )
        for i in range(num_workers)
    ]
    results = _run_parallel_nondaemon(_run_agent_eval_batch, tasks)
    return [r for batch in results for r in batch]


def print_leaderboard(
    matches: List[MatchRecord],
    fixed_anchors: Mapping[str, float],
    n_boot: int = 500,
) -> Dict[str, Tuple[float, float, float]]:
    """Compute anchored Bradley-Terry ratings + 95% CIs and print a Rich table."""
    ratings = bootstrap_elo_ci(matches, fixed_anchors=fixed_anchors, n_boot=n_boot)
    stats = summarize_player_stats(matches)

    table = Table(title="Melee RL Elo Leaderboard (Anchored Bradley-Terry MLE)")
    table.add_column("Player", style="cyan", no_wrap=True)
    table.add_column("Elo", justify="right", style="bold green")
    table.add_column("95% CI", justify="right")
    table.add_column("Games", justify="right")
    table.add_column("Win Rate", justify="right")
    table.add_column("Avg Stock Diff", justify="right")
    table.add_column("Role", justify="center")

    for player, (elo, lo, hi) in sorted(ratings.items(), key=lambda kv: kv[1][0], reverse=True):
        st = stats.get(player, {"games": 0, "win_rate": 0.0, "avg_stock_diff": 0.0})
        role = "Anchor" if player in fixed_anchors else "Agent"
        ci_str = "fixed" if player in fixed_anchors else f"[{lo:.0f}, {hi:.0f}]"
        table.add_row(
            player,
            f"{elo:.1f}",
            ci_str,
            f"{int(st['games'])}",
            f"{st['win_rate']:.1%}",
            f"{st['avg_stock_diff']:+.2f}",
            role,
        )

    RichConsole().print(table)
    return ratings


def record_and_report(
    ledger_path: str,
    new_matches: List[MatchRecord],
    fixed_anchors: Mapping[str, float],
    n_boot: int = 500,
) -> Dict[str, Tuple[float, float, float]]:
    ledger = MatchLedger(ledger_path)
    if new_matches:
        ledger.append_many(new_matches)
    all_matches = ledger.load()
    return print_leaderboard(all_matches, fixed_anchors=fixed_anchors, n_boot=n_boot)

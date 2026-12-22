"""Calibrate Melee built-in CPU bot anchor Elo ratings via round-robin Bradley-Terry MLE."""

from __future__ import annotations

import typer

from melee_rl.config import DolphinConfig, EnvConfig, EvalConfig
from melee_rl.eval.arena import calibrate_cpu_anchors, print_leaderboard
from melee_rl.eval.elo import MatchLedger, fit_bradley_terry, save_anchors

app = typer.Typer(add_completion=False)


@app.command()
def main(
    levels: str = typer.Option("1,3,5,7,9", help="Comma-separated CPU levels to calibrate."),
    games_per_pair: int = typer.Option(20, help="Games played per adjacent CPU pair."),
    workers: int = typer.Option(4, help="Parallel Slippi Dolphin workers."),
    anchor_level: int = typer.Option(1, help="CPU level pinned to anchor_elo."),
    anchor_elo: float = typer.Option(800.0, help="Elo rating assigned to anchor_level."),
    character: str = typer.Option("FOX", help="Character used by both CPUs."),
    stage: str = typer.Option("FINAL_DESTINATION", help="Stage name."),
    out: str = typer.Option(EvalConfig().anchors_path, help="Output JSON path for anchors."),
    ledger: str = typer.Option("data/bot_calibration_ledger.jsonl", help="Match ledger JSONL."),
) -> None:
    lvl_list = [int(x.strip()) for x in levels.split(",") if x.strip()]
    d_cfg = DolphinConfig(render=False, emulation_speed=0.0, save_replays=False)
    e_cfg = EnvConfig(character=character, opponent_character=character, stage=stage)

    print(f"Running CPU anchor calibration for levels {lvl_list} ({games_per_pair} games/pair, {workers} workers)...")
    matches = calibrate_cpu_anchors(
        levels=lvl_list,
        games_per_pair=games_per_pair,
        dolphin_cfg=d_cfg,
        env_cfg=e_cfg,
        num_workers=workers,
    )
    MatchLedger(ledger).append_many(matches)

    fixed = {f"cpu:{anchor_level}": anchor_elo}
    anchors = fit_bradley_terry(matches, fixed_anchors=fixed)
    save_anchors(out, anchors)
    print(f"Saved calibrated CPU anchors to {out}")
    print_leaderboard(matches, fixed_anchors=fixed, n_boot=300)


if __name__ == "__main__":
    app()

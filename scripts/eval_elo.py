"""Evaluate a trained Melee RL checkpoint against calibrated CPU bots and compute Elo."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import mlflow
import typer

from melee_rl.config import (
    DEFAULT_DOLPHIN_PATH,
    LEGACY_DOLPHIN_PATH,
    DolphinConfig,
    EnvConfig,
    EvalConfig,
)
from melee_rl.eval.arena import evaluate_checkpoint_vs_cpus, record_and_report
from melee_rl.eval.elo import MatchLedger, load_anchors, summarize_player_stats

app = typer.Typer(add_completion=False)


@app.command()
def main(
    checkpoint: str = typer.Option(..., help="Path to trained policy checkpoint (.pt)."),
    name: Optional[str] = typer.Option(None, help="Display name for this agent in the leaderboard."),
    levels: str = typer.Option("1,3,5", help="Comma-separated CPU levels to play against."),
    games: int = typer.Option(10, help="Games played against each CPU level."),
    workers: int = typer.Option(4, help="Parallel Slippi Dolphin workers (forced to 1 if --render)."),
    anchors: str = typer.Option(EvalConfig().anchors_path, help="Calibrated CPU anchors JSON path."),
    ledger: str = typer.Option(EvalConfig().ledger_path, help="Eval match ledger JSONL path."),
    character: str = typer.Option("FOX", help="Agent character."),
    stage: str = typer.Option("FINAL_DESTINATION", help="Stage name."),
    deterministic: bool = typer.Option(False, help="Use argmax actions instead of sampling."),
    render: bool = typer.Option(False, help="Render live Slippi Dolphin window to watch matches."),
    mlflow_uri: str = typer.Option("sqlite:///runs/mlflow.db", help="MLflow tracking URI."),
    mlflow_experiment: str = typer.Option("melee-rl-eval", help="MLflow experiment name for eval."),
    no_mlflow: bool = typer.Option(False, help="Disable MLflow logging for this evaluation."),
) -> None:
    agent_name = name or f"agent:{Path(checkpoint).stem}"
    lvl_list = [int(x.strip()) for x in levels.split(",") if x.strip()]

    fixed_anchors = load_anchors(anchors)
    if not fixed_anchors:
        # Sensible fallback anchors if calibrate_bots.py hasn't been run yet
        fixed_anchors = {
            "cpu:1": 800.0,
            "cpu:3": 980.0,
            "cpu:5": 1150.0,
            "cpu:7": 1320.0,
            "cpu:9": 1480.0,
        }
        print(f"Note: {anchors} not found; using default CPU anchors. Run calibrate_bots.py for exact calibration.")

    dolphin_path = str(LEGACY_DOLPHIN_PATH if (render and LEGACY_DOLPHIN_PATH.exists()) else DEFAULT_DOLPHIN_PATH)
    d_cfg = DolphinConfig(
        dolphin_path=dolphin_path,
        render=render,
        emulation_speed=1.0 if render else 0.0,
        save_replays=render,
    )
    e_cfg = EnvConfig(character=character, opponent_character=character, stage=stage)

    new_matches = evaluate_checkpoint_vs_cpus(
        checkpoint_path=checkpoint,
        agent_name=agent_name,
        cpu_levels=lvl_list,
        games_per_level=games,
        dolphin_cfg=d_cfg,
        env_cfg=e_cfg,
        num_workers=workers,
        deterministic=deterministic,
    )
    ratings = record_and_report(ledger, new_matches, fixed_anchors=fixed_anchors, n_boot=300)

    if not no_mlflow and agent_name in ratings:
        Path("runs").mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(mlflow_uri)
        mlflow.set_experiment(mlflow_experiment)
        elo, ci_lo, ci_hi = ratings[agent_name]
        stats = summarize_player_stats(MatchLedger(ledger).load()).get(agent_name, {})
        with mlflow.start_run(run_name=agent_name):
            mlflow.log_params(
                {
                    "checkpoint": checkpoint,
                    "levels": levels,
                    "games_per_level": games,
                    "character": character,
                    "stage": stage,
                    "deterministic": deterministic,
                }
            )
            mlflow.log_metrics(
                {
                    "eval/elo": elo,
                    "eval/elo_ci_low": ci_lo,
                    "eval/elo_ci_high": ci_hi,
                    "eval/win_rate": stats.get("win_rate", 0.0),
                    "eval/avg_stock_diff": stats.get("avg_stock_diff", 0.0),
                    "eval/damage_ratio": stats.get("damage_ratio", 0.0),
                }
            )


if __name__ == "__main__":
    app()

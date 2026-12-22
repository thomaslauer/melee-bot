"""Train a competitive Melee RL agent using Recurrent PPO + curriculum + self-play."""

from __future__ import annotations

from typing import Optional

import typer

from melee_rl.config import DolphinConfig, EnvConfig, ModelConfig, PPOConfig
from melee_rl.train.ppo import train_ppo

app = typer.Typer(add_completion=False)


@app.command()
def main(
    workers: int = typer.Option(4, help="Number of parallel Slippi Dolphin workers."),
    total_steps: int = typer.Option(2_000_000, help="Total environment decision steps."),
    rollout_steps: int = typer.Option(512, help="Rollout length per worker per PPO update."),
    seq_len: int = typer.Option(64, help="Truncated BPTT sequence length."),
    character: str = typer.Option("FOX", help="Agent character."),
    opponent_character: str = typer.Option("FOX", help="Opponent character."),
    stage: str = typer.Option("FINAL_DESTINATION", help="Stage name."),
    frame_skip: int = typer.Option(2, help="Frames per RL decision step (2 = 30Hz, 1 = 60Hz)."),
    save_dir: str = typer.Option("runs/fox_fd", help="Output directory for checkpoints & TensorBoard."),
    resume: Optional[str] = typer.Option(None, help="Optional checkpoint path to resume from."),
    device: str = typer.Option("cpu", help="PyTorch device ('cpu' or 'mps')."),
    seed: int = typer.Option(42, help="Random seed."),
    mlflow_uri: str = typer.Option("sqlite:///runs/mlflow.db", help="MLflow tracking URI."),
    mlflow_experiment: str = typer.Option("melee-rl", help="MLflow experiment name."),
    mlflow_run_name: Optional[str] = typer.Option(None, help="Optional MLflow run name."),
    no_mlflow: bool = typer.Option(False, help="Disable MLflow tracking."),
) -> None:
    dolphin_cfg = DolphinConfig(render=False, emulation_speed=0.0, save_replays=False)
    env_cfg = EnvConfig(
        character=character,
        opponent_character=opponent_character,
        stage=stage,
        frame_skip=frame_skip,
    )
    model_cfg = ModelConfig()
    ppo_cfg = PPOConfig(
        num_workers=workers,
        total_steps=total_steps,
        rollout_steps=rollout_steps,
        seq_len=seq_len,
        save_dir=save_dir,
        device=device,
        seed=seed,
        enable_mlflow=not no_mlflow,
        mlflow_tracking_uri=mlflow_uri,
        mlflow_experiment=mlflow_experiment,
        mlflow_run_name=mlflow_run_name,
    )

    latest = train_ppo(dolphin_cfg, env_cfg, model_cfg, ppo_cfg, resume_from=resume)
    print(f"Training complete. Latest checkpoint saved to: {latest}")


if __name__ == "__main__":
    app()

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
    rollout_steps: int = typer.Option(1024, help="Rollout length per worker per PPO update."),
    seq_len: int = typer.Option(128, help="Truncated BPTT sequence length."),
    character: str = typer.Option("FOX", help="Agent character."),
    opponent_character: str = typer.Option("FOX", help="Opponent character."),
    stage: str = typer.Option("FINAL_DESTINATION", help="Stage name."),
    frame_skip: int = typer.Option(1, help="Frames per RL decision step (1 = 60Hz, 2 = 30Hz)."),
    autoregressive_heads: bool = typer.Option(
        False,
        help="Use autoregressive actor heads (button -> main_stick -> c_stick).",
    ),
    neutral_bias: float = typer.Option(
        0.0,
        help="Initial positive logit bias on button=None and c_stick=Neutral (e.g. 1.5 for movement prior).",
    ),
    include_opp_ledge: bool = typer.Option(
        False,
        help="Include opponent left/right ledge distances in observations (+2 floats).",
    ),
    save_dir: str = typer.Option("runs/fox_fd", help="Output directory for checkpoints & TensorBoard."),
    resume: Optional[str] = typer.Option(None, help="Optional checkpoint path to resume from."),
    lr: float = typer.Option(3e-4, help="Initial learning rate."),
    lr_end: float = typer.Option(5e-5, help="Final annealed learning rate."),
    ent_coef_start: float = typer.Option(0.004, help="Initial entropy coefficient."),
    ent_coef_end: float = typer.Option(0.0005, help="Final annealed entropy coefficient."),
    offstage_ent_mult: float = typer.Option(
        1.0,
        help="Entropy bonus multiplier on offstage frames (e.g. 2.5 to aid recovery discovery).",
    ),
    target_kl: Optional[float] = typer.Option(
        None,
        help="Optional PPO target KL early-stop threshold per update (e.g. 0.02).",
    ),
    self_play_after_level: int = typer.Option(
        7,
        help="CPU level threshold at which PFSP self-play activates (e.g. 9 to require beating Lv7 first).",
    ),
    self_play_ratio: float = typer.Option(
        0.80,
        help="Fraction of self-play matches once self-play is active (e.g. 0.50 for 50/50 CPU+self-play).",
    ),
    reset_schedule: bool = typer.Option(
        False,
        help="Anneal LR and entropy over [resume_step, total_steps] instead of [0, total_steps].",
    ),
    critic_warmup_updates: int = typer.Option(
        0,
        help="Initial PPO updates during which only critic_head trains (keeps BC actor weights frozen).",
    ),
    start_cpu_level: Optional[int] = typer.Option(
        None,
        help="Optional override to start curriculum at a specific CPU level (e.g. 3 or 5) with clean win history.",
    ),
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
        include_opp_ledge=include_opp_ledge,
    )
    model_cfg = ModelConfig(
        autoregressive_heads=autoregressive_heads,
        neutral_action_bias=neutral_bias,
    )
    ppo_cfg = PPOConfig(
        num_workers=workers,
        total_steps=total_steps,
        rollout_steps=rollout_steps,
        seq_len=seq_len,
        learning_rate=lr,
        lr_end=lr_end,
        ent_coef_start=ent_coef_start,
        ent_coef_end=ent_coef_end,
        offstage_ent_mult=offstage_ent_mult,
        target_kl=target_kl,
        enable_self_play_after_level=self_play_after_level,
        self_play_ratio=self_play_ratio,
        reset_schedule=reset_schedule,
        critic_warmup_updates=critic_warmup_updates,
        start_cpu_level=start_cpu_level,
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

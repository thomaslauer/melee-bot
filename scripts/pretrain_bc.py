"""Pretrain a RecurrentActorCritic Melee policy with Behavioral Cloning on Slippi shards."""

from __future__ import annotations

import typer

from melee_rl.train.bc import train_bc

app = typer.Typer(add_completion=False)


@app.command()
def main(
    shards_dir: str = typer.Option(
        "data/bc_shards",
        help="Directory containing preprocessed BC shard_*.pt files.",
    ),
    save_dir: str = typer.Option(
        "runs/fox_fd_bc",
        help="Output directory for bc_pretrained.pt, latest.pt, checkpoints/, and logs.",
    ),
    epochs: int = typer.Option(25, help="Total Behavioral Cloning training epochs."),
    batch_size: int = typer.Option(256, help="Batch size in sequence chunks."),
    seq_len: int = typer.Option(128, help="Truncated BPTT sequence length per chunk."),
    lr: float = typer.Option(1e-3, help="Peak AdamW learning rate after linear warmup."),
    lr_min: float = typer.Option(1e-5, help="Minimum cosine-annealed learning rate."),
    warmup_epochs: int = typer.Option(2, help="Linear LR warmup epochs before cosine decay."),
    weight_decay: float = typer.Option(1e-4, help="AdamW weight decay."),
    max_grad_norm: float = typer.Option(1.0, help="Gradient clipping norm."),
    label_smoothing: float = typer.Option(
        0.0, help="Optional cross-entropy label smoothing factor in [0, 1)."
    ),
    patience: int = typer.Option(
        8, help="Early stopping patience in epochs without val_loss improvement (0 disables)."
    ),
    val_fraction: float = typer.Option(0.1, help="Validation split fraction."),
    shard_buffer_size: int = typer.Option(
        12, help="Max shards held in RAM at once during buffered streaming."
    ),
    checkpoint_interval: int = typer.Option(
        2, help="Save PPO-ready checkpoints/bc_epoch_NNN.pt every N epochs (0 disables)."
    ),
    resume_bc: str | None = typer.Option(
        None,
        help="Path to bc_resume_state.pt (or run directory) to resume an interrupted BC run.",
    ),
    device: str = typer.Option(
        "auto",
        help="PyTorch device ('auto', 'mps', or 'cpu'). 'auto' verifies MPS before using it.",
    ),
    autoregressive_heads: bool = typer.Option(
        True,
        help="Use autoregressive actor heads (button -> main_stick -> c_stick).",
    ),
    seed: int = typer.Option(42, help="Random seed."),
    mlflow_uri: str = typer.Option(
        "sqlite:///runs/mlflow.db", help="MLflow tracking URI."
    ),
    mlflow_experiment: str = typer.Option(
        "melee-rl-bc", help="MLflow experiment name."
    ),
    mlflow_run_name: str | None = typer.Option(
        None, help="Optional MLflow run name."
    ),
    no_mlflow: bool = typer.Option(False, "--no-mlflow", help="Disable MLflow tracking."),
) -> None:
    result = train_bc(
        shards_dir=shards_dir,
        save_dir=save_dir,
        epochs=epochs,
        batch_size=batch_size,
        seq_len=seq_len,
        lr=lr,
        lr_min=lr_min,
        warmup_epochs=warmup_epochs,
        weight_decay=weight_decay,
        max_grad_norm=max_grad_norm,
        label_smoothing=label_smoothing,
        patience=patience,
        val_fraction=val_fraction,
        shard_buffer_size=shard_buffer_size,
        checkpoint_interval=checkpoint_interval,
        resume_bc=resume_bc,
        device=device,
        seed=seed,
        autoregressive_heads=autoregressive_heads,
        enable_mlflow=not no_mlflow,
        mlflow_tracking_uri=mlflow_uri,
        mlflow_experiment=mlflow_experiment,
        mlflow_run_name=mlflow_run_name,
    )
    print(
        f"BC pretraining complete. Best checkpoint: {result['checkpoint_path']} "
        f"(val_loss={result['best_val_loss']:.4f}, epoch={result['best_epoch']}/{result['epochs_trained']})"
    )


if __name__ == "__main__":
    app()

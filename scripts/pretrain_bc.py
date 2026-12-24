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
        help="Output directory for bc_pretrained.pt and latest.pt checkpoints.",
    ),
    epochs: int = typer.Option(25, help="Number of Behavioral Cloning training epochs."),
    batch_size: int = typer.Option(128, help="Batch size in sequence chunks."),
    seq_len: int = typer.Option(128, help="Truncated BPTT sequence length per chunk."),
    lr: float = typer.Option(3e-4, help="Initial AdamW learning rate (cosine-annealed)."),
    lr_min: float = typer.Option(1e-5, help="Minimum cosine-annealed learning rate."),
    weight_decay: float = typer.Option(1e-4, help="AdamW weight decay."),
    max_grad_norm: float = typer.Option(1.0, help="Gradient clipping norm."),
    val_fraction: float = typer.Option(0.1, help="Validation split fraction."),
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
        weight_decay=weight_decay,
        max_grad_norm=max_grad_norm,
        val_fraction=val_fraction,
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
        f"(val_loss={result['best_val_loss']:.4f}, epoch={result['best_epoch']})"
    )


if __name__ == "__main__":
    app()

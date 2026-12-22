"""Benchmark CPU-only Slippi Dolphin throughput across worker counts."""

from __future__ import annotations

import time
from typing import List

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from melee_rl.config import DolphinConfig, EnvConfig
from melee_rl.env.action_space import ACTION_DIMS
from melee_rl.env.vec_env import MeleeVecEnv

app = typer.Typer(add_completion=False)


@app.command()
def main(
    workers: str = typer.Option("1,2,4", help="Comma-separated worker counts to benchmark."),
    steps: int = typer.Option(500, help="Vectorized steps per benchmark run."),
    frame_skip: int = typer.Option(2, help="Frames per RL step."),
    character: str = typer.Option("FOX", help="Character name."),
    stage: str = typer.Option("FINAL_DESTINATION", help="Stage name."),
) -> None:
    counts: List[int] = [int(x.strip()) for x in workers.split(",") if x.strip()]
    table = Table(title="Slippi Dolphin CPU-Only Throughput Benchmark")
    table.add_column("Workers", justify="right", style="cyan")
    table.add_column("Total Steps", justify="right")
    table.add_column("Elapsed (s)", justify="right")
    table.add_column("Steps/sec", justify="right", style="green")
    table.add_column("Game FPS", justify="right", style="bold green")
    table.add_column("Speedup vs 60fps", justify="right")

    rng = np.random.default_rng(0)
    port_offset = 0
    for n in counts:
        d_cfg = DolphinConfig(render=False, emulation_speed=0.0, save_replays=False)
        e_cfg = EnvConfig(character=character, stage=stage, frame_skip=frame_skip, cpu_level=1)
        vec = MeleeVecEnv(
            num_workers=n, dolphin_config=d_cfg, env_config=e_cfg, port_offset=port_offset
        )
        port_offset += n + 4
        try:
            vec.reset()
            t0 = time.perf_counter()
            for _ in range(steps):
                actions = np.column_stack([rng.integers(0, d, size=n) for d in ACTION_DIMS])
                vec.step(actions)
            elapsed = time.perf_counter() - t0
            total_steps = steps * n
            sps = total_steps / max(1e-6, elapsed)
            fps = sps * frame_skip
            table.add_row(
                str(n),
                str(total_steps),
                f"{elapsed:.2f}",
                f"{sps:.1f}",
                f"{fps:.1f}",
                f"{fps / 60.0:.2f}x",
            )
        finally:
            vec.close()

    Console().print(table)


if __name__ == "__main__":
    app()

"""Download Slippi `.slp` replays from Hugging Face and preprocess into BC shards."""

from __future__ import annotations

import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import typer
from huggingface_hub import HfApi, hf_hub_download
from rich.console import Console
from rich.table import Table

from melee_rl.data.slp_dataset import BUTTON_NAMES, build_bc_shards

app = typer.Typer(add_completion=False)
console = Console()


def _download_one(
    repo_id: str,
    remote_path: str,
    dest_dir: Path,
) -> Path:
    """Download a single `.slp` file from Hugging Face into `dest_dir`."""
    filename = Path(remote_path).name
    dest_path = dest_dir / filename
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path

    cached = hf_hub_download(
        repo_id=repo_id,
        filename=remote_path,
        repo_type="dataset",
    )
    real_src = Path(os.path.realpath(cached))
    tmp_dest = dest_dir / f".{filename}.tmp"
    if tmp_dest.exists():
        tmp_dest.unlink()
    try:
        os.link(real_src, tmp_dest)
    except OSError:
        shutil.copy2(real_src, tmp_dest)
    os.replace(tmp_dest, dest_path)
    return dest_path


def download_hf_replays(
    repo_id: str,
    subdir: str,
    dest_dir: Path,
    max_files: int = 400,
    fd_only: bool = False,
    download_workers: int = 8,
) -> list[Path]:
    """Download up to `max_files` `.slp` replays from `repo_id/subdir` into `dest_dir`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    console.print(
        f"[cyan]Listing replays in[/cyan] [bold]{repo_id}/{subdir}[/bold] ..."
    )
    entries = [
        e
        for e in api.list_repo_tree(
            repo_id=repo_id,
            path_in_repo=subdir,
            repo_type="dataset",
        )
        if getattr(e, "path", "").endswith(".slp")
    ]
    entries.sort(key=lambda e: e.path)

    if fd_only:
        fd_entries = [e for e in entries if "(FD)" in e.path]
        if fd_entries:
            entries = fd_entries

    selected = entries[:max_files]
    console.print(
        f"[cyan]Downloading[/cyan] {len(selected)} `.slp` replays into [bold]{dest_dir}[/bold] "
        f"(workers={download_workers}) ..."
    )

    downloaded: list[Path] = []
    failed = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, download_workers)) as ex:
        futs = {
            ex.submit(_download_one, repo_id, entry.path, dest_dir): entry.path
            for entry in selected
        }
        for idx, fut in enumerate(as_completed(futs), start=1):
            try:
                downloaded.append(fut.result())
            except Exception as exc:  # noqa: BLE001
                failed += 1
                console.print(f"[yellow]Download failed for {futs[fut]}: {exc}[/yellow]")
            if idx % 50 == 0 or idx == len(selected):
                elapsed = time.time() - t0
                console.print(
                    f"[download] {idx}/{len(selected)} complete "
                    f"(ok={len(downloaded)}, failed={failed}, elapsed={elapsed:.1f}s)"
                )

    return sorted(downloaded)


def _print_summary(summary: dict) -> None:
    """Print dataset size, stage distribution, and button distribution."""
    console.print("\n[bold green]BC Shard Preprocessing Complete[/bold green]")
    console.print(
        f"  Shards dir:       {summary['output_dir']} ({summary['num_shards']} shards)\n"
        f"  Files scanned:    {summary['files_scanned']} "
        f"(used={summary['files_used']}, skipped={summary['files_skipped']})\n"
        f"  Trajectories:     {summary['num_trajectories']:,}\n"
        f"  Decision steps:   {summary['num_steps']:,} (frame_skip={summary['frame_skip']})\n"
        f"  Main non-neutral: {summary['main_stick_nonneutral_pct']:.2f}%\n"
        f"  C non-neutral:    {summary['c_stick_nonneutral_pct']:.2f}%"
    )

    stage_tbl = Table(title="Stage Distribution (Trajectories)")
    stage_tbl.add_column("Stage", style="cyan")
    stage_tbl.add_column("Trajectories", justify="right")
    stage_tbl.add_column("Share", justify="right")
    total_trajs = max(1, summary["num_trajectories"])
    for stage_name, cnt in sorted(
        summary["stage_counts"].items(), key=lambda kv: (-kv[1], kv[0])
    ):
        stage_tbl.add_row(stage_name, f"{cnt:,}", f"{100.0 * cnt / total_trajs:.1f}%")
    console.print(stage_tbl)

    btn_tbl = Table(title="Button Distribution (Decision Steps)")
    btn_tbl.add_column("Button", style="magenta")
    btn_tbl.add_column("Steps", justify="right")
    btn_tbl.add_column("Share", justify="right")
    for btn_name in BUTTON_NAMES:
        cnt = summary["button_counts"].get(btn_name, 0)
        pct = summary["button_percentages"].get(btn_name, 0.0)
        btn_tbl.add_row(btn_name, f"{cnt:,}", f"{pct:.2f}%")
    console.print(btn_tbl)


@app.command()
def main(
    repo_id: str = typer.Option(
        "erickfm/slippi-public-dataset-v3.7",
        help="Hugging Face dataset repo ID.",
    ),
    subdir: str = typer.Option(
        "FOX/batch_00",
        help="Subdirectory inside the HF dataset repo.",
    ),
    replay_dir: str = typer.Option(
        "data/replays/fox",
        help="Local directory to store downloaded `.slp` replays.",
    ),
    shards_dir: str = typer.Option(
        "data/bc_shards",
        help="Output directory for preprocessed `.pt` BC shards.",
    ),
    max_files: int = typer.Option(
        400,
        help="Maximum number of `.slp` files to download and preprocess.",
    ),
    character: str = typer.Option(
        "FOX",
        help="Target character perspective to extract (both ports in dittos).",
    ),
    fd_only: bool = typer.Option(
        False,
        help="Keep only Final Destination games (default: all 6 tournament-legal stages).",
    ),
    frame_skip: int = typer.Option(
        1,
        help="Decision frame skip (1 = 60 Hz, matching MeleeEnv frame_skip=1).",
    ),
    min_frames: int = typer.Option(
        600,
        help="Minimum in-game frames required to keep a replay.",
    ),
    steps_per_shard: int = typer.Option(
        100_000,
        help="Target decision steps per `.pt` shard (whole trajectories kept intact).",
    ),
    max_steps: int | None = typer.Option(
        None,
        help="Optional cap on total decision steps written across all shards.",
    ),
    workers: int = typer.Option(
        max(1, (os.cpu_count() or 4) - 1),
        help="Parallel CPU workers for `.slp` parsing.",
    ),
    download_workers: int = typer.Option(
        8,
        help="Parallel download threads for Hugging Face.",
    ),
    skip_download: bool = typer.Option(
        False,
        help="Skip downloading and preprocess existing `.slp` files in `--replay-dir`.",
    ),
    skip_preprocess: bool = typer.Option(
        False,
        help="Only download `.slp` files without generating BC shards.",
    ),
) -> None:
    replay_path = Path(replay_dir)
    if not skip_download:
        download_hf_replays(
            repo_id=repo_id,
            subdir=subdir,
            dest_dir=replay_path,
            max_files=max_files,
            fd_only=fd_only,
            download_workers=download_workers,
        )

    if not skip_preprocess:
        t0 = time.time()
        summary = build_bc_shards(
            replay_dir=replay_path,
            output_dir=shards_dir,
            character=character,
            frame_skip=frame_skip,
            min_frames=min_frames,
            max_projectiles=4,
            include_opp_ledge=True,
            fd_only=fd_only,
            steps_per_shard=steps_per_shard,
            max_steps=max_steps,
            max_files=max_files if skip_download else None,
            num_workers=workers,
        )
        console.print(f"\n[cyan]Preprocessing finished in {time.time() - t0:.1f}s[/cyan]")
        _print_summary(summary)


if __name__ == "__main__":
    app()

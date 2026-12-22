"""Isolated Slippi Dolphin launcher configured for fast CPU-only simulation."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import melee

from melee_rl.config import DolphinConfig


def resolve_dolphin_path(configured_path: str) -> str:
    """Resolve Slippi Dolphin path for libmelee on macOS/Linux.

    On macOS, `libmelee` appends `Slippi Dolphin.app/Contents/MacOS/Slippi Dolphin`
    to `path`, so it expects the parent directory containing `Slippi Dolphin.app`.
    """
    p = Path(configured_path).expanduser()
    if p.name == "Slippi Dolphin" and p.parent.name == "MacOS" and p.parent.parent.name == "Contents":
        return str(p.parent.parent.parent.parent)  # parent dir of Slippi Dolphin.app
    if p.suffix == ".app":
        return str(p.parent)
    return str(p)


def create_console(
    config: DolphinConfig,
    worker_id: int = 0,
    port_offset: int = 0,
) -> melee.Console:
    """Instantiate a speed-optimized, isolated `melee.Console` for a worker.

    - Uses `tmp_home_directory=True` so personal Slippi settings are never touched.
    - When `render=False`, requests `gfx_backend="Null"`, `disable_audio=True`,
      `fullscreen=False`, and `emulation_speed=0.0` (uncapped CPU speed).
    - Automatically falls back to the default graphics backend if running standard
      Slippi Ishiiruka (which does not support the `Null` video backend).
    - Assigns a unique `slippi_port` per worker.
    """
    dolphin_path = resolve_dolphin_path(config.dolphin_path)
    slippi_port = config.base_slippi_port + worker_id + port_offset

    gfx_backend: Optional[str] = None if config.render else "Null"
    emulation_speed = 1.0 if config.render else config.emulation_speed
    disable_audio = not config.render

    common_kwargs = dict(
        path=dolphin_path,
        tmp_home_directory=True,
        copy_home_directory=False,
        slippi_port=slippi_port,
        blocking_input=config.blocking_input,
        disable_audio=disable_audio,
        fullscreen=False,
        emulation_speed=emulation_speed,
        save_replays=config.save_replays,
        setup_gecko_codes=True,
        background_input=True,
        allow_old_version=True,
    )
    try:
        return melee.Console(gfx_backend=gfx_backend, **common_kwargs)
    except ValueError as exc:
        if "Null video requires" in str(exc):
            return melee.Console(gfx_backend=None, **common_kwargs)
        raise


def start_console(
    console: melee.Console,
    config: DolphinConfig,
    controllers: list[melee.Controller],
) -> None:
    """Launch Dolphin and connect all controllers."""
    iso_path = str(Path(config.iso_path).expanduser())
    if not Path(iso_path).exists():
        raise FileNotFoundError(f"Melee ISO not found at: {iso_path}")

    console.run(
        iso_path=iso_path,
        environment_vars={"MVK_CONFIG_LOG_LEVEL": "0"},
    )
    if not console.connect():
        console.stop()
        raise RuntimeError(
            f"Failed to connect to Slippi Dolphin on port {console.slippi_port}."
        )
    for ctrl in controllers:
        if not ctrl.connect():
            console.stop()
            raise RuntimeError(f"Failed to connect controller on port {ctrl.port}.")

"""Slippi `.slp` offline replay preprocessing into Behavioral Cloning shards.

Converts human `.slp` replays into `(continuous, action_ids, target_actions, dones)`
PyTorch shards using the exact same `encode_gamestate` observation encoder and
`ACTION_DIMS = (17, 5, 6)` factored action space used in online Dolphin rollouts.
"""

from __future__ import annotations

import math
import os
from collections import Counter
from collections.abc import Collection, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

import melee
import numpy as np
import torch

from melee_rl.env.action_space import (
    ACTION_DIMS,
    C_STICK_POSITIONS,
    MAIN_STICK_POSITIONS,
)
from melee_rl.env.observation import encode_gamestate

# Tournament-legal singles stages in Melee
LEGAL_STAGES: tuple[melee.Stage, ...] = (
    melee.Stage.FINAL_DESTINATION,
    melee.Stage.BATTLEFIELD,
    melee.Stage.YOSHIS_STORY,
    melee.Stage.DREAMLAND,
    melee.Stage.FOUNTAIN_OF_DREAMS,
    melee.Stage.POKEMON_STADIUM,
)

# Analog trigger threshold to fold light-shield / L-cancel presses into BUTTON_L
SHOULDER_THRESHOLD: float = 0.3

# Canonical button names matching BUTTON_CHOICES = (None, A, B, Y, Z, L)
BUTTON_NAMES: tuple[str, ...] = ("None", "A", "B", "Y", "Z", "L")

# Bytes per GiB used for --target-gb disk budgeting (matches `du -sh` GiB reporting)
BYTES_PER_GB: int = 1024**3

# Button priority order when resolving multi-button frames / 2-frame windows:
# B (2) > Y (3) > Z (4) > L (5) > A (1) > None (0).
# Z is prioritized above L because Melee's engine injects synthetic analog
# shoulder pressure (0.35) on Z presses (and shield-grabs press L + Z).
BUTTON_PRIORITY: tuple[int, ...] = (2, 3, 4, 5, 1, 0)

_MAIN_STICK_ARRAY = np.asarray(MAIN_STICK_POSITIONS, dtype=np.float32)  # (17, 2)
_C_STICK_ARRAY = np.asarray(C_STICK_POSITIONS, dtype=np.float32)  # (5, 2)


def _sanitize_stick(stick: Sequence[float] | None) -> tuple[float, float]:
    """Extract finite `(x, y)` stick coordinates in `[0.0, 1.0]` with `(0.5, 0.5)` fallback."""
    if stick is None or len(stick) < 2:
        return 0.5, 0.5
    x = float(stick[0])
    y = float(stick[1])
    if not math.isfinite(x):
        x = 0.5
    if not math.isfinite(y):
        y = 0.5
    return min(1.0, max(0.0, x)), min(1.0, max(0.0, y))


def quantize_main_stick(x: float, y: float) -> int:
    """Nearest-neighbor quantization of `(x, y)` in `[0.0, 1.0]^2` to `MAIN_STICK_POSITIONS` (17)."""
    sx, sy = _sanitize_stick((x, y))
    dx = _MAIN_STICK_ARRAY[:, 0] - sx
    dy = _MAIN_STICK_ARRAY[:, 1] - sy
    return int(np.argmin(dx * dx + dy * dy))


def quantize_c_stick(x: float, y: float) -> int:
    """Nearest-neighbor quantization of `(x, y)` in `[0.0, 1.0]^2` to `C_STICK_POSITIONS` (5)."""
    sx, sy = _sanitize_stick((x, y))
    dx = _C_STICK_ARRAY[:, 0] - sx
    dy = _C_STICK_ARRAY[:, 1] - sy
    return int(np.argmin(dx * dx + dy * dy))


def _folded_button_flags(
    ctrl_state: melee.ControllerState,
    shoulder_threshold: float = SHOULDER_THRESHOLD,
) -> tuple[bool, bool, bool, bool, bool, bool]:
    """Return 6-tuple of folded button flags indexed by canonical `BUTTON_CHOICES`:

    `[0: None(False), 1: A, 2: B, 3: Y (Y|X), 4: Z, 5: L (L|R|l_shoulder>thr|r_shoulder>thr)]`.
    """
    buttons = getattr(ctrl_state, "button", None) or {}
    a_pressed = bool(buttons.get(melee.Button.BUTTON_A, False))
    b_pressed = bool(buttons.get(melee.Button.BUTTON_B, False))
    y_pressed = bool(buttons.get(melee.Button.BUTTON_Y, False)) or bool(
        buttons.get(melee.Button.BUTTON_X, False)
    )
    z_pressed = bool(buttons.get(melee.Button.BUTTON_Z, False))

    l_sh = float(getattr(ctrl_state, "l_shoulder", 0.0) or 0.0)
    r_sh = float(getattr(ctrl_state, "r_shoulder", 0.0) or 0.0)
    if not math.isfinite(l_sh):
        l_sh = 0.0
    if not math.isfinite(r_sh):
        r_sh = 0.0
    # In Melee/Slippi pre-frame data, pressing Z injects synthetic l_shoulder=0.35 /
    # r_shoulder=0.35 (light-shield + A macro). Ignore analog shoulder triggers on frames
    # where Z is pressed unless a digital L/R trigger is also pressed.
    analog_shoulder = (not z_pressed) and (
        (l_sh > shoulder_threshold) or (r_sh > shoulder_threshold)
    )
    l_pressed = (
        bool(buttons.get(melee.Button.BUTTON_L, False))
        or bool(buttons.get(melee.Button.BUTTON_R, False))
        or analog_shoulder
    )
    return (False, a_pressed, b_pressed, y_pressed, z_pressed, l_pressed)


def _resolve_button_priority(flags: Sequence[bool]) -> int:
    """Resolve folded button flags via `BUTTON_PRIORITY` (`B > Y > Z > L > A > None`)."""
    for idx in BUTTON_PRIORITY:
        if idx != 0 and flags[idx]:
            return idx
    return 0


def _stick_deflection_sq(stick: tuple[float, float]) -> float:
    dx = stick[0] - 0.5
    dy = stick[1] - 0.5
    return dx * dx + dy * dy


def controller_state_to_action(
    ctrl_state: melee.ControllerState,
    shoulder_threshold: float = SHOULDER_THRESHOLD,
) -> tuple[int, int, int]:
    """Map a single `melee.ControllerState` to canonical `(main_idx, c_idx, btn_idx)`.

    - Main stick -> nearest neighbor among 17 `MAIN_STICK_POSITIONS`.
    - C-stick -> nearest neighbor among 5 `C_STICK_POSITIONS`.
    - Buttons -> fold `X -> Y`, `R` & analog triggers (`> shoulder_threshold`, ignoring
      Melee's synthetic `0.35` shoulder value injected on `Z` presses) -> `L`, and resolve
      multi-button frames with priority `B > Y > Z > L > A > None`.
    """
    mx, my = _sanitize_stick(getattr(ctrl_state, "main_stick", (0.5, 0.5)))
    cx, cy = _sanitize_stick(getattr(ctrl_state, "c_stick", (0.5, 0.5)))
    flags = _folded_button_flags(ctrl_state, shoulder_threshold=shoulder_threshold)
    btn_idx = _resolve_button_priority(flags)
    return (
        quantize_main_stick(mx, my),
        quantize_c_stick(cx, cy),
        btn_idx,
    )


def aggregate_controller_states(
    ctrl_states: Sequence[melee.ControllerState],
    shoulder_threshold: float = SHOULDER_THRESHOLD,
) -> tuple[int, int, int]:
    """Aggregate a multi-frame (e.g. `frame_skip=2`) controller window into one action.

    Preserves 1-frame taps (short-hops, shines, L-cancels, C-stick aerials) while
    keeping directional special/attack inputs synchronized with the winning button:
    - Buttons are OR'd across all frames in the window, then resolved by `BUTTON_PRIORITY`.
    - Main stick is taken from the frame(s) where the winning button was active (or all
      frames if `btn_idx == 0`), picking the frame with largest deflection from neutral
      so dashes/angles aren't diluted to walks.
    - C-stick is taken from the frame in the window with largest deflection from neutral
      so 1-frame C-stick flicks aren't dropped.
    """
    if not ctrl_states:
        return (0, 0, 0)
    if len(ctrl_states) == 1:
        return controller_state_to_action(
            ctrl_states[0], shoulder_threshold=shoulder_threshold
        )

    per_frame_flags = [
        _folded_button_flags(cs, shoulder_threshold=shoulder_threshold)
        for cs in ctrl_states
    ]
    combined_flags = [
        any(f[i] for f in per_frame_flags) for i in range(len(BUTTON_NAMES))
    ]
    btn_idx = _resolve_button_priority(combined_flags)

    # Choose main stick from frames where the winning button was pressed (if non-None)
    if btn_idx != 0:
        main_candidates = [
            _sanitize_stick(getattr(cs, "main_stick", (0.5, 0.5)))
            for cs, fl in zip(ctrl_states, per_frame_flags)
            if fl[btn_idx]
        ]
    else:
        main_candidates = [
            _sanitize_stick(getattr(cs, "main_stick", (0.5, 0.5)))
            for cs in ctrl_states
        ]

    best_main = main_candidates[0]
    best_main_def = _stick_deflection_sq(best_main)
    for st in main_candidates[1:]:
        d = _stick_deflection_sq(st)
        if d > best_main_def:
            best_main = st
            best_main_def = d

    # Choose C-stick with maximum deflection across the window
    c_candidates = [
        _sanitize_stick(getattr(cs, "c_stick", (0.5, 0.5)))
        for cs in ctrl_states
    ]
    best_c = c_candidates[0]
    best_c_def = _stick_deflection_sq(best_c)
    for st in c_candidates[1:]:
        d = _stick_deflection_sq(st)
        if d > best_c_def:
            best_c = st
            best_c_def = d

    return (
        quantize_main_stick(best_main[0], best_main[1]),
        quantize_c_stick(best_c[0], best_c[1]),
        btn_idx,
    )


def _resolve_character(character: melee.Character | str) -> melee.Character:
    if isinstance(character, melee.Character):
        return character
    key = character.upper().replace(" ", "_")
    if hasattr(melee.Character, key):
        return getattr(melee.Character, key)
    raise ValueError(f"Unknown character: {character}")


def parse_slp_file(
    slp_path: str | Path,
    *,
    character: melee.Character | str = melee.Character.FOX,
    frame_skip: int = 1,
    min_frames: int = 600,
    max_projectiles: int = 4,
    include_opp_ledge: bool = True,
    allowed_stages: Collection[melee.Stage] | None = LEGAL_STAGES,
    fd_only: bool = False,
    shoulder_threshold: float = SHOULDER_THRESHOLD,
) -> list[dict[str, Any]]:
    """Parse one `.slp` replay into 0, 1, or 2 egocentric trajectories for `character`.

    In Slippi `.slp` files, `frames[f].players[p].controller_state` is the pre-frame
    input that produced post-frame state `frames[f]`. To match live `MeleeEnv.step()`
    with zero target leakage:
      - Observation `obs[t]` is encoded from `frames[t * frame_skip]` with
        `prev_action = target[t-1]` (or `(0, 0, 0)` on `t == 0`).
      - At 60 Hz (`frame_skip=1`), `target[t]` is `controller_state_to_action(frames[t+1])`.
        For `frame_skip > 1`, `target[t]` aggregates the *next* `frame_skip` frames'
        controller states (`frames[i+1 .. i+frame_skip]`).
      - `dones[t] = 1.0` on `t == 0` and `0.0` thereafter.
    """
    target_char = _resolve_character(character)
    if fd_only:
        stage_set = {melee.Stage.FINAL_DESTINATION}
    elif allowed_stages is not None:
        stage_set = set(allowed_stages)
    else:
        stage_set = None

    path_str = str(slp_path)
    console = melee.Console(
        is_dolphin=False,
        path=path_str,
        allow_old_version=True,
    )

    frames: list[melee.GameState] = []
    stage_seen: melee.Stage | None = None
    ports_tuple: tuple[int, int] | None = None

    try:
        if not console.connect():
            return []

        while True:
            gs = console.step()
            if gs is None:
                break

            if gs.menu_state not in (melee.Menu.IN_GAME, melee.Menu.SUDDEN_DEATH):
                if frames:
                    break
                continue

            if not gs.players or len(gs.players) != 2:
                return []

            if stage_seen is None:
                stage_seen = gs.stage
                if stage_set is not None and stage_seen not in stage_set:
                    return []
                sorted_ports = tuple(sorted(int(p) for p in gs.players))
                if len(sorted_ports) != 2:
                    return []
                ports_tuple = (sorted_ports[0], sorted_ports[1])
                # Bail early if neither player is the target character
                if not any(
                    gs.players[p].character == target_char for p in ports_tuple
                ):
                    return []

            assert ports_tuple is not None
            p_a = gs.players.get(ports_tuple[0])
            p_b = gs.players.get(ports_tuple[1])
            if p_a is None or p_b is None:
                break

            frames.append(gs)

            # Match ended (matches MeleeEnv.step termination)
            if int(p_a.stock) == 0 or int(p_b.stock) == 0:
                break
    except Exception:  # noqa: BLE001
        return []
    finally:
        try:
            console.stop()
        except Exception:  # noqa: BLE001, S110
            pass

    if len(frames) < min_frames or ports_tuple is None or stage_seen is None:
        return []

    first_gs = frames[0]
    stage_name = stage_seen.name if hasattr(stage_seen, "name") else str(stage_seen)

    # Extract every port playing `target_char` (both ports in Fox dittos!)
    perspectives: list[tuple[int, int]] = []
    if first_gs.players[ports_tuple[0]].character == target_char:
        perspectives.append((ports_tuple[0], ports_tuple[1]))
    if first_gs.players[ports_tuple[1]].character == target_char:
        perspectives.append((ports_tuple[1], ports_tuple[0]))

    if not perspectives:
        return []

    num_steps = (len(frames) - 1) // frame_skip
    if num_steps <= 0:
        return []

    trajectories: list[dict[str, Any]] = []
    for my_port, opp_port in perspectives:
        cont_list: list[np.ndarray] = []
        act_id_list: list[np.ndarray] = []
        target_list: list[tuple[int, int, int]] = []

        prev_action: tuple[int, int, int] = (0, 0, 0)
        for step_idx in range(num_steps):
            frame_idx = step_idx * frame_skip
            gs_obs = frames[frame_idx]

            # Guard against character swap mid-replay (should never happen, but safe)
            me_state = gs_obs.players.get(my_port)
            if me_state is None:
                break

            if frame_skip == 1:
                target_act = controller_state_to_action(
                    frames[frame_idx + 1].players[my_port].controller_state,
                    shoulder_threshold=shoulder_threshold,
                )
            else:
                window_ctrls = [
                    frames[frame_idx + k].players[my_port].controller_state
                    for k in range(1, frame_skip + 1)
                ]
                target_act = aggregate_controller_states(
                    window_ctrls, shoulder_threshold=shoulder_threshold
                )
            obs = encode_gamestate(
                gs_obs,
                my_port=my_port,
                opp_port=opp_port,
                prev_action=prev_action,
                max_projectiles=max_projectiles,
                include_opp_ledge=include_opp_ledge,
            )

            cont_list.append(obs["continuous"])
            act_id_list.append(obs["action_ids"])
            target_list.append(target_act)
            prev_action = target_act

        if not cont_list:
            continue

        continuous = np.stack(cont_list, axis=0).astype(np.float32, copy=False)
        if not np.isfinite(continuous).all():
            continue

        action_ids = np.stack(act_id_list, axis=0).astype(np.int64, copy=False)
        target_actions = np.asarray(target_list, dtype=np.int64)
        dones = np.zeros(len(cont_list), dtype=np.float32)
        dones[0] = 1.0

        trajectories.append(
            {
                "continuous": continuous,
                "action_ids": action_ids,
                "target_actions": target_actions,
                "dones": dones,
                "stage_name": stage_name,
                "source_file": Path(path_str).name,
                "port": my_port,
            }
        )

    return trajectories


def plan_replay_downloads(
    remote_entries: Sequence[tuple[str, int]],
    existing_files: dict[str, int] | None = None,
    *,
    target_gb: float | None = None,
    max_files: int | None = None,
    fd_only: bool = False,
) -> dict[str, Any]:
    """Select which remote `.slp` files to download to meet a byte and/or file budget.

    Skips filenames already present (non-empty) in `existing_files` and counts their
    existing bytes toward `target_gb` (GiB, `1024**3` bytes) and `max_files`.
    """
    if target_gb is not None and target_gb <= 0:
        raise ValueError(f"target_gb must be positive, got {target_gb}")
    if max_files is not None and max_files <= 0:
        raise ValueError(f"max_files must be positive, got {max_files}")

    existing_map: dict[str, int] = {
        name: int(sz) for name, sz in (existing_files or {}).items() if int(sz) > 0
    }
    existing_count = len(existing_map)
    existing_bytes = sum(existing_map.values())
    target_bytes = round(target_gb * BYTES_PER_GB) if target_gb is not None else None

    candidates = [
        (path, max(0, int(size)))
        for path, size in remote_entries
        if path.endswith(".slp")
    ]
    if fd_only:
        fd_candidates = [item for item in candidates if "(FD)" in item[0]]
        if fd_candidates:
            candidates = fd_candidates

    to_download: list[tuple[str, int]] = []
    seen_names: set[str] = set(existing_map)
    total_bytes = existing_bytes
    total_files = existing_count

    for remote_path, size_bytes in candidates:
        if target_bytes is not None and total_bytes >= target_bytes:
            break
        if max_files is not None and total_files >= max_files:
            break
        filename = Path(remote_path).name
        if filename in seen_names:
            continue
        seen_names.add(filename)
        to_download.append((remote_path, size_bytes))
        total_bytes += size_bytes
        total_files += 1

    return {
        "to_download": to_download,
        "existing_count": existing_count,
        "existing_bytes": existing_bytes,
        "planned_new_bytes": total_bytes - existing_bytes,
        "projected_total_bytes": total_bytes,
        "projected_total_files": total_files,
        "target_bytes": target_bytes,
    }


def _parse_worker(args: tuple[Any, ...]) -> tuple[int, str, list[dict[str, Any]]]:
    """Top-level picklable worker for multiprocessing `.slp` parsing."""
    (
        file_idx,
        slp_path,
        character_name,
        frame_skip,
        min_frames,
        max_projectiles,
        include_opp_ledge,
        fd_only,
        shoulder_threshold,
    ) = args
    trajs = parse_slp_file(
        slp_path,
        character=character_name,
        frame_skip=frame_skip,
        min_frames=min_frames,
        max_projectiles=max_projectiles,
        include_opp_ledge=include_opp_ledge,
        allowed_stages=LEGAL_STAGES,
        fd_only=fd_only,
        shoulder_threshold=shoulder_threshold,
    )
    return file_idx, str(slp_path), trajs


def _write_shard(
    out_path: Path,
    trajs: list[dict[str, Any]],
    *,
    frame_skip: int,
    include_opp_ledge: bool,
) -> dict[str, Any]:
    """Concatenate whole trajectories into one `.pt` shard dict and write atomically."""
    continuous = torch.from_numpy(
        np.concatenate([t["continuous"] for t in trajs], axis=0)
    ).to(dtype=torch.float32)
    action_ids = torch.from_numpy(
        np.concatenate([t["action_ids"] for t in trajs], axis=0)
    ).to(dtype=torch.int64)
    target_actions = torch.from_numpy(
        np.concatenate([t["target_actions"] for t in trajs], axis=0)
    ).to(dtype=torch.int64)
    dones = torch.from_numpy(
        np.concatenate([t["dones"] for t in trajs], axis=0)
    ).to(dtype=torch.float32)

    stage_counts: dict[str, int] = dict(Counter(t["stage_name"] for t in trajs))
    btn_vals = target_actions[:, 2].numpy()
    btn_hist = np.bincount(btn_vals, minlength=len(BUTTON_NAMES))
    button_counts: dict[str, int] = {
        name: int(btn_hist[i]) for i, name in enumerate(BUTTON_NAMES)
    }

    meta: dict[str, Any] = {
        "num_trajectories": len(trajs),
        "num_steps": int(continuous.shape[0]),
        "frame_skip": int(frame_skip),
        "include_opp_ledge": bool(include_opp_ledge),
        "action_dims": tuple(ACTION_DIMS),
        "stage_counts": stage_counts,
        "button_counts": button_counts,
    }

    payload = {
        "continuous": continuous,
        "action_ids": action_ids,
        "target_actions": target_actions,
        "dones": dones,
        "meta": meta,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, out_path)
    return meta


def build_bc_shards(
    replay_dir: str | Path,
    output_dir: str | Path,
    *,
    character: melee.Character | str = melee.Character.FOX,
    frame_skip: int = 1,
    min_frames: int = 600,
    max_projectiles: int = 4,
    include_opp_ledge: bool = True,
    fd_only: bool = False,
    steps_per_shard: int = 100_000,
    max_steps: int | None = None,
    max_files: int | None = None,
    num_workers: int | None = None,
    shoulder_threshold: float = SHOULDER_THRESHOLD,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Parse `.slp` files in `replay_dir` in parallel and save BC `.pt` shards.

    Each `shard_XXX.pt` keeps whole trajectories intact (so `dones[0] == 1.0`).
    Existing `shard_*.pt` files in `output_dir` are cleared before writing.
    """
    replay_root = Path(replay_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    slp_files = sorted(replay_root.rglob("*.slp"))
    if max_files is not None and max_files > 0:
        slp_files = slp_files[:max_files]

    if not slp_files:
        raise FileNotFoundError(f"No .slp files found under {replay_root}")

    char_enum = _resolve_character(character)
    workers = num_workers if num_workers is not None else max(1, (os.cpu_count() or 4) - 1)
    workers = max(1, min(workers, len(slp_files)))

    # Clear stale shards from previous runs
    for old_shard in out_root.glob("shard_*.pt"):
        old_shard.unlink()

    work_items = [
        (
            file_idx,
            str(p),
            char_enum.name,
            frame_skip,
            min_frames,
            max_projectiles,
            include_opp_ledge,
            fd_only,
            shoulder_threshold,
        )
        for file_idx, p in enumerate(slp_files)
    ]

    # Stream-flush shards deterministically in sorted file order to bound peak RAM
    shard_paths: list[str] = []
    buffer_trajs: list[dict[str, Any]] = []
    buffer_steps = 0
    total_steps = 0
    total_trajs = 0
    total_stage_counts: Counter[str] = Counter()
    total_button_counts: Counter[str] = Counter()
    total_main_nonneutral = 0
    total_c_nonneutral = 0
    files_with_trajs = 0
    files_skipped = 0
    stop_early = False

    def _flush() -> None:
        nonlocal buffer_trajs, buffer_steps
        if not buffer_trajs:
            return
        shard_path = out_root / f"shard_{len(shard_paths):03d}.pt"
        meta = _write_shard(
            shard_path,
            buffer_trajs,
            frame_skip=frame_skip,
            include_opp_ledge=include_opp_ledge,
        )
        shard_paths.append(str(shard_path))
        total_stage_counts.update(meta["stage_counts"])
        total_button_counts.update(meta["button_counts"])
        buffer_trajs = []
        buffer_steps = 0

    def _ingest_trajs(trajs: list[dict[str, Any]]) -> None:
        nonlocal buffer_steps, total_steps, total_trajs, total_main_nonneutral
        nonlocal total_c_nonneutral, stop_early
        for traj in trajs:
            n = int(traj["continuous"].shape[0])
            if max_steps is not None and total_steps > 0 and (total_steps + n) > max_steps:
                stop_early = True
                break
            buffer_trajs.append(traj)
            buffer_steps += n
            total_steps += n
            total_trajs += 1
            total_main_nonneutral += int(np.count_nonzero(traj["target_actions"][:, 0]))
            total_c_nonneutral += int(np.count_nonzero(traj["target_actions"][:, 1]))
            if buffer_steps >= steps_per_shard:
                _flush()

    if workers == 1:
        for idx, item in enumerate(work_items, start=1):
            if stop_early:
                break
            _, _, trajs = _parse_worker(item)
            if trajs:
                files_with_trajs += 1
                _ingest_trajs(trajs)
            else:
                files_skipped += 1
            if show_progress and (idx % 50 == 0 or idx == len(work_items)):
                print(
                    f"[preprocess] Parsed {idx}/{len(work_items)} files "
                    f"(kept={files_with_trajs}, skipped={files_skipped}, "
                    f"shards={len(shard_paths)}, steps={total_steps:,})",
                    flush=True,
                )
    else:
        ready: dict[int, list[dict[str, Any]]] = {}
        next_emit_idx = 0
        next_submit_idx = 0
        done_count = 0
        max_in_flight = max(workers * 4, 16)

        with ProcessPoolExecutor(max_workers=workers) as ex:
            in_flight: set[Any] = set()
            while (next_submit_idx < len(work_items) and not stop_early) or in_flight:
                while (
                    not stop_early
                    and next_submit_idx < len(work_items)
                    and len(in_flight) < max_in_flight
                ):
                    in_flight.add(ex.submit(_parse_worker, work_items[next_submit_idx]))
                    next_submit_idx += 1

                if not in_flight:
                    break

                done_futs, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for fut in done_futs:
                    file_idx, _, trajs = fut.result()
                    done_count += 1
                    if trajs:
                        files_with_trajs += 1
                    else:
                        files_skipped += 1
                    ready[file_idx] = trajs

                while next_emit_idx in ready and not stop_early:
                    _ingest_trajs(ready.pop(next_emit_idx))
                    next_emit_idx += 1

                if stop_early:
                    ready.clear()
                    for pending in in_flight:
                        pending.cancel()

                if show_progress and (
                    done_count % 50 == 0 or done_count == len(work_items)
                ):
                    print(
                        f"[preprocess] Parsed {done_count}/{len(work_items)} files "
                        f"(kept={files_with_trajs}, skipped={files_skipped}, "
                        f"shards={len(shard_paths)}, steps={total_steps:,})",
                        flush=True,
                    )

    _flush()

    button_counts_ordered = {
        name: int(total_button_counts.get(name, 0)) for name in BUTTON_NAMES
    }
    button_pcts = {
        name: (100.0 * count / total_steps if total_steps > 0 else 0.0)
        for name, count in button_counts_ordered.items()
    }

    return {
        "replay_dir": str(replay_root),
        "output_dir": str(out_root),
        "files_scanned": len(slp_files),
        "files_used": files_with_trajs,
        "files_skipped": files_skipped,
        "num_shards": len(shard_paths),
        "shard_paths": shard_paths,
        "num_trajectories": total_trajs,
        "num_steps": total_steps,
        "frame_skip": frame_skip,
        "include_opp_ledge": include_opp_ledge,
        "stage_counts": dict(sorted(total_stage_counts.items())),
        "button_counts": button_counts_ordered,
        "button_percentages": button_pcts,
        "main_stick_nonneutral_pct": (
            100.0 * total_main_nonneutral / total_steps if total_steps > 0 else 0.0
        ),
        "c_stick_nonneutral_pct": (
            100.0 * total_c_nonneutral / total_steps if total_steps > 0 else 0.0
        ),
    }

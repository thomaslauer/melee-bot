"""Watch a live 60 FPS rendered validation match in Slippi Dolphin 3.7.0.

Safe to run even while headless Mainline training is running in the background
(uses port offset +500 -> port 52500 so it never collides with training workers).
"""

from __future__ import annotations

from pathlib import Path

import torch
import typer

from melee_rl.config import (
    DEFAULT_DOLPHIN_PATH,
    LEGACY_DOLPHIN_PATH,
    DolphinConfig,
    EnvConfig,
)
from melee_rl.env.melee_env import MeleeEnv
from melee_rl.model.policy import RecurrentActorCritic

app = typer.Typer(add_completion=False)


@app.command()
def main(
    checkpoint: str = typer.Option("runs/fox_fd/latest.pt", help="Policy checkpoint (.pt) to watch."),
    cpu_level: int = typer.Option(1, help="Built-in CPU level (1-9) to play against."),
    games: int = typer.Option(1, help="Number of live matches to watch."),
    character: str = typer.Option("FOX", help="Agent character."),
    opponent_character: str = typer.Option("FOX", help="Opponent character."),
    stage: str = typer.Option("FINAL_DESTINATION", help="Stage name."),
    frame_skip: int = typer.Option(2, help="Frames per decision step (must match training)."),
    deterministic: bool = typer.Option(False, help="Use argmax actions instead of sampling."),
    save_replays: bool = typer.Option(False, help="Save Slippi .slp replays of watched matches."),
    use_mainline: bool = typer.Option(False, help="Use Mainline Dolphin instead of Slippi 3.7.0."),
    port: int = typer.Option(52500, help="Slippi port (kept separate from training ports 52000+)."),
) -> None:
    ckpt_path = Path(checkpoint)
    if not ckpt_path.exists():
        raise typer.BadParameter(f"Checkpoint not found: {ckpt_path}")

    policy, meta = RecurrentActorCritic.load(str(ckpt_path), device="cpu")
    policy.eval()
    step_info = meta.get("global_step", "unknown")
    print(f"Loaded {ckpt_path} (trained step={step_info}) | Watching {games} game(s) vs CPU Lv{cpu_level}")

    dolphin_path = (
        str(DEFAULT_DOLPHIN_PATH)
        if use_mainline or not LEGACY_DOLPHIN_PATH.exists()
        else str(LEGACY_DOLPHIN_PATH)
    )
    d_cfg = DolphinConfig(
        dolphin_path=dolphin_path,
        base_slippi_port=port,
        render=True,
        emulation_speed=1.0,
        save_replays=save_replays,
    )
    e_cfg = EnvConfig(
        character=character,
        opponent_character=opponent_character,
        stage=stage,
        cpu_level=cpu_level,
        frame_skip=frame_skip,
    )

    env = MeleeEnv(dolphin_config=d_cfg, env_config=e_cfg, worker_id=0)
    try:
        wins = 0
        for g in range(1, games + 1):
            obs, _ = env.reset(options={"cpu_level": cpu_level, "shaping_scale": 0.0})
            hidden = policy.initial_hidden(1, device="cpu")
            done = False
            ep = {}
            while not done:
                cont = torch.from_numpy(obs["continuous"]).unsqueeze(0)
                act_ids = torch.from_numpy(obs["action_ids"]).unsqueeze(0)
                actions, _, _, hidden = policy.act(
                    cont, act_ids, hidden, deterministic=deterministic
                )
                obs, _, terminated, truncated, info = env.step(actions[0].tolist())
                done = terminated or truncated
                if done:
                    ep = info.get("episode", {})

            won = bool(ep.get("won", False))
            wins += int(won)
            result = "WIN" if won else ("DRAW" if ep.get("draw") else "LOSS")
            print(
                f"Game {g}/{games}: {result} | "
                f"Stocks: Fox {ep.get('stocks_a', '?')} - {ep.get('stocks_b', '?')} CPU Lv{cpu_level} | "
                f"Dmg dealt: {ep.get('damage_b', 0):.0f}% | Dmg taken: {ep.get('damage_a', 0):.0f}%"
            )
        print(f"Finished: {wins}/{games} wins ({wins / max(1, games):.1%})")
    finally:
        env.close()


if __name__ == "__main__":
    app()

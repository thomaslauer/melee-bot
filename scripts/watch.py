"""Watch a live 60 FPS rendered validation match in Slippi Dolphin 3.7.0.

Safe to run even while headless Mainline training is running in the background
(uses port offset +500 -> port 52500 so it never collides with training workers).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import typer

from melee_rl.config import (
    DEFAULT_DOLPHIN_PATH,
    LEGACY_DOLPHIN_PATH,
    DolphinConfig,
    EnvConfig,
)
from melee_rl.env.melee_env import MeleeEnv
from melee_rl.env.observation import continuous_obs_dim
from melee_rl.eval.live_hud import LiveHudServer, TerminalHud
from melee_rl.model.policy import RecurrentActorCritic

app = typer.Typer(add_completion=False)


@app.command()
def main(
    checkpoint: str = typer.Option("runs/fox_fd/latest.pt", help="Policy checkpoint (.pt) to watch."),
    cpu_level: Optional[int] = typer.Option(
        None,
        help="Built-in CPU level (1-9). Defaults to the checkpoint's curriculum level (or 1).",
    ),
    games: int = typer.Option(1, help="Number of live matches to watch."),
    character: str = typer.Option("FOX", help="Agent character."),
    opponent_character: str = typer.Option("FOX", help="Opponent character."),
    stage: str = typer.Option("FINAL_DESTINATION", help="Stage name."),
    frame_skip: int = typer.Option(1, help="Frames per decision step (1 = 60Hz, 2 = 30Hz for legacy checkpoints)."),
    deterministic: bool = typer.Option(False, help="Use argmax actions instead of sampling."),
    hud: bool = typer.Option(
        False,
        help="Show live Rich terminal HUD with Critic V(s), controller probs, and entropy.",
    ),
    web_hud: bool = typer.Option(
        False,
        help="Launch interactive browser HUD (HTML5 canvas controller + critic/entropy charts).",
    ),
    hud_port: int = typer.Option(8765, help="Port for --web-hud local server."),
    no_browser: bool = typer.Option(False, help="Do not auto-open browser tab for --web-hud."),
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
    resolved_cpu_level = int(cpu_level) if cpu_level is not None else int(meta.get("cpu_level", 1))
    print(
        f"Loaded {ckpt_path} (trained step={step_info}, ar={policy.autoregressive_heads}) | "
        f"Watching {games} game(s) vs CPU Lv{resolved_cpu_level}"
    )

    huds: list[TerminalHud | LiveHudServer] = []
    if web_hud:
        web_server = LiveHudServer(port=hud_port)
        huds.append(web_server)
        print(f"Live Browser HUD: {web_server.url}")
        if not no_browser:
            web_server.open_browser()
    if hud:
        huds.append(TerminalHud())

    meta_payload = {
        "type": "meta",
        "checkpoint": str(ckpt_path),
        "trained_step": step_info,
        "cpu_level": resolved_cpu_level,
        "autoregressive": bool(policy.autoregressive_heads),
        "deterministic": bool(deterministic),
    }
    for h in huds:
        h.publish(meta_payload)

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
    include_opp_ledge = (
        policy.continuous_dim == continuous_obs_dim(4, include_opp_ledge=True)
    )
    e_cfg = EnvConfig(
        character=character,
        opponent_character=opponent_character,
        stage=stage,
        cpu_level=resolved_cpu_level,
        frame_skip=frame_skip,
        include_opp_ledge=include_opp_ledge,
    )

    env = MeleeEnv(dolphin_config=d_cfg, env_config=e_cfg, worker_id=0)
    try:
        wins = 0
        summaries: list[str] = []
        for g in range(1, games + 1):
            obs, _ = env.reset(options={"cpu_level": resolved_cpu_level, "shaping_scale": 0.0})
            for h in huds:
                h.publish({"type": "reset", "game": g, "total_games": games})
            hidden = policy.initial_hidden(1, device="cpu")
            done = False
            ep = {}
            prev_s1, prev_s2 = 4, 4

            while not done:
                cont = torch.from_numpy(obs["continuous"]).unsqueeze(0)
                act_ids = torch.from_numpy(obs["action_ids"]).unsqueeze(0)
                if huds:
                    diag = policy.act_with_diagnostics(
                        cont, act_ids, hidden, deterministic=deterministic
                    )
                    actions = diag["actions"]
                    hidden = diag["next_hidden"]
                else:
                    actions, _, _, hidden = policy.act(
                        cont, act_ids, hidden, deterministic=deterministic
                    )
                    diag = None

                act_list = actions[0].tolist()
                obs, _, terminated, truncated, info = env.step(act_list)
                done = terminated or truncated

                if diag is not None and env._gamestate is not None:
                    gs = env._gamestate
                    p1 = gs.players.get(env.p1_port)
                    p2 = gs.players.get(env.p2_port)
                    s1 = int(p1.stock) if p1 else prev_s1
                    s2 = int(p2.stock) if p2 else prev_s2
                    event = None
                    if s2 < prev_s2:
                        event = "cpu_ko"
                    elif s1 < prev_s1:
                        event = "agent_ko"
                    prev_s1, prev_s2 = s1, s2

                    probs = diag["probs"]
                    ents = diag["entropies"]
                    e_main = float(ents[0][0].item())
                    e_c = float(ents[1][0].item())
                    e_btn = float(ents[2][0].item())
                    step_payload = {
                        "type": "step",
                        "frame": int(gs.frame),
                        "p1_stocks": s1,
                        "p2_stocks": s2,
                        "p1_pct": float(p1.percent) if p1 else 0.0,
                        "p2_pct": float(p2.percent) if p2 else 0.0,
                        "p1_action": p1.action.name if (p1 and hasattr(p1.action, "name")) else "?",
                        "p2_action": p2.action.name if (p2 and hasattr(p2.action, "name")) else "?",
                        "p1_offstage": bool(p1.off_stage) if p1 else False,
                        "p2_offstage": bool(p2.off_stage) if p2 else False,
                        "action": [int(x) for x in act_list],
                        "main_probs": [round(float(x), 4) for x in probs[0][0].tolist()],
                        "c_probs": [round(float(x), 4) for x in probs[1][0].tolist()],
                        "btn_probs": [round(float(x), 4) for x in probs[2][0].tolist()],
                        "value": round(float(diag["values"][0].item()), 4),
                        "ent_main": round(e_main, 4),
                        "ent_c": round(e_c, 4),
                        "ent_btn": round(e_btn, 4),
                        "ent_total": round(e_main + e_c + e_btn, 4),
                        "event": event,
                    }
                    for h in huds:
                        h.publish(step_payload)

                if done:
                    ep = info.get("episode", {})

            won = bool(ep.get("won", False))
            wins += int(won)
            result = "WIN" if won else ("DRAW" if ep.get("draw") else "LOSS")
            line = (
                f"Game {g}/{games}: {result} | "
                f"Stocks: Fox {ep.get('stocks_a', '?')} - {ep.get('stocks_b', '?')} "
                f"CPU Lv{resolved_cpu_level} | "
                f"Dmg dealt: {ep.get('damage_b', 0):.0f}% | Dmg taken: {ep.get('damage_a', 0):.0f}%"
            )
            summaries.append(line)
            if not hud:
                print(line)
        final_line = f"Finished: {wins}/{games} wins ({wins / max(1, games):.1%})"
    finally:
        for h in huds:
            h.close()
        env.close()

    if hud:
        for line in summaries:
            print(line)
    print(final_line)


if __name__ == "__main__":
    app()

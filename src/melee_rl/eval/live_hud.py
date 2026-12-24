"""Real-time browser HUD for visualizing Actor & Critic outputs during `scripts/watch.py`.

Uses Python's standard library (`ThreadingHTTPServer` + Server-Sent Events) so zero
extra dependencies are needed and 60 FPS Dolphin playback is never blocked.
"""

from __future__ import annotations

import json
import math
import queue
import threading
import time
import webbrowser
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from melee_rl.env.action_space import C_STICK_POSITIONS, MAIN_STICK_POSITIONS

BUTTON_LABELS = ("None", "A", "B", "Y", "Z", "L")
_BTN_STYLES = ("bright_black", "green", "red", "white", "magenta", "cyan")
_HEAT_CHARS = "·░▒▓█"


def _render_multi_row_chart(
    values: list[float],
    events: list[str | None] | None = None,
    width: int = 58,
    height: int = 7,
    lo: float | None = None,
    hi: float | None = None,
    zero_line: bool = True,
    pos_style: str = "green",
    neg_style: str = "red",
    line_style: str | None = None,
) -> Text:
    """Render a tall multi-row terminal chart with Y-axis labels and optional 0-baseline."""
    sample = values[-width:]
    ev_sample = (events[-width:] if events else [None] * len(sample))
    if not sample:
        sample = [0.0]
        ev_sample = [None]

    if lo is None or hi is None:
        dmin, dmax = min(sample), max(sample)
        if zero_line:
            bound = max(0.5, abs(dmin), abs(dmax))
            vmin = -bound if lo is None else lo
            vmax = bound if hi is None else hi
        else:
            vmin = dmin if lo is None else lo
            vmax = dmax if hi is None else hi
    else:
        vmin, vmax = lo, hi
    span = max(1e-6, vmax - vmin)

    pad = max(0, width - len(sample))
    zero_row = int(round((vmax - 0.0) / span * (height - 1))) if zero_line else -1

    # Map each value to row index 0 (top) .. height-1 (bottom)
    val_rows = [
        max(0, min(height - 1, int(round((vmax - v) / span * (height - 1)))))
        for v in sample
    ]

    out = Text()
    for r in range(height):
        if r > 0:
            out.append("\n")
        # Y-axis label on top, zero/mid, and bottom rows
        if r == 0:
            lbl = f"{vmax:+5.2f} ┤" if zero_line else f"{vmax:5.1f} ┤"
        elif r == height - 1:
            lbl = f"{vmin:+5.2f} ┤" if zero_line else f"{vmin:5.1f} ┤"
        elif zero_line and r == zero_row:
            lbl = " 0.00 ┼"
        elif not zero_line and r == height // 2:
            mid = 0.5 * (vmin + vmax)
            lbl = f"{mid:5.1f} ┤"
        else:
            lbl = "      │"
        out.append(lbl, style="dim")

        if pad > 0:
            if zero_line and r == zero_row:
                out.append("┄" * pad, style="dim")
            else:
                out.append(" " * pad)

        for idx, vr in enumerate(val_rows):
            v = sample[idx]
            ev = ev_sample[idx] if idx < len(ev_sample) else None
            if r == 0 and ev == "cpu_ko":
                out.append("▲", style="bold green")
                continue
            if r == height - 1 and ev == "agent_ko":
                out.append("▼", style="bold red")
                continue

            if line_style is not None:
                if r == vr:
                    out.append("●", style=f"bold {line_style}")
                elif r > vr:
                    out.append("▒", style=line_style)
                else:
                    out.append(" ")
            else:
                st = pos_style if v >= 0.0 else neg_style
                if r == vr:
                    out.append("█", style=f"bold {st}")
                elif zero_line and ((vr < r < zero_row) or (zero_row < r < vr)):
                    out.append("▒", style=st)
                elif zero_line and r == zero_row:
                    out.append("┄", style="dim")
                else:
                    out.append(" ")
    return out


def _render_stick_grid(
    positions: tuple[tuple[float, float], ...],
    probs: list[float],
    chosen_idx: int,
    size: int = 5,
    color: str = "cyan",
) -> Text:
    """Render stick probability mass onto a compact `size x size` Unicode grid."""
    grid_prob = [[0.0 for _ in range(size)] for _ in range(size)]
    grid_chosen = [[False for _ in range(size)] for _ in range(size)]
    for idx, (sx, sy) in enumerate(positions):
        col = max(0, min(size - 1, int(round(sx * (size - 1)))))
        row = max(0, min(size - 1, int(round((1.0 - sy) * (size - 1)))))
        p = probs[idx] if idx < len(probs) else 0.0
        if p > grid_prob[row][col]:
            grid_prob[row][col] = p
        if idx == chosen_idx:
            grid_chosen[row][col] = True

    max_p = max(0.05, max(probs) if probs else 0.05)
    out = Text()
    for r in range(size):
        if r > 0:
            out.append("\n")
        for c in range(size):
            if c > 0:
                out.append(" ")
            if grid_chosen[r][c]:
                out.append("◉", style=f"bold bright_white on {color}")
            else:
                p = grid_prob[r][c]
                if p <= 0.0:
                    out.append(" ", style="dim")
                else:
                    norm = math.sqrt(min(1.0, p / max_p))
                    ch = _HEAT_CHARS[int(round(norm * (len(_HEAT_CHARS) - 1)))]
                    out.append(ch, style=color if norm > 0.35 else "dim")
    return out


class TerminalHud:
    """Flicker-free Rich terminal HUD for live Actor & Critic visualization."""

    def __init__(self, refresh_hz: float = 12.0, bucket_steps: int = 12) -> None:
        self._min_interval = 1.0 / max(1.0, refresh_hz)
        self._bucket_steps = max(1, int(bucket_steps))  # 12 steps @ 30Hz = 0.4s/col (~24s window)
        self._last_render = 0.0
        self._meta: dict[str, Any] = {}
        self._game = 1
        self._total_games = 1
        self._val_hist: deque[float] = deque(maxlen=60)
        self._ent_hist: deque[float] = deque(maxlen=60)
        self._event_hist: deque[str | None] = deque(maxlen=60)
        self._bucket_vals: list[float] = []
        self._bucket_ents: list[float] = []
        self._bucket_event: str | None = None
        self._val_ema: float | None = None
        self._ent_ema: float | None = None
        self._live = Live(
            Panel("Waiting for Slippi Dolphin to enter match...", title="Melee RL Live HUD"),
            refresh_per_second=int(max(4, refresh_hz)),
            transient=False,
        )
        self._live.start()

    def publish(self, payload: dict[str, Any]) -> None:
        msg_type = payload.get("type")
        if msg_type == "meta":
            self._meta = dict(payload)
            return
        if msg_type == "reset":
            self._game = int(payload.get("game", 1))
            self._total_games = int(payload.get("total_games", 1))
            self._val_hist.clear()
            self._ent_hist.clear()
            self._event_hist.clear()
            self._bucket_vals.clear()
            self._bucket_ents.clear()
            self._bucket_event = None
            self._val_ema = None
            self._ent_ema = None
            return
        if msg_type != "step":
            return

        val = float(payload["value"])
        ent = float(payload["ent_total"])
        ev = payload.get("event")

        self._val_ema = val if self._val_ema is None else (0.3 * val + 0.7 * self._val_ema)
        self._ent_ema = ent if self._ent_ema is None else (0.3 * ent + 0.7 * self._ent_ema)

        self._bucket_vals.append(val)
        self._bucket_ents.append(ent)
        if ev:
            self._bucket_event = str(ev)

        if len(self._bucket_vals) >= self._bucket_steps:
            self._val_hist.append(sum(self._bucket_vals) / len(self._bucket_vals))
            self._ent_hist.append(sum(self._bucket_ents) / len(self._bucket_ents))
            self._event_hist.append(self._bucket_event)
            self._bucket_vals.clear()
            self._bucket_ents.clear()
            self._bucket_event = None

        now = time.perf_counter()
        if now - self._last_render < self._min_interval and not ev:
            return
        self._last_render = now
        self._live.update(self._build_renderable(payload))

    def _build_renderable(self, d: dict[str, Any]) -> Panel:
        p1_stk = "●" * int(d["p1_stocks"]) + "○" * max(0, 4 - int(d["p1_stocks"]))
        p2_stk = "●" * int(d["p2_stocks"]) + "○" * max(0, 4 - int(d["p2_stocks"]))
        secs = max(0, int(d.get("frame", 0)) // 60)
        clock = f"{secs // 60}:{secs % 60:02d}"

        score = Table.grid(expand=True)
        score.add_column(justify="left", ratio=2)
        score.add_column(justify="center", ratio=1)
        score.add_column(justify="right", ratio=2)

        p1_act_style = "bold red" if d.get("p1_offstage") else "dim"
        p2_act_style = "bold red" if d.get("p2_offstage") else "dim"
        p1_tag = f"{d['p1_action']}{' [OFFSTAGE]' if d.get('p1_offstage') else ''}"
        p2_tag = f"{d['p2_action']}{' [OFFSTAGE]' if d.get('p2_offstage') else ''}"

        left_p = Text.assemble(
            ("Fox (Agent)  ", "bold cyan"),
            (f"{p1_stk}  ", "cyan"),
            (f"{d['p1_pct']:.0f}%\n", "bold white"),
            (p1_tag, p1_act_style),
        )
        mid_p = Text.assemble(
            (f"{clock}\n", "bold white"),
            (f"Game {self._game}/{self._total_games}", "dim"),
        )
        right_p = Text.assemble(
            (f"{d['p2_pct']:.0f}%  ", "bold white"),
            (f"{p2_stk}  ", "red"),
            (f"CPU Lv{self._meta.get('cpu_level', '?')}\n", "bold red"),
            (p2_tag, p2_act_style),
        )
        score.add_row(left_p, mid_p, right_p)

        # Include in-progress bucket mean as rightmost live point
        val_series = list(self._val_hist)
        ent_series = list(self._ent_hist)
        ev_series = list(self._event_hist)
        if self._bucket_vals:
            val_series.append(sum(self._bucket_vals) / len(self._bucket_vals))
            ent_series.append(sum(self._bucket_ents) / len(self._bucket_ents))
            ev_series.append(self._bucket_event)

        val_disp = self._val_ema if self._val_ema is not None else float(d["value"])
        val_style = "bold green" if val_disp >= 0 else "bold red"
        ent_disp = self._ent_ema if self._ent_ema is not None else float(d["ent_total"])
        eff = math.exp(ent_disp)
        win_sec = int(round(60 * (self._bucket_steps / 30.0)))

        critic_header = Text.assemble(
            ("Critic V(s): ", "bold"),
            (f"{val_disp:+.3f}  ", val_style),
            (
                f"(min {min(val_series):+.2f} / max {max(val_series):+.2f} · ~{win_sec}s window)  ",
                "dim",
            ),
            ("▲ CPU KO  ", "green"),
            ("▼ Agent KO", "red"),
        )
        critic_chart = _render_multi_row_chart(
            val_series,
            events=ev_series,
            width=60,
            height=7,
            zero_line=True,
            pos_style="green",
            neg_style="red",
        )
        critic_panel = Panel(
            Group(critic_header, critic_chart),
            title="Critic Value V(s)",
            border_style="blue",
        )

        ent_header = Text.assemble(
            ("Entropy H(s): ", "bold"),
            (f"{ent_disp:.2f}  ", "bold magenta"),
            (
                f"(~{eff:.1f} eff acts · main {d['ent_main']:.2f} | c {d['ent_c']:.2f} | btn {d['ent_btn']:.2f})",
                "dim",
            ),
        )
        ent_chart = _render_multi_row_chart(
            ent_series,
            width=60,
            height=4,
            lo=0.0,
            hi=6.24,
            zero_line=False,
            line_style="magenta",
        )
        ent_panel = Panel(
            Group(ent_header, ent_chart),
            title="Policy Entropy H(s)",
            border_style="magenta",
        )

        # Buttons panel
        a_main, a_c, a_btn = d["action"]
        btn_probs = d["btn_probs"]
        btn_tbl = Table.grid(padding=(0, 1))
        bar_w = 18
        for i, label in enumerate(BUTTON_LABELS):
            p = float(btn_probs[i])
            filled = int(round(p * bar_w))
            bar = "█" * filled + "░" * (bar_w - filled)
            marker = "▶" if i == a_btn else " "
            st = f"bold {_BTN_STYLES[i]}" if i == a_btn else _BTN_STYLES[i]
            btn_tbl.add_row(
                Text(f"{marker}{label:>4s}", style=st),
                Text(bar, style=st),
                Text(f"{p * 100:5.1f}%", style="bold white" if i == a_btn else "dim"),
            )

        # Stick grids
        ar_tag = f" | btn={BUTTON_LABELS[a_btn]}" if self._meta.get("autoregressive") else ""
        main_panel = Panel(
            _render_stick_grid(MAIN_STICK_POSITIONS, d["main_probs"], a_main, size=5, color="cyan"),
            title=f"Main{ar_tag}",
            border_style="cyan",
            padding=(0, 1),
        )
        c_panel = Panel(
            _render_stick_grid(C_STICK_POSITIONS, d["c_probs"], a_c, size=3, color="yellow"),
            title="C-Stick",
            border_style="yellow",
            padding=(1, 2),
        )

        arch = "Autoregressive" if self._meta.get("autoregressive") else "Independent"
        mode = "Deterministic" if self._meta.get("deterministic") else "Stochastic"
        step_str = (
            f"{int(self._meta.get('trained_step', 0)):,}"
            if isinstance(self._meta.get("trained_step"), int)
            else str(self._meta.get("trained_step", "?"))
        )
        subtitle = f"{self._meta.get('checkpoint', '')} · step {step_str} · {arch} · {mode}"

        ctrl_row = Table.grid(expand=True, padding=(0, 1))
        ctrl_row.add_column(ratio=3)
        ctrl_row.add_column(ratio=1)
        ctrl_row.add_column(ratio=1)
        ctrl_row.add_row(
            Panel(btn_tbl, title="Buttons", border_style="green"),
            main_panel,
            c_panel,
        )

        body = Group(score, critic_panel, ent_panel, ctrl_row)
        return Panel(
            body,
            title="Melee RL — Live Actor & Critic HUD",
            subtitle=subtitle,
            border_style="bright_blue",
        )

    def close(self) -> None:
        self._live.stop()


_HUD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Melee RL — Live Model &amp; Critic HUD</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #131a26;
    --border: #233046;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --cyan: #38bdf8;
    --green: #4ade80;
    --red: #f87171;
    --amber: #fbbf24;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 14px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif;
  }
  .wrap { max-width: 900px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 14px;
  }
  .header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
  }
  .title { font-size: 15px; font-weight: 700; letter-spacing: 0.2px; }
  .badges { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
  .badge {
    font-size: 11px;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 999px;
    background: #1d2738;
    color: var(--cyan);
    border: 1px solid #2b3a54;
  }
  .badge.live { color: var(--green); border-color: #1f4d35; background: #10261c; }
  .badge.wait { color: var(--amber); border-color: #4d3e1f; background: #262010; }
  .scoreboard {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    align-items: center;
    gap: 12px;
  }
  .player { display: flex; flex-direction: column; gap: 4px; }
  .player.right { text-align: right; align-items: flex-end; }
  .p-name { font-size: 12px; color: var(--muted); font-weight: 600; text-transform: uppercase; }
  .p-pct { font-size: 32px; font-weight: 800; font-variant-numeric: tabular-nums; line-height: 1; }
  .stocks { display: flex; gap: 5px; margin-top: 2px; }
  .dot {
    width: 11px; height: 11px; border-radius: 50%;
    background: var(--cyan); box-shadow: 0 0 6px rgba(56,189,248,0.5);
  }
  .dot.opp { background: var(--red); box-shadow: 0 0 6px rgba(248,113,113,0.5); }
  .dot.lost { background: #253145; box-shadow: none; }
  .action-tag {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    color: var(--muted);
    background: #0e141f;
    padding: 2px 7px;
    border-radius: 6px;
    border: 1px solid #1f2b3f;
    display: inline-block;
    white-space: nowrap;
    max-width: 100%;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .action-tag.offstage { color: var(--red); border-color: #5c2626; }
  .center-meta { text-align: center; }
  .clock { font-size: 18px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .sub { font-size: 11px; color: var(--muted); margin-top: 2px; }

  .controller-grid {
    display: grid;
    grid-template-columns: 215px 185px 1fr;
    gap: 14px;
    align-items: start;
  }
  @media (max-width: 720px) {
    .controller-grid { grid-template-columns: 1fr; }
  }
  .stick-box { display: flex; flex-direction: column; align-items: center; gap: 6px; }
  .section-label {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    width: 100%;
    height: 22px;
    white-space: nowrap;
    overflow: hidden;
    margin-bottom: 4px;
  }
  .cond-pill {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-variant-numeric: tabular-nums;
    font-size: 10px;
    color: var(--purple);
    background: #1f1933;
    border: 1px solid #3c2f66;
    padding: 1px 6px;
    border-radius: 999px;
    text-transform: none;
    letter-spacing: 0;
    white-space: nowrap;
    min-width: 66px;
    text-align: center;
  }
  .btn-list { display: flex; flex-direction: column; gap: 7px; }
  .btn-row {
    display: grid;
    grid-template-columns: 46px 1fr 48px;
    align-items: center;
    gap: 8px;
    font-size: 12px;
  }
  .btn-key {
    font-weight: 700;
    text-align: center;
    padding: 3px 0;
    border-radius: 6px;
    background: #1a2333;
    border: 1px solid #2b3952;
  }
  .btn-key.active {
    background: #243248;
    border-color: #ffffff;
    box-shadow: 0 0 8px rgba(255,255,255,0.35);
  }
  .bar-track {
    height: 14px;
    background: #0d131d;
    border: 1px solid #1e2a3d;
    border-radius: 7px;
    overflow: hidden;
  }
  .bar-fill { height: 100%; width: 0%; border-radius: 7px; }
  .pct-val {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    text-align: right;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .charts-grid {
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .chart-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 6px;
  }
  .big-metric {
    font-size: 20px;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
  }
  .mini-stats {
    display: flex;
    gap: 10px;
    font-size: 11px;
    color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    margin-top: 5px;
  }
  canvas { display: block; }
</style>
</head>
<body>
<div class="wrap">
  <div class="card header">
    <div>
      <div class="title">Melee RL — Live Actor &amp; Critic Telemetry</div>
      <div class="sub" id="ckpt-info">Waiting for watch.py stream...</div>
    </div>
    <div class="badges">
      <span class="badge wait" id="conn-badge">CONNECTING</span>
      <span class="badge" id="arch-badge">—</span>
      <span class="badge" id="mode-badge">—</span>
    </div>
  </div>

  <div class="card scoreboard">
    <div class="player">
      <div class="p-name">Fox (Agent)</div>
      <div class="p-pct" id="p1-pct">0%</div>
      <div class="stocks" id="p1-stocks"></div>
      <div style="margin-top:4px;"><span class="action-tag" id="p1-act">STANDING</span></div>
    </div>
    <div class="center-meta">
      <div class="clock" id="game-clock">0:00</div>
      <div class="sub" id="game-num">Game 1</div>
    </div>
    <div class="player right">
      <div class="p-name" id="p2-name">Fox (CPU)</div>
      <div class="p-pct" id="p2-pct">0%</div>
      <div class="stocks" id="p2-stocks"></div>
      <div style="margin-top:4px;"><span class="action-tag" id="p2-act">STANDING</span></div>
    </div>
  </div>

  <div class="card">
    <div class="controller-grid">
      <div class="stick-box">
        <div class="section-label">
          <span>Main Stick (17)</span>
          <span class="cond-pill" id="main-cond" style="display:none;"></span>
        </div>
        <canvas id="main-canvas" width="190" height="190"></canvas>
      </div>
      <div class="stick-box">
        <div class="section-label">
          <span>C-Stick (5)</span>
          <span class="cond-pill" id="c-cond" style="display:none;"></span>
        </div>
        <canvas id="c-canvas" width="145" height="145"></canvas>
      </div>
      <div>
        <div class="section-label">
          <span>Button Policy (6)</span>
          <span id="chosen-summary" style="font-family:monospace;color:var(--text);">—</span>
        </div>
        <div class="btn-list" id="btn-list"></div>
      </div>
    </div>
  </div>

  <div class="charts-grid">
    <div class="card">
      <div class="chart-head">
        <span class="section-label" style="width:auto;margin:0;">Critic Value V(s) · 30s window</span>
        <span class="big-metric" id="val-now">0.000</span>
      </div>
      <canvas id="val-canvas" width="840" height="220" style="width:100%;height:220px;"></canvas>
      <div class="mini-stats">
        <span id="val-range">min/max: —</span>
        <span style="color:var(--green);">| CPU KO</span>
        <span style="color:var(--red);">| Agent KO</span>
      </div>
    </div>

    <div class="card">
      <div class="chart-head">
        <span class="section-label" style="width:auto;margin:0;">Policy Entropy H(s) · 30s window</span>
        <span class="big-metric" id="ent-now">0.00</span>
      </div>
      <canvas id="ent-canvas" width="840" height="150" style="width:100%;height:150px;"></canvas>
      <div class="mini-stats" id="ent-breakdown">
        <span>eff actions: —</span>
      </div>
    </div>
  </div>
</div>

<script>
const MAIN_POS = __MAIN_POS__;
const C_POS = __C_POS__;
const BTN_LABELS = __BTN_LABELS__;
const BTN_COLORS = {
  "None": "#64748b",
  "A": "#22c55e",
  "B": "#ef4444",
  "Y": "#cbd5e1",
  "Z": "#a855f7",
  "L": "#94a3b8"
};

const MAX_HIST = 900; // ~30 seconds at 30 Hz
let valHist = [];
let entHist = [];
let eventHist = []; // null | "cpu_ko" | "agent_ko"
let valEma = null;
let entEma = null;
let mainProbsEma = null;
let cProbsEma = null;
let btnProbsEma = null;
let meta = {};

function emaArray(prev, next, alpha) {
  if (!prev || prev.length !== next.length) return next.slice();
  const out = new Array(next.length);
  for (let i = 0; i < next.length; i++) {
    out[i] = alpha * next[i] + (1 - alpha) * prev[i];
  }
  return out;
}

// Build button bars once
const btnListEl = document.getElementById("btn-list");
const btnEls = BTN_LABELS.map((label, idx) => {
  const row = document.createElement("div");
  row.className = "btn-row";
  const key = document.createElement("div");
  key.className = "btn-key";
  key.textContent = label;
  key.style.color = BTN_COLORS[label];
  const track = document.createElement("div");
  track.className = "bar-track";
  const fill = document.createElement("div");
  fill.className = "bar-fill";
  fill.style.background = BTN_COLORS[label];
  track.appendChild(fill);
  const pct = document.createElement("div");
  pct.className = "pct-val";
  pct.textContent = "0.0%";
  row.append(key, track, pct);
  btnListEl.appendChild(row);
  return { key, fill, pct };
});

function renderStocks(el, count, isOpp) {
  let html = "";
  for (let i = 0; i < 4; i++) {
    const cls = i < count ? (isOpp ? "dot opp" : "dot") : "dot lost";
    html += `<span class="${cls}"></span>`;
  }
  el.innerHTML = html;
}

function drawStickGate(canvas, positions, probs, chosenIdx, accentColor, isCStick) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  const cx = w / 2, cy = h / 2;
  const R = Math.min(w, h) * 0.41;
  ctx.clearRect(0, 0, w, h);

  // Octagonal GameCube gate
  ctx.beginPath();
  for (let i = 0; i < 8; i++) {
    const a = (i * Math.PI) / 4;
    const x = cx + R * 1.08 * Math.cos(a);
    const y = cy - R * 1.08 * Math.sin(a);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.fillStyle = "#0c111b";
  ctx.fill();
  ctx.strokeStyle = "#2b3b56";
  ctx.lineWidth = 2;
  ctx.stroke();

  // Crosshair + inner ring
  ctx.strokeStyle = "#1b2638";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy);
  ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R);
  ctx.stroke();
  if (!isCStick) {
    ctx.beginPath();
    ctx.arc(cx, cy, R * 0.5, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Vector from center to chosen position
  if (chosenIdx >= 0 && chosenIdx < positions.length) {
    const [sx, sy] = positions[chosenIdx];
    const px = cx + (sx - 0.5) * 2 * R;
    const py = cy - (sy - 0.5) * 2 * R;
    ctx.strokeStyle = accentColor;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(px, py);
    ctx.stroke();
  }

  // Probability dots (fixed scale so dots don't strobe when maxP fluctuates)
  const scaleMax = isCStick ? 0.65 : 0.45;
  for (let i = 0; i < positions.length; i++) {
    const [sx, sy] = positions[i];
    const px = cx + (sx - 0.5) * 2 * R;
    const py = cy - (sy - 0.5) * 2 * R;
    const p = probs[i] || 0;
    const norm = Math.sqrt(Math.min(1.0, p / scaleMax));
    const r = 3.5 + norm * (isCStick ? 12.5 : 10.0);

    ctx.beginPath();
    ctx.arc(px, py, r, 0, Math.PI * 2);
    ctx.fillStyle = isCStick
      ? `rgba(251, 191, 36, ${0.14 + 0.82 * norm})`
      : `rgba(56, 189, 248, ${0.14 + 0.82 * norm})`;
    ctx.fill();

    if (i === chosenIdx) {
      ctx.beginPath();
      ctx.arc(px, py, Math.max(r + 2.5, 8.5), 0, Math.PI * 2);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }
}

function drawValueChart() {
  const canvas = document.getElementById("val-canvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  ctx.fillStyle = "#0c111b";
  ctx.fillRect(0, 0, w, h);
  if (valHist.length < 2) return;

  const minV = Math.min(-0.25, ...valHist);
  const maxV = Math.max(0.25, ...valHist);
  const span = Math.max(0.1, maxV - minV);
  const padY = 12;
  const toY = (v) => padY + ((maxV - v) / span) * (h - 2 * padY);
  const toX = (i) => (i / (MAX_HIST - 1)) * w;
  const offset = MAX_HIST - valHist.length;

  // Zero baseline
  const y0 = toY(0);
  ctx.strokeStyle = "#2b3b56";
  ctx.setLineDash([4, 4]);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, y0); ctx.lineTo(w, y0);
  ctx.stroke();
  ctx.setLineDash([]);

  // Stock event vertical ticks
  for (let i = 0; i < eventHist.length; i++) {
    const ev = eventHist[i];
    if (!ev) continue;
    const x = toX(i + offset);
    ctx.strokeStyle = ev === "cpu_ko" ? "rgba(74, 222, 128, 0.75)" : "rgba(248, 113, 113, 0.75)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x, 0); ctx.lineTo(x, h);
    ctx.stroke();
  }

  // Value curve
  ctx.beginPath();
  for (let i = 0; i < valHist.length; i++) {
    const x = toX(i + offset);
    const y = toY(valHist[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  const latest = valHist[valHist.length - 1];
  ctx.strokeStyle = latest >= 0 ? "#4ade80" : "#f87171";
  ctx.lineWidth = 2.2;
  ctx.stroke();

  document.getElementById("val-range").textContent =
    `min ${Math.min(...valHist).toFixed(2)} / max ${Math.max(...valHist).toFixed(2)}`;
}

function drawEntropyChart() {
  const canvas = document.getElementById("ent-canvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  ctx.fillStyle = "#0c111b";
  ctx.fillRect(0, 0, w, h);
  if (entHist.length < 2) return;

  const maxH = 6.24;
  const padY = 10;
  const toY = (v) => padY + ((maxH - v) / maxH) * (h - 2 * padY);
  const toX = (i) => (i / (MAX_HIST - 1)) * w;
  const offset = MAX_HIST - entHist.length;

  // Guide lines at H=2, 4, 6
  ctx.strokeStyle = "#1c273b";
  ctx.lineWidth = 1;
  ctx.font = "10px monospace";
  ctx.fillStyle = "#5a6b85";
  for (const g of [2, 4, 6]) {
    const yg = toY(g);
    ctx.beginPath(); ctx.moveTo(0, yg); ctx.lineTo(w, yg); ctx.stroke();
    ctx.fillText(g.toFixed(0), 4, yg - 2);
  }

  ctx.beginPath();
  for (let i = 0; i < entHist.length; i++) {
    const x = toX(i + offset);
    const y = toY(entHist[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = "#a78bfa";
  ctx.lineWidth = 2.2;
  ctx.stroke();
}

function applyMeta(m) {
  meta = m;
  document.getElementById("ckpt-info").textContent =
    `${m.checkpoint} · step ${Number(m.trained_step || 0).toLocaleString()} · vs CPU Lv${m.cpu_level}`;
  document.getElementById("arch-badge").textContent =
    m.autoregressive ? "Autoregressive (btn→main→c)" : "Independent Heads";
  document.getElementById("mode-badge").textContent =
    m.deterministic ? "Deterministic" : "Stochastic";
  document.getElementById("p2-name").textContent = `Fox (CPU Lv${m.cpu_level})`;
}

function handleFrame(d) {
  if (d.type === "meta") { applyMeta(d); return; }
  if (d.type === "reset") {
    valHist = [];
    entHist = [];
    eventHist = [];
    valEma = null;
    entEma = null;
    mainProbsEma = null;
    cProbsEma = null;
    btnProbsEma = null;
    document.getElementById("game-num").textContent = `Game ${d.game}/${d.total_games}`;
    return;
  }
  if (d.type !== "step") return;

  // Scoreboard
  document.getElementById("p1-pct").textContent = `${Math.round(d.p1_pct)}%`;
  document.getElementById("p2-pct").textContent = `${Math.round(d.p2_pct)}%`;
  renderStocks(document.getElementById("p1-stocks"), d.p1_stocks, false);
  renderStocks(document.getElementById("p2-stocks"), d.p2_stocks, true);

  const p1Act = document.getElementById("p1-act");
  p1Act.textContent = d.p1_offstage ? `${d.p1_action} · OFFSTAGE` : d.p1_action;
  p1Act.className = d.p1_offstage ? "action-tag offstage" : "action-tag";

  const p2Act = document.getElementById("p2-act");
  p2Act.textContent = d.p2_offstage ? `${d.p2_action} · OFFSTAGE` : d.p2_action;
  p2Act.className = d.p2_offstage ? "action-tag offstage" : "action-tag";

  const secs = Math.max(0, Math.floor((d.frame || 0) / 60));
  document.getElementById("game-clock").textContent =
    `${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, "0")}`;

  // Controller outputs
  const [aMain, aC, aBtn] = d.action;
  const chosenBtnLabel = BTN_LABELS[aBtn] || "?";
  const mainTag = String(aMain).padStart(2, "0");
  document.getElementById("chosen-summary").textContent =
    `${chosenBtnLabel.padEnd(4, " ")} · m#${mainTag} · c#${aC}`;

  if (meta.autoregressive) {
    const mc = document.getElementById("main-cond");
    mc.style.display = "inline-block";
    mc.textContent = `btn:${chosenBtnLabel}`;
    const cc = document.getElementById("c-cond");
    cc.style.display = "inline-block";
    cc.textContent = `${chosenBtnLabel}+#${mainTag}`;
  }

  btnProbsEma = emaArray(btnProbsEma, d.btn_probs, 0.35);
  mainProbsEma = emaArray(mainProbsEma, d.main_probs, 0.35);
  cProbsEma = emaArray(cProbsEma, d.c_probs, 0.35);

  for (let i = 0; i < btnEls.length; i++) {
    const p = (btnProbsEma[i] || 0) * 100;
    btnEls[i].fill.style.width = `${p.toFixed(1)}%`;
    btnEls[i].pct.textContent = `${p.toFixed(1)}%`;
    btnEls[i].key.className = i === aBtn ? "btn-key active" : "btn-key";
  }

  drawStickGate(document.getElementById("main-canvas"), MAIN_POS, mainProbsEma, aMain, "#38bdf8", false);
  drawStickGate(document.getElementById("c-canvas"), C_POS, cProbsEma, aC, "#fbbf24", true);

  // Critic & Entropy histories (lightly smoothed for readability)
  valEma = valEma === null ? d.value : (0.25 * d.value + 0.75 * valEma);
  entEma = entEma === null ? d.ent_total : (0.25 * d.ent_total + 0.75 * entEma);
  valHist.push(valEma);
  entHist.push(entEma);
  eventHist.push(d.event || null);
  if (valHist.length > MAX_HIST) {
    valHist.shift();
    entHist.shift();
    eventHist.shift();
  }

  const valEl = document.getElementById("val-now");
  valEl.textContent = (valEma >= 0 ? "+" : "") + valEma.toFixed(3);
  valEl.style.color = valEma >= 0 ? "var(--green)" : "var(--red)";

  document.getElementById("ent-now").textContent = entEma.toFixed(2);
  document.getElementById("ent-breakdown").innerHTML =
    `<span>eff: ~${Math.exp(d.ent_total).toFixed(1)} acts</span>` +
    `<span>main ${d.ent_main.toFixed(2)}</span>` +
    `<span>c ${d.ent_c.toFixed(2)}</span>` +
    `<span>btn ${d.ent_btn.toFixed(2)}</span>`;

  drawValueChart();
  drawEntropyChart();
}

const badge = document.getElementById("conn-badge");
const es = new EventSource("/events");
es.onopen = () => { badge.textContent = "LIVE"; badge.className = "badge live"; };
es.onerror = () => { badge.textContent = "RECONNECTING"; badge.className = "badge wait"; };
es.onmessage = (ev) => {
  try { handleFrame(JSON.parse(ev.data)); } catch (_) {}
};
</script>
</body>
</html>
"""


def _render_html() -> bytes:
    html = (
        _HUD_HTML.replace("__MAIN_POS__", json.dumps(MAIN_STICK_POSITIONS))
        .replace("__C_POS__", json.dumps(C_STICK_POSITIONS))
        .replace("__BTN_LABELS__", json.dumps(BUTTON_LABELS))
    )
    return html.encode("utf-8")


class LiveHudServer:
    """Lightweight non-blocking SSE server for real-time Actor/Critic visualization."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.host = host
        self.port = port
        self._html_bytes = _render_html()
        self._lock = threading.Lock()
        self._clients: list[queue.Queue[str]] = []
        self._meta_msg: str | None = None
        self._history: deque[str] = deque(maxlen=120)
        self._closed = False

        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return  # silence per-request stdout noise

            def do_GET(self) -> None:  # noqa: N802
                if self.path in ("/", "/index.html"):
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(server_ref._html_bytes)))
                    self.end_headers()
                    self.wfile.write(server_ref._html_bytes)
                    return

                if self.path == "/events":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()

                    q: queue.Queue[str] = queue.Queue(maxsize=4)
                    with server_ref._lock:
                        meta_msg = server_ref._meta_msg
                        hist_copy = list(server_ref._history)
                        server_ref._clients.append(q)

                    try:
                        if meta_msg is not None:
                            self.wfile.write(f"data: {meta_msg}\n\n".encode("utf-8"))
                        for past in hist_copy:
                            self.wfile.write(f"data: {past}\n\n".encode("utf-8"))
                        self.wfile.flush()

                        while not server_ref._closed:
                            try:
                                msg = q.get(timeout=0.5)
                            except queue.Empty:
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                                continue
                            self.wfile.write(f"data: {msg}\n\n".encode("utf-8"))
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    finally:
                        with server_ref._lock:
                            if q in server_ref._clients:
                                server_ref._clients.remove(q)
                    return

                self.send_error(HTTPStatus.NOT_FOUND)

        self._httpd = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._httpd.daemon_threads = True
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def open_browser(self) -> None:
        try:
            webbrowser.open(self.url)
        except Exception:
            pass

    def publish(self, payload: dict[str, Any]) -> None:
        """Broadcast a JSON telemetry packet without ever blocking the caller."""
        raw = json.dumps(payload, separators=(",", ":"))
        msg_type = payload.get("type")
        with self._lock:
            if msg_type == "meta":
                self._meta_msg = raw
            elif msg_type == "reset":
                self._history.clear()
                self._history.append(raw)
            else:
                self._history.append(raw)
            clients = list(self._clients)

        for q in clients:
            try:
                q.put_nowait(raw)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(raw)
                except queue.Full:
                    pass

    def close(self) -> None:
        self._closed = True
        try:
            self._httpd.shutdown()
            self._httpd.server_close()
        except Exception:
            pass

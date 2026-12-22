"""Anchored Bradley-Terry MLE, Bootstrap 95% CIs, Online Elo, and JSONL Match Ledger."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Tuple

import numpy as np
from scipy.optimize import minimize

ELO_SCALE = 400.0 / math.log(10.0)


@dataclass
class MatchRecord:
    """Single completed Melee match record."""

    player_a: str
    player_b: str
    winner: str  # player_a, player_b, or "DRAW"
    stocks_a: int
    stocks_b: int
    damage_a: float
    damage_b: float
    frames: int
    stage: str = "FINAL_DESTINATION"
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()

    @property
    def score_a(self) -> float:
        if self.winner == self.player_a:
            return 1.0
        if self.winner == self.player_b:
            return 0.0
        return 0.5


class MatchLedger:
    """Append-only JSONL ledger storing all calibration and evaluation matches."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: MatchRecord) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(record)) + "\n")

    def append_many(self, records: Iterable[MatchRecord]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(asdict(rec)) + "\n")

    def load(self) -> List[MatchRecord]:
        if not self.path.exists():
            return []
        records: List[MatchRecord] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(MatchRecord(**json.loads(line)))
        return records


def expected_win_prob(elo_a: float, elo_b: float) -> float:
    """Standard logistic Elo expected score for player A against player B."""
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


def online_elo_update(
    elo_a: float, elo_b: float, score_a: float, k_factor: float = 32.0
) -> Tuple[float, float]:
    """Single-match online Elo update."""
    exp_a = expected_win_prob(elo_a, elo_b)
    delta = k_factor * (score_a - exp_a)
    return elo_a + delta, elo_b - delta


def fit_bradley_terry(
    matches: List[MatchRecord],
    fixed_anchors: Mapping[str, float] | None = None,
    l2_reg: float = 1e-3,
) -> Dict[str, float]:
    """Compute global Maximum Likelihood Elo ratings via the Bradley-Terry model.

    Parameters
    ----------
    matches:
        List of completed matches.
    fixed_anchors:
        Dict of `{player_name: fixed_elo}` whose ratings are held constant
        (e.g., `{"cpu:1": 800.0}` for bot calibration, or all calibrated CPU
        levels when rating agent checkpoints).
    l2_reg:
        Small L2 penalty in log-strength space around the anchor mean so
        undefeated or winless players have finite, well-behaved ratings.
    """
    anchors = dict(fixed_anchors or {})
    players_set = set(anchors.keys())
    for m in matches:
        players_set.add(m.player_a)
        players_set.add(m.player_b)

    if not players_set:
        return {}

    if not anchors:
        # Anchor the first sorted player at 1000.0 if none provided
        first = sorted(players_set)[0]
        anchors[first] = 1000.0

    free_players = sorted(p for p in players_set if p not in anchors)
    if not free_players:
        return dict(anchors)

    anchor_mean = float(np.mean(list(anchors.values())))
    all_players = sorted(players_set)
    idx_map = {p: i for i, p in enumerate(all_players)}
    free_indices = np.array([idx_map[p] for p in free_players], dtype=np.int64)

    # Pre-encode match arrays for fast vectorized objective/gradient
    a_idx = np.array([idx_map[m.player_a] for m in matches], dtype=np.int64)
    b_idx = np.array([idx_map[m.player_b] for m in matches], dtype=np.int64)
    y = np.array([m.score_a for m in matches], dtype=np.float64)

    base_strength = np.zeros(len(all_players), dtype=np.float64)
    for p, elo in anchors.items():
        base_strength[idx_map[p]] = (elo - anchor_mean) / ELO_SCALE

    def neg_log_lik_and_grad(theta_free: np.ndarray) -> Tuple[float, np.ndarray]:
        s = base_strength.copy()
        s[free_indices] = theta_free

        if len(matches) == 0:
            nll = 0.5 * l2_reg * float(np.sum(theta_free**2))
            grad = l2_reg * theta_free
            return nll, grad

        diff = np.clip(s[a_idx] - s[b_idx], -30.0, 30.0)
        # Stable log-sigmoid: log(1 + exp(-diff)) = softplus(-diff)
        p = 1.0 / (1.0 + np.exp(-diff))
        # Binary cross-entropy: -[y * log(p) + (1-y) * log(1-p)]
        # = log(1 + exp(diff)) - y * diff
        log_1p_exp = np.logaddexp(0.0, diff)
        nll = float(np.sum(log_1p_exp - y * diff)) + 0.5 * l2_reg * float(
            np.sum(theta_free**2)
        )

        # Gradient w.r.t. s
        err = p - y  # d/d(diff) = p - y
        grad_all = np.zeros(len(all_players), dtype=np.float64)
        np.add.at(grad_all, a_idx, err)
        np.add.at(grad_all, b_idx, -err)
        grad_free = grad_all[free_indices] + l2_reg * theta_free
        return nll, grad_free

    x0 = np.zeros(len(free_players), dtype=np.float64)
    res = minimize(
        neg_log_lik_and_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
    )

    ratings = dict(anchors)
    for i, p in enumerate(free_players):
        ratings[p] = float(anchor_mean + res.x[i] * ELO_SCALE)
    return ratings


def bootstrap_elo_ci(
    matches: List[MatchRecord],
    fixed_anchors: Mapping[str, float] | None = None,
    n_boot: int = 500,
    seed: int = 42,
    l2_reg: float = 1e-3,
) -> Dict[str, Tuple[float, float, float]]:
    """Return `{player: (point_elo, ci_low_95, ci_high_95)}` via nonparametric bootstrap."""
    point = fit_bradley_terry(matches, fixed_anchors=fixed_anchors, l2_reg=l2_reg)
    if not matches or n_boot <= 0:
        return {p: (r, r, r) for p, r in point.items()}

    rng = np.random.default_rng(seed)
    n = len(matches)
    samples: Dict[str, List[float]] = {p: [] for p in point}

    for _ in range(n_boot):
        indices = rng.integers(0, n, size=n)
        resampled = [matches[i] for i in indices]
        r_boot = fit_bradley_terry(
            resampled, fixed_anchors=fixed_anchors, l2_reg=l2_reg
        )
        for p in point:
            samples[p].append(r_boot.get(p, point[p]))

    result: Dict[str, Tuple[float, float, float]] = {}
    for p, r in point.items():
        lo, hi = np.percentile(samples[p], [2.5, 97.5])
        result[p] = (r, float(lo), float(hi))
    return result


def summarize_player_stats(
    matches: List[MatchRecord],
) -> Dict[str, Dict[str, float]]:
    """Compute per-player win rate, games played, average stock diff, and damage ratio."""
    stats: Dict[str, Dict[str, float]] = {}
    for m in matches:
        for side, me, opp, my_s, opp_s, my_d, opp_d in [
            (m.score_a, m.player_a, m.player_b, m.stocks_a, m.stocks_b, m.damage_a, m.damage_b),
            (1.0 - m.score_a, m.player_b, m.player_a, m.stocks_b, m.stocks_a, m.damage_b, m.damage_a),
        ]:
            s = stats.setdefault(
                me,
                {"games": 0.0, "wins": 0.0, "stock_diff_sum": 0.0, "dmg_dealt": 0.0, "dmg_taken": 0.0},
            )
            s["games"] += 1.0
            s["wins"] += side
            s["stock_diff_sum"] += float(my_s - opp_s)
            s["dmg_dealt"] += float(opp_d)
            s["dmg_taken"] += float(my_d)

    out: Dict[str, Dict[str, float]] = {}
    for p, s in stats.items():
        g = max(1.0, s["games"])
        out[p] = {
            "games": s["games"],
            "win_rate": s["wins"] / g,
            "avg_stock_diff": s["stock_diff_sum"] / g,
            "damage_ratio": (s["dmg_dealt"] + 1.0) / (s["dmg_taken"] + 1.0),
        }
    return out


def save_anchors(path: str | Path, anchors: Mapping[str, float]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(anchors), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_anchors(path: str | Path) -> Dict[str, float]:
    p = Path(path)
    if not p.exists():
        return {}
    return {k: float(v) for k, v in json.loads(p.read_text(encoding="utf-8")).items()}

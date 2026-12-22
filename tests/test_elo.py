"""Unit tests for Bradley-Terry MLE, Bootstrap 95% CIs, Online Elo, and MatchLedger."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from melee_rl.eval.elo import (
    MatchLedger,
    MatchRecord,
    bootstrap_elo_ci,
    expected_win_prob,
    fit_bradley_terry,
    online_elo_update,
    summarize_player_stats,
)


def test_online_elo_update_symmetry() -> None:
    r_a, r_b = online_elo_update(1000.0, 1000.0, 1.0, k_factor=32.0)
    assert np.isclose(r_a, 1016.0)
    assert np.isclose(r_b, 984.0)


def test_bradley_terry_recovers_true_elos() -> None:
    true_elos = {"cpu:1": 800.0, "cpu:3": 1000.0, "cpu:5": 1200.0, "agent:v1": 1100.0}
    rng = np.random.default_rng(123)
    players = list(true_elos.keys())
    matches = []

    for i in range(len(players)):
        for j in range(i + 1, len(players)):
            pa, pb = players[i], players[j]
            p_win = expected_win_prob(true_elos[pa], true_elos[pb])
            for _ in range(150):
                a_wins = rng.random() < p_win
                matches.append(
                    MatchRecord(
                        player_a=pa,
                        player_b=pb,
                        winner=pa if a_wins else pb,
                        stocks_a=2 if a_wins else 0,
                        stocks_b=0 if a_wins else 2,
                        damage_a=150.0,
                        damage_b=200.0,
                        frames=3600,
                    )
                )

    est = fit_bradley_terry(matches, fixed_anchors={"cpu:1": 800.0})
    assert np.isclose(est["cpu:1"], 800.0)
    for p, true_r in true_elos.items():
        assert abs(est[p] - true_r) < 40.0, f"{p}: est={est[p]:.1f}, true={true_r}"

    cis = bootstrap_elo_ci(matches, fixed_anchors={"cpu:1": 800.0}, n_boot=100, seed=7)
    elo_v1, lo, hi = cis["agent:v1"]
    assert lo < elo_v1 < hi


def test_match_ledger_roundtrip_and_stats(tmp_path: Path) -> None:
    ledger = MatchLedger(tmp_path / "ledger.jsonl")
    rec = MatchRecord(
        player_a="agent:v1",
        player_b="cpu:1",
        winner="agent:v1",
        stocks_a=3,
        stocks_b=0,
        damage_a=120.0,
        damage_b=380.0,
        frames=2400,
    )
    ledger.append(rec)
    loaded = ledger.load()
    assert len(loaded) == 1
    assert loaded[0].winner == "agent:v1"

    stats = summarize_player_stats(loaded)
    assert stats["agent:v1"]["win_rate"] == 1.0
    assert stats["agent:v1"]["avg_stock_diff"] == 3.0
    assert stats["cpu:1"]["avg_stock_diff"] == -3.0

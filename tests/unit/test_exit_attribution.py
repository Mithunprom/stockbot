"""Unit tests for H47 — src/analysis/exit_attribution.py.

Exercises compute_exit_attribution and strategy_exits_only with a small
fixture drawn from the real M3 v0.10.0 trade data (Nov 18 – Dec 9 2026).
"""

from __future__ import annotations

import math

import pytest

from src.analysis.exit_attribution import (
    ExitBucketStats,
    compute_exit_attribution,
    strategy_exits_only,
)

# ── Minimal M3 v0.10.0 fixture (subset of real trades) ───────────────────────
# Selected to cover all four live exit reasons and both P&L signs.

M3_FIXTURE = [
    # --- session_close wins ---
    {"id": 319, "ticker": "NVDA", "exit_reason": "session_close",  "pnl_usd": 184.53},
    {"id": 322, "ticker": "INTC", "exit_reason": "session_close",  "pnl_usd": 134.27},
    {"id": 323, "ticker": "KLAC", "exit_reason": "session_close",  "pnl_usd":  64.94},
    # --- session_close losses ---
    {"id": 316, "ticker": "AMD",  "exit_reason": "session_close",  "pnl_usd": -33.70},
    {"id": 329, "ticker": "WDC",  "exit_reason": "session_close",  "pnl_usd": -249.74},
    # --- take_profit wins ---
    {"id": 318, "ticker": "SMCI", "exit_reason": "take_profit",    "pnl_usd": 393.50},
    {"id": 347, "ticker": "CHTR", "exit_reason": "take_profit",    "pnl_usd": 503.96},
    # --- stop_loss losses ---
    {"id": 335, "ticker": "DDOG", "exit_reason": "stop_loss",      "pnl_usd": -529.13},
    {"id": 339, "ticker": "NFLX", "exit_reason": "stop_loss",      "pnl_usd": -229.16},
    # --- trailing_stop losses ---
    {"id": 314, "ticker": "AXON", "exit_reason": "trailing_stop",  "pnl_usd":  -52.21},
    {"id": 315, "ticker": "SNDK", "exit_reason": "trailing_stop",  "pnl_usd": -188.44},
    # --- IBR exits (should be excluded from strategy-only) ---
    {"id": 325, "ticker": "SNDK", "exit_reason": "integrity_broker_reconcile", "pnl_usd": 619.77},
    {"id": 331, "ticker": "COIN", "exit_reason": "integrity_broker_reconcile", "pnl_usd": -216.14},
    # --- open trade (pnl_usd is None) — must be skipped ---
    {"id": 353, "ticker": "SMCI", "exit_reason": None,              "pnl_usd": None},
]


# ── Helpers ──────────────────────────────────────────────────────────────────

def _stats(reason: str) -> ExitBucketStats:
    return compute_exit_attribution(M3_FIXTURE)[reason]


# ── Bucket correctness ────────────────────────────────────────────────────────

def test_session_close_win_rate():
    s = _stats("session_close")
    assert s.n == 5
    assert s.n_wins == 3
    assert s.n_losses == 2
    assert s.win_rate == pytest.approx(0.6, abs=1e-6)


def test_session_close_pf():
    s = _stats("session_close")
    gross_profit = 184.53 + 134.27 + 64.94
    gross_loss = 33.70 + 249.74
    assert s.gross_profit == pytest.approx(gross_profit, abs=0.01)
    assert s.gross_loss   == pytest.approx(gross_loss,   abs=0.01)
    assert s.profit_factor == pytest.approx(gross_profit / gross_loss, abs=0.001)


def test_take_profit_all_wins():
    s = _stats("take_profit")
    assert s.n == 2
    assert s.n_wins == 2
    assert s.n_losses == 0
    assert s.profit_factor == float("inf")
    assert s.win_rate == pytest.approx(1.0)


def test_stop_loss_all_losses():
    s = _stats("stop_loss")
    assert s.n == 2
    assert s.n_wins == 0
    assert s.n_losses == 2
    assert s.profit_factor == pytest.approx(0.0, abs=1e-9)
    assert s.max_loss == pytest.approx(-529.13, abs=0.01)


def test_trailing_stop_all_losses():
    s = _stats("trailing_stop")
    assert s.n == 2
    assert s.n_wins == 0
    assert s.profit_factor == pytest.approx(0.0, abs=1e-9)


def test_ibr_included_in_full_attribution():
    attr = compute_exit_attribution(M3_FIXTURE)
    assert "integrity_broker_reconcile" in attr
    assert attr["integrity_broker_reconcile"].n == 2


def test_open_trade_skipped():
    """Rows with pnl_usd=None must be excluded from closed_only mode."""
    attr = compute_exit_attribution(M3_FIXTURE, closed_only=True)
    all_stats = attr["_all"]
    # 13 closed trades in fixture (1 open skipped)
    assert all_stats.n == 13


def test_all_aggregate_net_pnl():
    attr = compute_exit_attribution(M3_FIXTURE)
    all_stats = attr["_all"]
    expected_net = sum(
        t["pnl_usd"] for t in M3_FIXTURE if t["pnl_usd"] is not None
    )
    assert all_stats.net_pnl == pytest.approx(expected_net, abs=0.01)


# ── strategy_exits_only ───────────────────────────────────────────────────────

def test_strategy_only_excludes_ibr():
    s = strategy_exits_only(M3_FIXTURE)
    # 11 non-IBR closed trades (13 total - 2 IBR - 0 open among non-IBR)
    assert s.n == 11


def test_strategy_only_net_pnl():
    s = strategy_exits_only(M3_FIXTURE)
    expected = sum(
        t["pnl_usd"]
        for t in M3_FIXTURE
        if t["pnl_usd"] is not None
        and t["exit_reason"] != "integrity_broker_reconcile"
    )
    assert s.net_pnl == pytest.approx(expected, abs=0.01)


def test_strategy_only_pf():
    s = strategy_exits_only(M3_FIXTURE)
    wins = [
        t["pnl_usd"] for t in M3_FIXTURE
        if t["pnl_usd"] is not None
        and t["pnl_usd"] > 0
        and t["exit_reason"] != "integrity_broker_reconcile"
    ]
    losses = [
        t["pnl_usd"] for t in M3_FIXTURE
        if t["pnl_usd"] is not None
        and t["pnl_usd"] < 0
        and t["exit_reason"] != "integrity_broker_reconcile"
    ]
    expected_pf = sum(wins) / abs(sum(losses))
    assert s.profit_factor == pytest.approx(expected_pf, abs=0.001)


# ── Edge cases ────────────────────────────────────────────────────────────────

def test_empty_list():
    attr = compute_exit_attribution([])
    assert attr["_all"].n == 0
    assert attr["_all"].profit_factor == pytest.approx(0.0)


def test_all_winners():
    trades = [
        {"exit_reason": "take_profit", "pnl_usd": 100.0},
        {"exit_reason": "take_profit", "pnl_usd": 200.0},
    ]
    attr = compute_exit_attribution(trades)
    assert attr["take_profit"].profit_factor == float("inf")
    assert attr["take_profit"].win_rate == pytest.approx(1.0)


def test_single_loss():
    trades = [{"exit_reason": "stop_loss", "pnl_usd": -50.0}]
    attr = compute_exit_attribution(trades)
    assert attr["stop_loss"].profit_factor == pytest.approx(0.0, abs=1e-9)
    assert attr["stop_loss"].expectancy == pytest.approx(-50.0, abs=0.01)
    assert math.isfinite(attr["stop_loss"].profit_factor)

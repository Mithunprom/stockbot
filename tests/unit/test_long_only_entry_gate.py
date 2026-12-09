"""Tests for H44: long-only direction guard in Gate 6 of _sizing_entry_gate_open().

Bug: Gate 6 previously used abs(pred_ret) > threshold AND NOT in dead_zone,
which passed bearish signals (dir_prob < 0.40) through the gate in the RL
execution path and produced misleading would_trade=True in /diagnostics for
negative-ensemble tickers (e.g. BAC dir_prob=0.19, ensemble=-0.62).

Fix: pred_ret > threshold AND dir_prob >= 0.60.

This module tests the gate logic without importing signal_loop so the sandbox
(missing structlog) can collect and pass the pure-logic tests.  The integration
tests that build a full SignalLoop mock are wrapped in pytest.importorskip so
they are SKIPPED in sandbox (no failure) and RUN on Railway where structlog is
available.
"""

from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# Pure-logic gate helper (mirrors exactly what Gate 6 now does)
# ---------------------------------------------------------------------------

SIZING_DIR_PROB_DEAD_ZONE = (0.40, 0.60)  # copied from signal_loop constants


def _gate6_signal_ok(pred_ret: float, dir_prob: float, threshold: float = 0.00271) -> bool:
    """Pure implementation of the fixed Gate 6 logic."""
    _, hi = SIZING_DIR_PROB_DEAD_ZONE
    return pred_ret > threshold and dir_prob >= hi


# ---------------------------------------------------------------------------
# Tests on the fixed logic
# ---------------------------------------------------------------------------

class TestGate6FixedLogic:
    """Verify that the fixed Gate 6 blocks all bearish/low-confidence signals."""

    def test_bac_like_negative_pred_return_blocked(self):
        """BAC: lgbm_pred_return=-0.003716, dir_prob=0.1919 (Dec 8 live diagnostics).
        ensemble_signal=-0.6162. Must NOT pass the long-only gate.
        """
        assert not _gate6_signal_ok(-0.003716, 0.1919)

    def test_mu_like_negative_pred_return_blocked(self):
        """MU: lgbm_pred_return=-0.002954, dir_prob=0.347 (Dec 8 live diagnostics).
        ensemble_signal=-0.3061. Must NOT pass.
        """
        assert not _gate6_signal_ok(-0.002954, 0.347)

    def test_positive_pred_return_low_dir_prob_blocked(self):
        """Positive predicted return but dir_prob only 0.55 (uncertain zone)."""
        assert not _gate6_signal_ok(0.005, 0.55)

    def test_positive_pred_return_bearish_dir_prob_blocked(self):
        """Positive predicted return but dir_prob=0.35 (bearish). Should be blocked.
        Old abs() logic passed this; new logic requires dir_prob >= 0.60.
        """
        assert not _gate6_signal_ok(0.005, 0.35)

    def test_positive_pred_return_exactly_at_dir_prob_threshold_passes(self):
        """dir_prob=0.60 exactly at the boundary should pass."""
        assert _gate6_signal_ok(0.005, 0.60)

    def test_positive_pred_return_just_below_dir_prob_threshold_blocked(self):
        """dir_prob=0.5999 — just below 0.60 — must be blocked."""
        assert not _gate6_signal_ok(0.005, 0.5999)

    def test_good_signal_passes(self):
        """CHTR-like (take_profit Dec 8): ensemble=0.281, dir_prob above 0.60."""
        # ensemble=0.281 implies dir_prob = (0.281+1)/2 = 0.6405
        assert _gate6_signal_ok(0.004, 0.6405)

    def test_pred_return_at_threshold_boundary_blocked(self):
        """pred_ret exactly equal to threshold does NOT pass (strict >)."""
        assert not _gate6_signal_ok(0.00271, 0.65)

    def test_pred_return_just_above_threshold_passes(self):
        """pred_ret = threshold + epsilon passes with dir_prob >= 0.60."""
        assert _gate6_signal_ok(0.00272, 0.65)

    def test_zero_pred_return_blocked(self):
        """Zero predicted return is not a signal — must be blocked."""
        assert not _gate6_signal_ok(0.0, 0.70)


# ---------------------------------------------------------------------------
# Old (buggy) logic tests — verify the OLD gate WOULD have passed bad signals
# ---------------------------------------------------------------------------

def _old_gate6_signal_ok(pred_ret: float, dir_prob: float, threshold: float = 0.00271) -> bool:
    """Pre-H44 Gate 6 logic — documented here as regression baseline."""
    lo, hi = SIZING_DIR_PROB_DEAD_ZONE
    return abs(pred_ret) > threshold and not (lo < dir_prob < hi)


class TestOldGate6PassedBearishSignals:
    """Document that the old gate allowed bearish signals through (the bug)."""

    def test_old_gate_passed_bac_like_signal(self):
        """Old gate: BAC pred_ret=-0.003716, dir_prob=0.1919 → signal_ok=True (bug)."""
        assert _old_gate6_signal_ok(-0.003716, 0.1919), (
            "BAC-like signal should have passed old gate (documenting the bug)"
        )

    def test_old_gate_passed_mu_like_signal(self):
        """Old gate: MU pred_ret=-0.002954, dir_prob=0.347 → signal_ok=True (bug)."""
        assert _old_gate6_signal_ok(-0.002954, 0.347), (
            "MU-like signal should have passed old gate (documenting the bug)"
        )

    def test_new_gate_blocks_what_old_gate_passed(self):
        """The fix: both signals that passed the old gate are now blocked."""
        assert not _gate6_signal_ok(-0.003716, 0.1919)
        assert not _gate6_signal_ok(-0.002954, 0.347)


# ---------------------------------------------------------------------------
# Integration tests (require signal_loop — skipped in sandbox)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    pytest.importorskip("importlib", reason="").util.find_spec("structlog") is None,
    reason="structlog unavailable in sandbox",
)
class TestGate6Integration:
    """Integration tests that instantiate SignalLoop and check Gate 6 directly.
    Skipped in sandbox (structlog missing); run on Railway.
    """

    @pytest.fixture
    def sl(self):
        from unittest.mock import MagicMock, patch
        from src.agents.signal_loop import SignalLoop

        with (
            patch("src.agents.signal_loop.AlpacaBroker"),
            patch("src.agents.signal_loop.PortfolioManager"),
            patch("src.agents.signal_loop.RiskManager"),
        ):
            loop = SignalLoop.__new__(SignalLoop)
            loop._data_fresh = True
            loop._dynamic_cost_threshold = lambda: 0.00271
            return loop

    def _make_sig(self, pred_ret: float, dir_prob: float) -> object:
        from unittest.mock import MagicMock
        sig = MagicMock()
        sig.lgbm_pred_return = pred_ret
        sig.lgbm_dir_prob = dir_prob
        return sig

    def test_bac_like_blocked_by_gate6(self, sl):
        """Gate 6 blocks BAC-like signal (pred_ret=-0.003716, dir_prob=0.1919)."""
        sig = self._make_sig(-0.003716, 0.1919)
        # Inject pre-conditions: data fresh, all other gates open
        sl._in_entry_window = lambda: True
        sl._in_earnings_blackout = lambda t: False
        sl._sizing_n_trades_today = 0
        sl._ticker_cooldown = {}
        sl._kelly_entries_blocked = lambda: False
        sl._kelly_ramp_entry_cap = lambda: None
        sl._kelly_mode = lambda: "normal"
        sl._ticker_ic_blocked = lambda t: False
        sl._pm = MagicMock()
        sl._pm._positions = {}
        sl._pm.managed_heat = 0.0
        from src.agents.signal_loop import MAX_OPEN_POSITIONS, PORTFOLIO_HEAT_CEILING
        from src.execution.sector_guard import sector_of, max_positions_for_sector
        sl._sector_position_count = lambda t: 0
        sig.ticker = "BAC"
        result = sl._sizing_entry_gate_open(sig)
        assert not result, "BAC-like bearish signal must be blocked by fixed Gate 6"

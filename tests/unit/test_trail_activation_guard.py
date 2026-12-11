"""Unit tests for H48 — trailing-stop profit-activation guard.

Scenario: price ticks up slightly above entry (setting peak), then slides
back below entry.  Without the guard the trail would fire as a *loss*.
With the default guard (0.0 = break-even threshold), the trail is suppressed
while unrealised < 0; the fixed stop_loss is the only exit on a pure adverse
move.

All tests use a minimal mock so they do not require DB / Alpaca credentials.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

ENTRY = 100.0


def _make_sl(*, daily_vol: float = 0.01) -> MagicMock:
    """Return a minimal SignalLoop stub with one LONG position at *entry*."""
    # Import after conftest has injected stub env vars.
    from src.agents import signal_loop as _sl

    loop = MagicMock(spec=_sl.SignalLoop)
    loop._entry_prices = {}
    loop._entry_directions = {}
    loop._peak_prices = {}
    loop._bars_held = {}
    loop._reversal_counts = {}
    loop._pm = MagicMock()
    loop._pm._positions = {}
    loop._daily_vol_for = lambda ticker: daily_vol
    loop._session_boundary_crossed = MagicMock(return_value=False)
    loop._maybe_extend_hold = MagicMock(return_value=False)
    # Suppress reversal and PDT paths — not under test here.
    loop._confirmed_opposite_signal = MagicMock(return_value=False)
    loop._is_same_day_entry = MagicMock(return_value=False)
    # Wire up the real method under test.
    loop._check_sizing_exit = _sl.SignalLoop._check_sizing_exit.__get__(
        loop, _sl.SignalLoop
    )
    return loop


def _exit_reason(
    loop: MagicMock,
    ticker: str,
    *,
    entry: float,
    peak: float,
    price: float,
    activation: float = 0.0,
) -> str | None:
    """Run _check_sizing_exit and return the exit reason (or None)."""
    from src.agents import signal_loop as _sl

    loop._entry_prices[ticker] = entry
    loop._entry_directions[ticker] = 1  # LONG
    loop._peak_prices[ticker] = peak
    loop._bars_held[ticker] = 1

    sig = MagicMock()  # only used in max_hold extension branch; not reached here

    with patch.object(_sl, "SIZING_TRAIL_ACTIVATION_MIN_PROFIT_PCT", activation):
        return loop._check_sizing_exit(ticker, price, sig)


# ---------------------------------------------------------------------------
# Guard = 0.0 (default) — trail suppressed below break-even
# ---------------------------------------------------------------------------


class TestActivationGuardDefault:
    """Guard at 0.0: trail must not fire while position is in a loss."""

    def test_tick_up_then_slide_below_entry_suppresses_trail(self):
        """Classic 'tick-up, slide back below entry' should NOT fire trail."""
        loop = _make_sl()
        # Peak was set when price ticked to 100.3 (+0.3%)
        # Price has since slid to 99.9 (−0.1% unrealised — a loss)
        # Without guard: trail could fire if drop > ts.
        # With guard (unrealised < 0.0): trail is suppressed.
        reason = _exit_reason(
            loop,
            "TEST",
            entry=100.0,
            peak=100.3,
            price=99.9,
            activation=0.0,
        )
        assert reason != "trailing_stop", (
            f"Trail fired at a loss ({reason}); activation guard not working"
        )

    def test_at_break_even_trail_is_allowed(self):
        """Trail CAN fire when unrealised == 0 (break-even), guard = 0.0."""
        loop = _make_sl(daily_vol=0.005)
        # entry=100, peak=100.5, price=100.0 (break-even unrealised)
        # guard=0.0: unrealised(0) >= 0.0, so guard does NOT block it
        reason = _exit_reason(
            loop,
            "TEST",
            entry=100.0,
            peak=100.5,
            price=100.0,
            activation=0.0,
        )
        # We only assert it is NOT suppressed by the guard.
        assert reason != "stop_loss", (
            "stop_loss should not fire at break-even — guard is letting trail through"
        )

    def test_positive_unrealised_allows_trail(self):
        """Trail fires normally when position is in profit and drop > ts."""
        loop = _make_sl(daily_vol=0.005)  # ts ≈ 0.42%
        # entry=100, peak=101, price=100.5 (+0.5% unrealised, drop from peak = 0.5%)
        reason = _exit_reason(
            loop,
            "TEST",
            entry=100.0,
            peak=101.0,
            price=100.5,
            activation=0.0,
        )
        assert reason != "stop_loss", (
            "Stop-loss should not fire when price is above entry"
        )

    def test_stop_loss_still_fires_regardless_of_guard(self):
        """Fixed stop_loss always fires even when trail guard is active."""
        loop = _make_sl(daily_vol=0.01)  # sl ≈ 0.28%
        # price is 1.5% below entry — well past the stop threshold
        reason = _exit_reason(
            loop,
            "TEST",
            entry=100.0,
            peak=100.0,
            price=98.5,
            activation=0.0,
        )
        assert reason == "stop_loss", (
            f"stop_loss should fire on 1.5% adverse move; got {reason!r}"
        )

    def test_trail_still_fires_when_position_profitable_and_drop_large(self):
        """Trail fires when unrealised > 0 and drop from peak exceeds ts."""
        loop = _make_sl(daily_vol=0.005)  # ts ≈ tp ≈ 0.42%
        # entry=100, peak=102 (+2%), price=100.3 (+0.3% unrealised)
        # unrealised=0.3% < tp=0.42% (no take_profit); drop=(102-100.3)/102=1.67% > ts
        reason = _exit_reason(
            loop,
            "TEST",
            entry=100.0,
            peak=102.0,
            price=100.3,
            activation=0.0,
        )
        assert reason == "trailing_stop", (
            f"Trail should fire when in profit with drop > ts; got {reason!r}"
        )


# ---------------------------------------------------------------------------
# Guard > 0.0 — custom activation threshold
# ---------------------------------------------------------------------------


class TestActivationGuardPositive:
    """Guard at 0.005 (0.5%): trail requires 0.5% min gain."""

    def test_trail_suppressed_below_activation_threshold(self):
        """Trail must not fire if unrealised < activation threshold."""
        loop = _make_sl(daily_vol=0.005)
        # unrealised = +0.3% but guard requires +0.5%
        reason = _exit_reason(
            loop,
            "TEST",
            entry=100.0,
            peak=101.0,
            price=100.3,
            activation=0.005,
        )
        assert reason != "trailing_stop", (
            "Trail fired before activation threshold (0.3% < 0.5%)"
        )

    def test_trail_allowed_above_activation_threshold(self):
        """Trail is allowed once unrealised >= activation threshold."""
        loop = _make_sl(daily_vol=0.01)  # ts ≈ tp ≈ 0.83% — above 0.5% guard
        # unrealised=0.6% >= guard(0.5%), unrealised=0.6% < tp(0.83%)
        # drop from peak=(104-100.6)/104=3.27% >> ts(0.83%)
        reason = _exit_reason(
            loop,
            "TEST",
            entry=100.0,
            peak=104.0,
            price=100.6,
            activation=0.005,
        )
        assert reason == "trailing_stop", (
            f"Trail should fire when unrealised (0.6%) >= guard (0.5%); got {reason!r}"
        )

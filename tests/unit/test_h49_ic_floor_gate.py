"""H49 — SIGNAL_MIN_TICKER_IC opt-in IC floor gate unit tests.

Gate 4b in _sizing_entry_gate_open():
  - Default (0.0): no additional blocking beyond the existing IC-block gate.
  - Set to 0.05: restricts entries to tickers with 30d IC ≥ 0.05 and
    n ≥ KELLY_PROBE_MIN_N observations.
  - Fail-closed: empty probe cache with a non-zero floor blocks all entries
    until the cache populates.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from src.agents import signal_loop as _sl
from src.agents.signal_loop import SignalLoop
from src.execution.position_manager import PositionManager
from src.models.ensemble import EnsembleSignal
from src.risk.circuit_breakers import CircuitBreakers

# Provide dummy env vars so Settings() doesn't reject construction.
_FAKE_ENV = {
    "POLYGON_API_KEY": "test_polygon",
    "ALPACA_API_KEY": "test_alpaca_key",
    "ALPACA_SECRET_KEY": "test_alpaca_secret",
    "DATABASE_URL": "sqlite+aiosqlite:///./test.db",
    "ALPACA_MODE": "paper",
}


def _stamp(minutes_ago: int = 0) -> datetime:
    from datetime import timedelta
    return datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)


def _make_loop() -> SignalLoop:
    ensemble = MagicMock()
    alpaca = MagicMock()
    cb = CircuitBreakers()
    pm = PositionManager(initial_portfolio=100_000.0)
    sf = MagicMock()
    feature_cols = [f"feat_{i}" for i in range(30)]
    with patch.dict(os.environ, _FAKE_ENV):
        return SignalLoop(
            universe=["AAPL", "MSFT", "COHR"],
            ensemble=ensemble,
            alpaca=alpaca,
            circuit_breakers=cb,
            pos_manager=pm,
            session_factory=sf,
            feature_cols=feature_cols,
        )


def _strong_signal(ticker: str = "COHR") -> EnsembleSignal:
    sig = EnsembleSignal(ticker=ticker, timestamp=_stamp(0))
    sig.lgbm_pred_return = 0.009
    sig.lgbm_dir_prob = 0.72
    return sig


@pytest.fixture(autouse=True)
def _mid_session():
    """Pin clock to mid-session so SESSION_FLAT_ET doesn't fire."""
    from datetime import datetime as _dt
    from zoneinfo import ZoneInfo

    real_now = _dt.now
    et = ZoneInfo("America/New_York")

    def _now(tz=None):
        base = real_now(tz) if tz is not None else real_now()
        return base.replace(hour=11, minute=0, second=0, microsecond=0)

    mock_dt = MagicMock(wraps=_dt)
    mock_dt.now.side_effect = _now
    with patch.object(_sl, "datetime", mock_dt):
        yield


# ---------------------------------------------------------------------------
# H49 Gate 4b tests
# ---------------------------------------------------------------------------


def test_h49_gate_disabled_by_default_no_extra_blocking():
    """With SIGNAL_MIN_TICKER_IC=0.0 (default), Gate 4b is a no-op."""
    from src.agents.signal_loop import KELLY_PROBE_MIN_N

    loop = _make_loop()
    loop._in_entry_window = lambda: True
    loop._data_fresh = True

    sig = _strong_signal("COHR")
    # Ticker not in probe cache → would be blocked if floor were active.
    loop._ticker_ic_probe = {}

    with patch.object(_sl, "SIGNAL_MIN_TICKER_IC", 0.0):
        # Gate 4b inactive → allowed by signal quality alone.
        assert loop._sizing_entry_gate_open(sig)


def test_h49_gate_blocks_ticker_below_ic_floor():
    """When floor is set, a ticker with IC below the floor is blocked."""
    from src.agents.signal_loop import KELLY_PROBE_MIN_N

    loop = _make_loop()
    loop._in_entry_window = lambda: True
    loop._data_fresh = True

    # COHR has IC=0.02, below floor of 0.05, with sufficient n.
    loop._ticker_ic_probe = {"COHR": (0.02, KELLY_PROBE_MIN_N + 10)}

    sig = _strong_signal("COHR")

    with patch.object(_sl, "SIGNAL_MIN_TICKER_IC", 0.05):
        assert not loop._sizing_entry_gate_open(sig)


def test_h49_gate_passes_ticker_above_ic_floor():
    """A ticker whose 30d IC meets the floor is allowed through Gate 4b."""
    from src.agents.signal_loop import KELLY_PROBE_MIN_N

    loop = _make_loop()
    loop._in_entry_window = lambda: True
    loop._data_fresh = True

    # COHR has IC=0.08, above floor of 0.05, with sufficient n.
    loop._ticker_ic_probe = {"COHR": (0.08, KELLY_PROBE_MIN_N + 10)}

    sig = _strong_signal("COHR")

    with patch.object(_sl, "SIGNAL_MIN_TICKER_IC", 0.05):
        assert loop._sizing_entry_gate_open(sig)


def test_h49_gate_fail_closed_on_empty_probe_cache():
    """Empty probe cache with a non-zero floor blocks all entries (fail-closed)."""
    loop = _make_loop()
    loop._in_entry_window = lambda: True
    loop._data_fresh = True
    loop._ticker_ic_probe = {}  # IC tracker not running yet

    sig = _strong_signal("COHR")

    with patch.object(_sl, "SIGNAL_MIN_TICKER_IC", 0.05):
        assert not loop._sizing_entry_gate_open(sig)


def test_h49_gate_blocks_ticker_with_insufficient_n():
    """Ticker with n < KELLY_PROBE_MIN_N is blocked even if IC looks good."""
    from src.agents.signal_loop import KELLY_PROBE_MIN_N

    loop = _make_loop()
    loop._in_entry_window = lambda: True
    loop._data_fresh = True

    # IC looks great but n is too small.
    loop._ticker_ic_probe = {"COHR": (0.12, KELLY_PROBE_MIN_N - 1)}

    sig = _strong_signal("COHR")

    with patch.object(_sl, "SIGNAL_MIN_TICKER_IC", 0.05):
        assert not loop._sizing_entry_gate_open(sig)


def test_h49_gate_does_not_affect_existing_ic_block_gate():
    """Gate 4b is independent — tickers blocked by Gate 4 stay blocked regardless."""
    from src.agents.signal_loop import KELLY_PROBE_MIN_N, TICKER_IC_MIN_N

    loop = _make_loop()
    loop._in_entry_window = lambda: True
    loop._data_fresh = True

    # Ticker has negative IC in the 7d block cache → Gate 4 blocks it.
    loop._ticker_ic = {"COHR": (-0.15, TICKER_IC_MIN_N + 20)}
    # Even if probe cache is positive, Gate 4 fires first.
    loop._ticker_ic_probe = {"COHR": (0.08, KELLY_PROBE_MIN_N + 10)}

    sig = _strong_signal("COHR")

    with patch.object(_sl, "SIGNAL_MIN_TICKER_IC", 0.0):
        # Gate 4 blocks regardless of H49 setting.
        assert not loop._sizing_entry_gate_open(sig)

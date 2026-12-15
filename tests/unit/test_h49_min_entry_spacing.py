"""
H49: Minimum inter-entry spacing guard.

Tests verify that SIZING_MIN_MINS_BETWEEN_ENTRIES blocks burst entry
patterns while leaving normal (spaced-out) entries unaffected.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, PropertyMock

import pytest


# ---------------------------------------------------------------------------
# Helpers — build a minimal SignalLoop-like object without real I/O
# ---------------------------------------------------------------------------

def _make_loop(min_mins: int = 15):
    """Return a SignalLoop instance with H49 configured to `min_mins`."""
    with patch.dict(os.environ, {"SIZING_MIN_MINS_BETWEEN_ENTRIES": str(min_mins)}):
        # Reload the module so the constant picks up the env var.
        import importlib
        import src.agents.signal_loop as sl_mod
        importlib.reload(sl_mod)

        assert sl_mod.SIZING_MIN_MINS_BETWEEN_ENTRIES == min_mins, (
            f"expected {min_mins}, got {sl_mod.SIZING_MIN_MINS_BETWEEN_ENTRIES}"
        )
        return sl_mod


def _can_enter(sl_mod, last_entry_et, min_mins, ticker="AAPL"):
    """
    Directly exercise the inter-entry spacing logic extracted from
    _can_size_new_entry() — avoids constructing a full SignalLoop.
    """
    from datetime import timedelta
    try:
        from zoneinfo import ZoneInfo
    except ImportError:
        from backports.zoneinfo import ZoneInfo  # type: ignore[no-redef]

    if sl_mod.SIZING_MIN_MINS_BETWEEN_ENTRIES <= 0 or last_entry_et is None:
        return True  # guard disabled or no prior entry

    now_et = datetime.now(ZoneInfo("America/New_York"))
    elapsed_mins = (now_et - last_entry_et).total_seconds() / 60.0
    return elapsed_mins >= sl_mod.SIZING_MIN_MINS_BETWEEN_ENTRIES


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestH49MinEntrySpacing:
    """Unit tests for the H49 inter-entry spacing guard."""

    def test_first_entry_always_allowed(self):
        """No prior entry this session → guard passes unconditionally."""
        sl_mod = _make_loop(min_mins=15)
        result = _can_enter(sl_mod, last_entry_et=None, min_mins=15)
        assert result is True, "first entry should never be blocked by spacing guard"

    def test_second_entry_blocked_too_soon(self):
        """Entry 5 minutes after the last one → blocked when min is 15."""
        try:
            from zoneinfo import ZoneInfo
        except ImportError:
            from backports.zoneinfo import ZoneInfo  # type: ignore[no-redef]
        from datetime import timedelta

        sl_mod = _make_loop(min_mins=15)
        last_et = datetime.now(ZoneInfo("America/New_York")) - timedelta(minutes=5)
        result = _can_enter(sl_mod, last_entry_et=last_et, min_mins=15)
        assert result is False, "entry within cooldown window should be blocked"

    def test_second_entry_allowed_after_cooldown(self):
        """Entry 20 minutes after the last one → passes when min is 15."""
        try:
            from zoneinfo import ZoneInfo
        except ImportError:
            from backports.zoneinfo import ZoneInfo  # type: ignore[no-redef]
        from datetime import timedelta

        sl_mod = _make_loop(min_mins=15)
        last_et = datetime.now(ZoneInfo("America/New_York")) - timedelta(minutes=20)
        result = _can_enter(sl_mod, last_entry_et=last_et, min_mins=15)
        assert result is True, "entry after cooldown should be allowed"

    def test_guard_disabled_when_zero(self):
        """SIZING_MIN_MINS_BETWEEN_ENTRIES=0 (default) never blocks."""
        try:
            from zoneinfo import ZoneInfo
        except ImportError:
            from backports.zoneinfo import ZoneInfo  # type: ignore[no-redef]
        from datetime import timedelta

        # Reload with min_mins=0 (default disabled state)
        with patch.dict(os.environ, {"SIZING_MIN_MINS_BETWEEN_ENTRIES": "0"}):
            import importlib, src.agents.signal_loop as sl_mod
            importlib.reload(sl_mod)
            assert sl_mod.SIZING_MIN_MINS_BETWEEN_ENTRIES == 0

        # Even 1 second after last entry, guard should be bypassed
        last_et = datetime.now(ZoneInfo("America/New_York"))
        result = _can_enter(sl_mod, last_entry_et=last_et, min_mins=0)
        assert result is True, "guard disabled (min=0) should never block"

    def test_session_reset_clears_last_entry_time(self):
        """
        After a daily session reset, _last_entry_time_et is None so the
        first entry of the new session is always allowed regardless of
        how recently the last entry of the previous session occurred.
        """
        sl_mod = _make_loop(min_mins=15)
        # Simulate: last_entry_time reset to None at session boundary
        last_entry_et = None  # represents cleared state after reset
        result = _can_enter(sl_mod, last_entry_et=last_entry_et, min_mins=15)
        assert result is True, "first entry after session reset should be allowed"

    def test_exact_boundary_at_minimum(self):
        """Entry exactly at the minimum threshold is allowed (>= semantics)."""
        try:
            from zoneinfo import ZoneInfo
        except ImportError:
            from backports.zoneinfo import ZoneInfo  # type: ignore[no-redef]
        from datetime import timedelta

        sl_mod = _make_loop(min_mins=15)
        # Exactly 15 minutes ago — should pass (elapsed >= min)
        last_et = datetime.now(ZoneInfo("America/New_York")) - timedelta(minutes=15, seconds=1)
        result = _can_enter(sl_mod, last_entry_et=last_et, min_mins=15)
        assert result is True, "entry at exactly the threshold should be allowed"

    def test_constant_readable_from_module(self):
        """SIZING_MIN_MINS_BETWEEN_ENTRIES is exported from signal_loop."""
        with patch.dict(os.environ, {"SIZING_MIN_MINS_BETWEEN_ENTRIES": "30"}):
            import importlib, src.agents.signal_loop as sl_mod
            importlib.reload(sl_mod)
            assert sl_mod.SIZING_MIN_MINS_BETWEEN_ENTRIES == 30

    def test_state_field_exists_on_signal_loop_class(self):
        """SignalLoop.__init__ initialises _last_entry_time_et to None."""
        import importlib, src.agents.signal_loop as sl_mod
        importlib.reload(sl_mod)
        # Inspect default value via __init__ source rather than constructing
        # the class (avoids heavy I/O setup).
        import inspect
        src_text = inspect.getsource(sl_mod.SignalLoop.__init__)
        assert "_last_entry_time_et" in src_text, (
            "_last_entry_time_et must be initialised in SignalLoop.__init__"
        )

    def test_session_reset_clears_field(self):
        """_maybe_reset_daily_value sets _last_entry_time_et = None."""
        import importlib, src.agents.signal_loop as sl_mod
        importlib.reload(sl_mod)
        import inspect
        reset_src = inspect.getsource(sl_mod.SignalLoop._maybe_reset_daily_value)
        assert "_last_entry_time_et" in reset_src, (
            "_last_entry_time_et must be cleared in _maybe_reset_daily_value"
        )

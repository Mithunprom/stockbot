"""H51 — early-close days must flatten at close-5min, not 15:55 ET.

Evidence: Dec 24 2026 entries (WFC/SMCI/PFE) carried over the holiday weekend
because the 13:00 ET close passed before SESSION_FLAT_ET (15:55) ever arrived.
"""
from __future__ import annotations

from datetime import date, datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from src.agents import signal_loop as sl
from src.execution.session_calendar import (
    is_early_close,
    session_close_et,
    session_flat_et,
)

ET = ZoneInfo("America/New_York")


@pytest.mark.parametrize(
    "d",
    [
        date(2026, 11, 27),  # day after Thanksgiving (Thu Nov 26)
        date(2026, 12, 24),  # Thursday
        date(2025, 7, 3),    # Thursday
        date(2025, 11, 28),
        date(2027, 11, 26),
    ],
)
def test_known_early_closes(d):
    assert is_early_close(d)
    assert session_close_et(d) == (13, 0)
    assert session_flat_et(d) == (12, 55)


@pytest.mark.parametrize(
    "d",
    [
        date(2026, 12, 23),
        date(2026, 11, 26),  # Thanksgiving itself (closed, not early)
        date(2027, 12, 24),  # Friday: observed Christmas holiday, not a half-day
        date(2026, 7, 3),    # Friday: observed Independence Day
        date(2026, 12, 26),  # Saturday
        date(2026, 10, 9),
    ],
)
def test_normal_days_are_not_early_closes(d):
    assert not is_early_close(d)
    assert session_flat_et(d) == (15, 55)


def test_flat_time_matches_module_constant_on_normal_days():
    assert session_flat_et(date(2026, 10, 9)) == sl.SESSION_FLAT_ET


def _loop(entry_date):
    class _L:
        pass

    loop = _L()
    loop._entry_dates = {"WFC": entry_date}
    loop._session_boundary_crossed = sl.SignalLoop._session_boundary_crossed.__get__(loop)
    return loop


def _at(y, m, d, hh, mm):
    mock_dt = MagicMock(wraps=datetime)
    mock_dt.now.return_value = datetime(y, m, d, hh, mm, tzinfo=ET)
    return patch.object(sl, "datetime", mock_dt)


def test_half_day_flattens_at_1255():
    loop = _loop(date(2026, 12, 24))
    with _at(2026, 12, 24, 12, 55):
        assert loop._session_boundary_crossed("WFC") is True


def test_half_day_does_not_flatten_before_1255():
    loop = _loop(date(2026, 12, 24))
    with _at(2026, 12, 24, 12, 54):
        assert loop._session_boundary_crossed("WFC") is False


def test_normal_day_unchanged_at_1255():
    """The early flatten must not leak onto full sessions."""
    loop = _loop(date(2026, 12, 23))
    with _at(2026, 12, 23, 12, 55):
        assert loop._session_boundary_crossed("WFC") is False
    with _at(2026, 12, 23, 15, 55):
        assert loop._session_boundary_crossed("WFC") is True

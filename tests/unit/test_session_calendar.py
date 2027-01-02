"""H51: early-close days flatten 5 min before the 13:00 ET close."""
from __future__ import annotations

from datetime import date, datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

from src.agents import signal_loop as sl
from src.data.session_calendar import is_early_close, session_flat_time

ET = ZoneInfo("America/New_York")


def test_known_half_days():
    assert is_early_close(date(2026, 11, 27))
    assert is_early_close(date(2026, 12, 24))
    assert is_early_close(date(2025, 11, 28))
    assert is_early_close(date(2025, 7, 3))


def test_regular_and_weekend_days_not_early():
    assert not is_early_close(date(2026, 12, 23))
    assert not is_early_close(date(2026, 11, 26))  # Thanksgiving (closed anyway)
    assert not is_early_close(date(2026, 7, 3))  # Jul 4 Sat -> Jul 3 fully closed
    assert not is_early_close(date(2026, 12, 26))  # Saturday


def test_flat_time():
    assert session_flat_time(date(2026, 12, 24), (15, 55)) == (12, 55)
    assert session_flat_time(date(2026, 12, 23), (15, 55)) == (15, 55)


def _loop(entry_date):
    class _L:
        pass

    loop = _L()
    loop._entry_dates = {"PFE": entry_date}
    loop._session_boundary_crossed = sl.SignalLoop._session_boundary_crossed.__get__(loop)
    return loop


def _at(y, m, d, hh, mm):
    mock_dt = MagicMock(wraps=datetime)
    mock_dt.now.return_value = datetime(y, m, d, hh, mm, tzinfo=ET)
    return patch.object(sl, "datetime", mock_dt)


def test_half_day_flattens_at_1255():
    loop = _loop(date(2026, 12, 24))
    with _at(2026, 12, 24, 12, 54):
        assert loop._session_boundary_crossed("PFE") is False
    with _at(2026, 12, 24, 12, 55):
        assert loop._session_boundary_crossed("PFE") is True


def test_regular_day_unchanged():
    loop = _loop(date(2026, 12, 23))
    with _at(2026, 12, 23, 13, 0):
        assert loop._session_boundary_crossed("PFE") is False
    with _at(2026, 12, 23, 15, 55):
        assert loop._session_boundary_crossed("PFE") is True

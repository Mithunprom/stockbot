"""NYSE early-close (half-day) calendar and session-flatten time.

H51: ``SESSION_FLAT_ET`` (15:55 ET) is unreachable on early-close days because
the market shuts at 13:00 ET, so positions entered on those days carried across
the holiday/weekend (Nov 27 and Dec 24, 2026). Flatten 5 minutes before the
actual close instead.
"""
from __future__ import annotations

from datetime import date, timedelta

REGULAR_CLOSE_ET: tuple[int, int] = (16, 0)
EARLY_CLOSE_ET: tuple[int, int] = (13, 0)
FLATTEN_LEAD_MINUTES: int = 5


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return the n-th (1-based) given weekday (Mon=0) of a month."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def is_early_close(day: date) -> bool:
    """True if NYSE closes at 13:00 ET on ``day``.

    Covers the day after Thanksgiving, Dec 24 (weekday), and Jul 3 (weekday,
    when Jul 4 falls on Tue-Sat and the market is open on the 3rd). Does not
    model ad-hoc closures.
    """
    if day.weekday() >= 5:
        return False
    thanksgiving = _nth_weekday(day.year, 11, 3, 4)
    if day == thanksgiving + timedelta(days=1):
        return True
    if day.month == 12 and day.day == 24:
        return True
    # Jul 3 is a half day when Jul 4 is a weekday other than Monday
    # (Jul 4 on Sat -> Jul 3 is the observed holiday, fully closed).
    if day.month == 7 and day.day == 3:
        return date(day.year, 7, 4).weekday() in (1, 2, 3, 4)
    return False


def session_flat_time(day: date, default: tuple[int, int]) -> tuple[int, int]:
    """Return the (hour, minute) ET at which to flatten on ``day``.

    Args:
        day: The ET calendar date.
        default: Regular-day flatten time (e.g. 15:55).

    Returns:
        ``default`` on regular days; early close minus the lead on half days.
    """
    if not is_early_close(day):
        return default
    h, m = EARLY_CLOSE_ET
    total = h * 60 + m - FLATTEN_LEAD_MINUTES
    return (total // 60, total % 60)

"""US equity session calendar helpers (early-close awareness).

H51 (2026-12-30): ``SESSION_FLAT_ET = 15:55`` assumed every session closes at
16:00 ET. On NYSE early-close days (13:00 ET) the wall-clock flatten never
fired: Dec 24 entries (WFC/SMCI/PFE) were carried across the holiday weekend
and only exited by the watchdog at the next open (Dec 28 09:50 ET), as were
NFLX/HPE after the Nov 27 half-day. This module is pure (no I/O, no clock) so
the flatten time is a deterministic function of the date.

Scope: only the *regular* early closes are modelled — the day after
Thanksgiving, Dec 24, and Jul 3 — each on a Mon-Thu only (a Friday Dec 24 or
Jul 3 is the observed full holiday, not a half-day). Unmodelled dates fall
back to the normal 16:00 close, in which case the existing catch-up arm in
``SignalLoop._session_boundary_crossed`` still closes the position at the next
tick. This module never loosens an exit; it can only move the flatten earlier.
"""

from __future__ import annotations

from datetime import date, timedelta

REGULAR_CLOSE_ET: tuple[int, int] = (16, 0)
EARLY_CLOSE_ET: tuple[int, int] = (13, 0)
# Minutes before the close at which open positions are flattened (room to fill).
FLAT_LEAD_MINUTES: int = 5


def _thanksgiving(year: int) -> date:
    """Fourth Thursday of November."""
    first = date(year, 11, 1)
    first_thursday = first + timedelta(days=(3 - first.weekday()) % 7)
    return first_thursday + timedelta(weeks=3)


def is_early_close(d: date) -> bool:
    """True if ``d`` is a regular NYSE 13:00 ET early-close session.

    Args:
        d: Calendar date (ET).

    Returns:
        True for the day after Thanksgiving, and for Dec 24 / Jul 3 falling on
        Mon-Thu. Weekends and unmodelled holidays return False.
    """
    if d.weekday() >= 5:
        return False
    if d == _thanksgiving(d.year) + timedelta(days=1):
        return True
    if d.weekday() <= 3 and ((d.month, d.day) in ((12, 24), (7, 3))):
        return True
    return False


def session_close_et(d: date) -> tuple[int, int]:
    """Scheduled close (hour, minute) ET for ``d``."""
    return EARLY_CLOSE_ET if is_early_close(d) else REGULAR_CLOSE_ET


def session_flat_et(d: date) -> tuple[int, int]:
    """Wall-clock flatten time (hour, minute) ET for ``d``.

    Always ``FLAT_LEAD_MINUTES`` before the close: 15:55 on a normal day,
    12:55 on an early-close day.
    """
    h, m = session_close_et(d)
    total = h * 60 + m - FLAT_LEAD_MINUTES
    return (total // 60, total % 60)

"""H50 — Entry drought visibility.

Tests the probe_barrier classification logic and days_since_last_entry
calculation in isolation.  No production-module imports — avoids the
structlog/numpy sandbox gap so these run in the sandbox and on Railway.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest


# ---------------------------------------------------------------------------
# Pure-logic mirrors of the main.py _pipeline_diagnostics additions
# ---------------------------------------------------------------------------

def compute_probe_barrier(
    probation_active: bool,
    probe_budget_left: bool,
    probe_eligible: set[str],
    gate_analysis: list[dict],
) -> str | None:
    """Mirror of the probe_barrier expression added in main.py (H50)."""
    if not probation_active:
        return None
    if not probe_budget_left:
        return "no_probe_budget"
    if not probe_eligible:
        return "no_probe_eligible_tickers"
    if not any(
        g["ticker"] in probe_eligible and g["passes_both_gates"]
        for g in gate_analysis
    ):
        return "probe_eligible_no_qualifying_signal"
    return "ready_to_probe"


def compute_days_since_last_entry(
    last_entry_at: datetime | None,
    now: datetime,
) -> float | None:
    """Mirror of the days_since_last_entry expression added in main.py (H50)."""
    if last_entry_at is None:
        return None
    entry_utc = (
        last_entry_at.replace(tzinfo=timezone.utc)
        if not last_entry_at.tzinfo
        else last_entry_at
    )
    return round((now - entry_utc).total_seconds() / 86400, 1)


# ---------------------------------------------------------------------------
# probe_barrier
# ---------------------------------------------------------------------------

class TestProbeBarrier:
    def test_not_probation_returns_none(self) -> None:
        assert compute_probe_barrier(False, True, {"AAPL"}, []) is None

    def test_probation_no_budget_used(self) -> None:
        # probe already fired today
        assert compute_probe_barrier(True, False, {"AAPL"}, []) == "no_probe_budget"

    def test_probation_no_eligible_tickers(self) -> None:
        result = compute_probe_barrier(
            True, True, set(),
            [{"ticker": "AAPL", "passes_both_gates": True}],
        )
        assert result == "no_probe_eligible_tickers"

    def test_eligible_tickers_all_fail_signal(self) -> None:
        # COHR and CRM are eligible but neither passes both gates
        result = compute_probe_barrier(
            True, True, {"COHR", "CRM"},
            [
                {"ticker": "COHR", "passes_both_gates": False},
                {"ticker": "AAPL", "passes_both_gates": True},  # not eligible
            ],
        )
        assert result == "probe_eligible_no_qualifying_signal"

    def test_non_eligible_passing_does_not_satisfy(self) -> None:
        # AAPL passes signal gates but is not in probe_eligible
        result = compute_probe_barrier(
            True, True, {"COHR"},
            [
                {"ticker": "AAPL", "passes_both_gates": True},
                {"ticker": "COHR", "passes_both_gates": False},
            ],
        )
        assert result == "probe_eligible_no_qualifying_signal"

    def test_eligible_ticker_with_passing_signal_ready(self) -> None:
        result = compute_probe_barrier(
            True, True, {"COHR", "CRM"},
            [
                {"ticker": "COHR", "passes_both_gates": True},
                {"ticker": "AAPL", "passes_both_gates": True},
            ],
        )
        assert result == "ready_to_probe"

    def test_empty_gate_analysis_no_signal(self) -> None:
        result = compute_probe_barrier(True, True, {"COHR"}, [])
        assert result == "probe_eligible_no_qualifying_signal"


# ---------------------------------------------------------------------------
# days_since_last_entry
# ---------------------------------------------------------------------------

_NOW = datetime(2026, 12, 16, 2, 0, 0, tzinfo=timezone.utc)


class TestDaysSinceLastEntry:
    def test_none_input_returns_none(self) -> None:
        assert compute_days_since_last_entry(None, _NOW) is None

    def test_naive_datetime_treated_as_utc(self) -> None:
        # Sandbox DB returns naive UTC datetimes
        last = datetime(2026, 12, 11, 2, 0, 0)  # naive, 5 days before NOW
        result = compute_days_since_last_entry(last, _NOW)
        assert result == pytest.approx(5.0, abs=0.05)

    def test_aware_datetime(self) -> None:
        last = datetime(2026, 12, 10, 20, 56, 0, tzinfo=timezone.utc)
        result = compute_days_since_last_entry(last, _NOW)
        # 2026-12-10 20:56 UTC -> 2026-12-16 02:00 UTC = ~5.2 days
        assert result == pytest.approx(5.2, abs=0.1)

    def test_same_day_entry_is_near_zero(self) -> None:
        last = datetime(2026, 12, 16, 1, 55, 0, tzinfo=timezone.utc)
        result = compute_days_since_last_entry(last, _NOW)
        assert result is not None and result < 0.1

    def test_rounding_to_one_decimal(self) -> None:
        # 1.55 days should round to 1.6
        last = _NOW - timedelta(days=1.55)
        result = compute_days_since_last_entry(last, _NOW)
        assert result == pytest.approx(1.6, abs=0.05)

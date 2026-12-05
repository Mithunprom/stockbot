"""H43 — fill-timeout last-chance status check.

Root cause of v0.10.0 integrity_broker_reconcile regression (5/26 M3 trades,
19.2%): when _submit_sync times out and the cancel call raises an exception,
the order can fill at the broker after the cancel attempt.  The original code
always returned status="timeout" in this branch; the signal loop skips all
bookkeeping for non-filled results, leaving the DB row open while the broker
shows the position flat.  The Integrity Sentinel then reconciles these as
"integrity_broker_reconcile" exits, polluting the trade ledger.

H43 adds a final `get_order_by_id` after the cancel attempt.  If that call
returns "filled" or "partially_filled" the real OrderResult is returned so
the caller books the exit normally.  Any exception from the final check is
swallowed and the existing "timeout" result is returned unchanged — graceful
degradation.
"""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.execution.alpaca import AlpacaOrderRouter, OrderRequest, OrderResult
from src.risk.circuit_breakers import CircuitBreakers


# ── Helpers ───────────────────────────────────────────────────────────────────

def _status_obj(value: str) -> SimpleNamespace:
    """Simulate an Alpaca enum-style status (has .value attribute)."""
    return SimpleNamespace(value=value)


def _order(
    order_id: str = "ord-001",
    status: str = "new",
    filled_qty: float | None = None,
    filled_avg_price: float | None = None,
    filled_at: datetime | None = None,
    submitted_at: datetime | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=order_id,
        status=_status_obj(status),
        filled_qty=filled_qty,
        filled_avg_price=filled_avg_price,
        filled_at=filled_at,
        submitted_at=submitted_at or datetime(2026, 12, 5, 14, 0, 0, tzinfo=timezone.utc),
    )


def _router(paper: bool = True) -> AlpacaOrderRouter:
    cb = MagicMock(spec=CircuitBreakers)
    cb.is_halted = False
    router = AlpacaOrderRouter(cb)
    return router


def _req(ticker: str = "AAPL", side: str = "sell", qty: float = 10) -> OrderRequest:
    return OrderRequest(ticker=ticker, side=side, qty=qty)


# ── Baseline: fills within the poll window (unchanged path) ──────────────────

def test_normal_fill_returns_filled_status():
    """Happy path: order fills on the second poll — no timeout, no H43."""
    router = _router()
    pending = _order(status="new")
    filled = _order(
        status="filled",
        filled_qty=10.0,
        filled_avg_price=150.0,
        filled_at=datetime(2026, 12, 5, 14, 0, 2, tzinfo=timezone.utc),
    )

    mock_client = MagicMock()
    mock_client.submit_order.return_value = pending
    mock_client.get_order_by_id.side_effect = [pending, filled]
    router._client = mock_client

    with patch("time.sleep"), patch("time.monotonic", side_effect=[0.0, 0.5, 1.5]):
        result = router._submit_sync(_req())

    assert result.status == "filled"
    assert result.filled_qty == 10.0
    assert result.filled_avg_price == 150.0


# ── Timeout + cancel succeeds + order not filled ──────────────────────────────

def test_timeout_cancel_succeeds_order_not_filled_returns_timeout():
    """Clean timeout: cancel works, final check shows 'canceled' → timeout."""
    router = _router()
    pending = _order(status="new")
    canceled = _order(status="canceled")

    mock_client = MagicMock()
    mock_client.submit_order.return_value = pending
    # Always pending during poll, then canceled on the final H43 check
    mock_client.get_order_by_id.side_effect = [pending] * 20 + [canceled]

    router._client = mock_client

    # Exhaust FILL_TIMEOUT immediately
    times = [0.0] + [AlpacaOrderRouter.FILL_TIMEOUT + 1.0] * 2
    with patch("time.sleep"), patch("time.monotonic", side_effect=times):
        result = router._submit_sync(_req())

    assert result.status == "timeout"
    assert result.filled_qty == 0
    assert result.filled_avg_price is None


# ── H43: timeout + cancel fails + order DID fill ─────────────────────────────

def test_h43_recovers_fill_when_cancel_raises():
    """Core H43 scenario: cancel throws, order filled before cancel landed.

    With immediate-timeout mocking the poll loop never runs, so the H43 final
    check is the FIRST (and only) get_order_by_id call.
    """
    router = _router()
    pending = _order(status="new")
    filled = _order(
        status="filled",
        filled_qty=10.0,
        filled_avg_price=152.50,
        filled_at=datetime(2026, 12, 5, 14, 0, 21, tzinfo=timezone.utc),
    )

    mock_client = MagicMock()
    mock_client.submit_order.return_value = pending
    # Poll loop skipped (immediate timeout); H43 check is first get_order call.
    mock_client.get_order_by_id.return_value = filled
    mock_client.cancel_order_by_id.side_effect = RuntimeError("network error")
    router._client = mock_client

    times = [0.0] + [AlpacaOrderRouter.FILL_TIMEOUT + 1.0] * 2
    with patch("time.sleep"), patch("time.monotonic", side_effect=times):
        result = router._submit_sync(_req())

    assert result.status == "filled", f"Expected 'filled', got '{result.status}'"
    assert result.filled_qty == 10.0
    assert result.filled_avg_price == 152.50
    assert result.filled_at == filled.filled_at


def test_h43_recovers_partial_fill_when_cancel_raises():
    """H43 also handles partially_filled — partial exits are real exits."""
    router = _router()
    pending = _order(status="new")
    partial = _order(
        status="partially_filled",
        filled_qty=5.0,
        filled_avg_price=153.00,
        filled_at=datetime(2026, 12, 5, 14, 0, 21, tzinfo=timezone.utc),
    )

    mock_client = MagicMock()
    mock_client.submit_order.return_value = pending
    mock_client.cancel_order_by_id.side_effect = RuntimeError("timeout")
    mock_client.get_order_by_id.return_value = partial  # H43 check sees partial fill
    router._client = mock_client

    times = [0.0] + [AlpacaOrderRouter.FILL_TIMEOUT + 1.0] * 2
    with patch("time.sleep"), patch("time.monotonic", side_effect=times):
        result = router._submit_sync(_req())

    assert result.status == "partially_filled"
    assert result.filled_qty == 5.0
    assert result.filled_avg_price == 153.00


# ── H43: timeout + cancel succeeds but order filled in the race ──────────────

def test_h43_recovers_fill_even_when_cancel_succeeded():
    """Cancel call succeeded but order had already filled — race condition."""
    router = _router()
    pending = _order(status="new")
    filled = _order(
        status="filled",
        filled_qty=10.0,
        filled_avg_price=200.00,
        filled_at=datetime(2026, 12, 5, 14, 0, 21, tzinfo=timezone.utc),
    )

    mock_client = MagicMock()
    mock_client.submit_order.return_value = pending
    # cancel_order_by_id does NOT raise — Alpaca accepted the cancel request,
    # but the fill had already been matched milliseconds earlier.
    mock_client.cancel_order_by_id.return_value = None
    mock_client.get_order_by_id.return_value = filled  # H43 check reveals late fill
    router._client = mock_client

    times = [0.0] + [AlpacaOrderRouter.FILL_TIMEOUT + 1.0] * 2
    with patch("time.sleep"), patch("time.monotonic", side_effect=times):
        result = router._submit_sync(_req())

    assert result.status == "filled"
    assert result.filled_qty == 10.0


# ── H43: graceful degradation when final check also fails ────────────────────

def test_h43_falls_back_to_timeout_when_final_check_raises():
    """If get_order_by_id also throws on the final H43 check, return timeout."""
    router = _router()
    pending = _order(status="new")

    mock_client = MagicMock()
    mock_client.submit_order.return_value = pending
    mock_client.cancel_order_by_id.side_effect = RuntimeError("network error")
    # Every get_order_by_id call raises
    mock_client.get_order_by_id.side_effect = RuntimeError("broker unreachable")
    router._client = mock_client

    times = [0.0] + [AlpacaOrderRouter.FILL_TIMEOUT + 1.0] * 2
    with patch("time.sleep"), patch("time.monotonic", side_effect=times):
        result = router._submit_sync(_req())

    assert result.status == "timeout"
    assert result.filled_qty == 0
    assert result.error != ""


def test_h43_falls_back_to_timeout_when_final_check_still_pending():
    """Final check returns 'new' (pending) — still a true timeout."""
    router = _router()
    pending = _order(status="new")

    mock_client = MagicMock()
    mock_client.submit_order.return_value = pending
    mock_client.cancel_order_by_id.side_effect = RuntimeError("refused")
    mock_client.get_order_by_id.return_value = pending  # still pending even on H43 check
    router._client = mock_client

    times = [0.0] + [AlpacaOrderRouter.FILL_TIMEOUT + 1.0] * 2
    with patch("time.sleep"), patch("time.monotonic", side_effect=times):
        result = router._submit_sync(_req())

    assert result.status == "timeout"


# ── OrderResult fields are correctly propagated ───────────────────────────────

def test_h43_result_carries_submitted_at_and_filled_at():
    """Timestamps must round-trip so the trade log has accurate duration."""
    sub_at = datetime(2026, 12, 5, 14, 0, 0, tzinfo=timezone.utc)
    fil_at = datetime(2026, 12, 5, 14, 0, 21, tzinfo=timezone.utc)

    router = _router()
    pending = _order(status="new", submitted_at=sub_at)
    filled = _order(
        status="filled",
        filled_qty=7.0,
        filled_avg_price=99.99,
        filled_at=fil_at,
        submitted_at=sub_at,
    )

    mock_client = MagicMock()
    mock_client.submit_order.return_value = pending
    mock_client.cancel_order_by_id.side_effect = RuntimeError("refused")
    # H43 check is the first (and only) get_order_by_id call with immediate timeout
    mock_client.get_order_by_id.return_value = filled
    router._client = mock_client

    times = [0.0] + [AlpacaOrderRouter.FILL_TIMEOUT + 1.0] * 2
    with patch("time.sleep"), patch("time.monotonic", side_effect=times):
        result = router._submit_sync(_req())

    assert result.submitted_at == sub_at
    assert result.filled_at == fil_at
    assert result.filled_avg_price == 99.99
    assert result.ticker == "AAPL"
    assert result.side == "sell"

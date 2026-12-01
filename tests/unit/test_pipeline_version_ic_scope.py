"""Pipeline-version-scoped IC gate (H43).

The durable fix called for in signal_loop.py: a `pipeline_version` column on
`prediction_outcomes` lets the IC gate filter to the current pipeline's own
outcomes rather than relying on `since=_loop_started_at` as a proxy.

Production context (2026-12-01): 18 tickers were IC-blocked based on
pipeline-v2 outcomes recorded before the Nov 18 v3 deploy. Those outcomes
are not evidence about v3 performance. Without H43, those blocks survive
until the 30-day window naturally purges them (~Dec 18).

These tests pin the contracts without needing a live database.
"""
from __future__ import annotations

import inspect

import pytest

from src.agents import live_ic_tracker as t
from src.agents import signal_loop as sl
from src.features.indicators import FEATURE_PIPELINE_VERSION


# ── Schema contract ───────────────────────────────────────────────────────────

def test_prediction_outcome_has_pipeline_version_column():
    """The column must exist on the ORM model."""
    from src.data.db import PredictionOutcome
    assert hasattr(PredictionOutcome, "pipeline_version"), (
        "PredictionOutcome.pipeline_version column not found — "
        "run ALTER TABLE prediction_outcomes ADD COLUMN pipeline_version INTEGER;"
    )


def test_pipeline_version_column_is_nullable():
    """Nullable so rows recorded before H43 are still valid (NULL = unknown version)."""
    from src.data import db
    col = db.PredictionOutcome.__table__.c["pipeline_version"]
    assert col.nullable, "pipeline_version must be nullable for pre-H43 rows"


# ── record_prediction stamps the version ─────────────────────────────────────

def test_record_prediction_accepts_pipeline_version():
    """Signature must include pipeline_version kwarg."""
    sig = inspect.signature(t.LiveICTracker.record_prediction)
    assert "pipeline_version" in sig.parameters, (
        "record_prediction must accept pipeline_version"
    )


def test_record_prediction_passes_version_to_outcome():
    """The kwarg must be forwarded to the PredictionOutcome constructor."""
    src = inspect.getsource(t.LiveICTracker.record_prediction)
    assert "pipeline_version=pipeline_version" in src, (
        "record_prediction must stamp pipeline_version on PredictionOutcome"
    )


# ── _compute_per_ticker_ic filters by version ────────────────────────────────

def test_compute_per_ticker_ic_accepts_pipeline_version():
    """Signature must include pipeline_version kwarg."""
    sig = inspect.signature(t.LiveICTracker._compute_per_ticker_ic)
    assert "pipeline_version" in sig.parameters


def test_compute_per_ticker_ic_applies_version_filter():
    """WHERE clause must include the version condition when argument is set."""
    src = inspect.getsource(t.LiveICTracker._compute_per_ticker_ic)
    assert "pipeline_version == pipeline_version" in src or \
           "PredictionOutcome.pipeline_version == pipeline_version" in src, (
        "_compute_per_ticker_ic must filter by pipeline_version when provided"
    )


# ── compute_live_ic filters by version ───────────────────────────────────────

def test_compute_live_ic_accepts_pipeline_version():
    """Signature must include pipeline_version kwarg."""
    sig = inspect.signature(t.LiveICTracker.compute_live_ic)
    assert "pipeline_version" in sig.parameters


def test_compute_live_ic_applies_version_filter():
    """WHERE clause must include the version condition when argument is set."""
    src = inspect.getsource(t.LiveICTracker.compute_live_ic)
    assert "PredictionOutcome.pipeline_version == pipeline_version" in src, (
        "compute_live_ic must filter by pipeline_version when provided"
    )


# ── signal_loop passes FEATURE_PIPELINE_VERSION ──────────────────────────────

def test_signal_loop_imports_feature_pipeline_version():
    """The import must exist so the constant is available at the call sites."""
    src = inspect.getsource(sl)
    assert "FEATURE_PIPELINE_VERSION" in src, (
        "signal_loop.py must import FEATURE_PIPELINE_VERSION"
    )


def test_signal_loop_stamps_version_on_record():
    """record_prediction call must include pipeline_version=FEATURE_PIPELINE_VERSION."""
    src = inspect.getsource(sl.SignalLoop._tick)
    assert "pipeline_version=FEATURE_PIPELINE_VERSION" in src, (
        "record_prediction call in _tick must stamp FEATURE_PIPELINE_VERSION"
    )


def test_signal_loop_queries_ic_by_version(monkeypatch):
    """_maybe_refresh_ticker_ic must pass pipeline_version to _compute_per_ticker_ic."""
    calls: list[dict] = []

    class _Tracker:
        async def _compute_per_ticker_ic(self, **kwargs):
            calls.append(kwargs)
            return {}

    class _L:
        _ic_tracker = _Tracker()
        _ic_refresh_countdown = 1
        _ticker_ic: dict = {}
        _ticker_ic_probe: dict = {}
        _loop_started_at = None
        _kelly_mode = lambda self: "normal"  # noqa: E731

    import asyncio
    loop = _L()
    asyncio.run(sl.SignalLoop._maybe_refresh_ticker_ic(loop))

    assert calls, "the gate never queried the tracker"
    assert calls[0].get("pipeline_version") == FEATURE_PIPELINE_VERSION, (
        f"expected pipeline_version={FEATURE_PIPELINE_VERSION}, "
        f"got {calls[0].get('pipeline_version')!r}"
    )
    # Must NOT regress the restart-reset fix: since= must remain absent
    assert "since" not in calls[0], (
        "`since` must not be passed — it regresses the restart-reset fix"
    )

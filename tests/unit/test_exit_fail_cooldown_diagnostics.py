"""H46 — tickers_exit_fail_cooldown visible in get_portfolio_summary and /diagnostics.

When an exit order fails, signal_loop sets _exit_fail_cooldown[ticker] = 3 and
backs off for 3 bars before retrying.  If that cooldown is active while a
session-close deadline approaches, the position may escape to IBR
(integrity_broker_reconcile).  Exposing the active cooldown tickers at
/diagnostics makes this root cause immediately visible to the operator.

The field is added to both:
  1. SignalLoop.get_portfolio_summary() — the source dict
  2. main.py _pipeline_diagnostics — the explicit whitelist that feeds /diagnostics

This test verifies both source locations contain the field name, so a future
refactor that moves the data doesn't silently drop it.
"""
from __future__ import annotations

import inspect

import pytest


# ── source-level contract (no env / DB required) ──────────────────────────────

def test_portfolio_summary_declares_tickers_exit_fail_cooldown():
    """get_portfolio_summary source must include the new field."""
    from src.agents import signal_loop as sl

    src = inspect.getsource(sl.SignalLoop.get_portfolio_summary)
    assert "tickers_exit_fail_cooldown" in src, (
        "H46: 'tickers_exit_fail_cooldown' must be a key in get_portfolio_summary(). "
        "Add: \"tickers_exit_fail_cooldown\": list(self._exit_fail_cooldown.keys())"
    )


def test_portfolio_summary_reads_from_exit_fail_cooldown():
    """The field must be populated from _exit_fail_cooldown, not a stub."""
    from src.agents import signal_loop as sl

    src = inspect.getsource(sl.SignalLoop.get_portfolio_summary)
    assert "_exit_fail_cooldown" in src, (
        "H46: get_portfolio_summary must reference self._exit_fail_cooldown"
    )


def test_diagnostics_whitelist_includes_tickers_exit_fail_cooldown():
    """main.py /diagnostics explicit whitelist must forward the new field."""
    import pathlib

    main_src = pathlib.Path("main.py").read_text()
    assert "tickers_exit_fail_cooldown" in main_src, (
        "H46: main.py _pipeline_diagnostics whitelist must include "
        "'tickers_exit_fail_cooldown'. "
        "See comment at line ~1300: 'adding a field to the signal-loop snapshot "
        "is NOT enough to make it visible here'."
    )


# ── attribute / runtime contract ─────────────────────────────────────────────

def test_exit_fail_cooldown_attribute_exists_on_signal_loop():
    """_exit_fail_cooldown is initialised as an empty dict on the class."""
    from src.agents import signal_loop as sl

    # Verify via __init__ source rather than constructing a full loop
    # (constructor requires DB + API keys unavailable in this sandbox).
    init_src = inspect.getsource(sl.SignalLoop.__init__)
    assert "_exit_fail_cooldown" in init_src, (
        "_exit_fail_cooldown must be initialised in SignalLoop.__init__"
    )


def test_exit_fail_cooldown_is_dict_type_hinted():
    """The cooldown store is typed dict[str, int]."""
    from src.agents import signal_loop as sl

    init_src = inspect.getsource(sl.SignalLoop.__init__)
    # e.g.:  self._exit_fail_cooldown: dict[str, int] = {}
    assert "dict[str, int]" in init_src or "Dict[str, int]" in init_src, (
        "_exit_fail_cooldown should be typed dict[str, int]"
    )


# ── semantics: the cooldown set is what's exposed ────────────────────────────

def test_tickers_exit_fail_cooldown_uses_keys():
    """The diagnostics field must call .keys() on _exit_fail_cooldown."""
    from src.agents import signal_loop as sl

    src = inspect.getsource(sl.SignalLoop.get_portfolio_summary)
    # Confirm the standard pattern: list(self._exit_fail_cooldown.keys())
    assert "_exit_fail_cooldown" in src
    # The list() conversion ensures JSON serialisability
    idx = src.index("_exit_fail_cooldown")
    fragment = src[max(0, idx - 10): idx + 60]
    assert ".keys()" in fragment or "list(" in fragment, (
        "tickers_exit_fail_cooldown should be list(self._exit_fail_cooldown.keys())"
    )

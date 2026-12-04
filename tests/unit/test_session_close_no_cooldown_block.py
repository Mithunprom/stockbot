"""Unit tests for H43 — session-close must never be blocked by exit_fail_cooldown.

Root cause: when a session_close sell order fails at 15:55 ET (Alpaca API error),
_act_on_signal sets _exit_fail_cooldown[ticker] = 3 and backs off for 3 bars.
Since market closes at 15:59 ET, only 4 more ticks are possible (15:56-15:59),
so the 3-bar cooldown silently consumes them and the position falls through to
the watchdog IBR path 30 minutes late.

Evidence: 3 of 16 M3 v0.10.0 trades exited via integrity_broker_reconcile at
16:25 ET instead of session_close at 15:55 ET — TSLA (Nov-30-2026), SNDK and
NFLX (Dec-01-2026).  On both days a subset of same-day positions exited cleanly
while the remainder went IBR, consistent with a per-ticker order failure followed
by cooldown silencing all retries.

Fix:
  1. At the _exit_fail_cooldown check in _act_on_signal: bypass the cooldown when
     _session_boundary_crossed(ticker) is True so mandatory session-flat flattening
     always fires.
  2. _pdt_exit_allowed: add session_close to the list of always-allowed reasons so
     sub-$25k PDT-constrained accounts cannot be blocked from mandatory flattening.
"""
from __future__ import annotations

import inspect

import src.agents.signal_loop as sl


def _act_src() -> str:
    return inspect.getsource(sl.SignalLoop._act_on_signal)


def _pdt_src() -> str:
    return inspect.getsource(sl.SignalLoop._pdt_exit_allowed)


# ── exit_fail_cooldown bypass ─────────────────────────────────────────────────

def test_exit_fail_cooldown_bypass_checks_session_boundary() -> None:
    """REGRESSION: cooldown bypass must delegate to _session_boundary_crossed."""
    src = _act_src()
    code_lines = [ln for ln in src.split("\n") if not ln.lstrip().startswith("#")]

    cooldown_idxs = [
        i for i, ln in enumerate(code_lines)
        if "_exit_fail_cooldown" in ln and "> 0" in ln
    ]
    boundary_idxs = [
        i for i, ln in enumerate(code_lines)
        if "_session_boundary_crossed" in ln
    ]

    assert cooldown_idxs, "no _exit_fail_cooldown > 0 guard found in _act_on_signal"
    assert boundary_idxs, (
        "H43 REGRESSION: _session_boundary_crossed not called in _act_on_signal — "
        "exit_fail_cooldown will silently block session_close flattening"
    )
    # The boundary call must appear AFTER the cooldown guard (inside its block)
    assert any(b > cooldown_idxs[0] for b in boundary_idxs), (
        "H43: _session_boundary_crossed must be called inside the cooldown guard, "
        "not before it — the cooldown guard comes first at line index "
        f"{cooldown_idxs[0]}, boundary calls at {boundary_idxs}"
    )


def test_cooldown_guard_does_not_bare_return_before_session_check() -> None:
    """The cooldown guard must check session boundary BEFORE returning False."""
    src = _act_src()
    code_lines = [ln for ln in src.split("\n") if not ln.lstrip().startswith("#")]

    cooldown_idx = next(
        i for i, ln in enumerate(code_lines)
        if "_exit_fail_cooldown" in ln and "> 0" in ln
    )
    boundary_idx = next(
        (i for i, ln in enumerate(code_lines) if "_session_boundary_crossed" in ln),
        None,
    )
    # Find first `return False` AFTER the cooldown guard
    false_idx = next(
        (i for i, ln in enumerate(code_lines[cooldown_idx:]) if "return False" in ln),
        None,
    )
    assert false_idx is not None, "no return False found after cooldown guard"
    # The boundary call must precede the first return False in the guard block
    abs_false_idx = cooldown_idx + false_idx
    assert boundary_idx is not None and boundary_idx < abs_false_idx, (
        "H43 REGRESSION: `return False` appears before `_session_boundary_crossed` — "
        "session_close will never reach the boundary check"
    )


# ── PDT exit guard ────────────────────────────────────────────────────────────

def test_pdt_exit_allows_session_close_unconditionally() -> None:
    """session_close is mandatory — it must return True before PDT budget logic."""
    src = _pdt_src()
    assert '"session_close"' in src, (
        "H43: _pdt_exit_allowed does not handle session_close — "
        "sub-$25k accounts will be blocked from mandatory end-of-session flattening"
    )
    sc_at = src.index('"session_close"')
    final_false_at = src.rindex("return False")
    between = src[sc_at:final_false_at]
    assert "return True" in between, (
        "H43: session_close check does not return True before the final `return False` — "
        "mandatory flatten falls through to the PDT budget guard which blocks it"
    )


def test_pdt_session_close_guard_precedes_budget_logic() -> None:
    """session_close guard must appear before stop_loss budget check."""
    src = _pdt_src()
    assert '"session_close"' in src and '"stop_loss"' in src
    sc_at = src.index('"session_close"')
    sl_at = src.index('"stop_loss"')
    assert sc_at < sl_at, (
        "H43: session_close guard appears after stop_loss — if the account drops "
        "below $25k the code may still reach stop_loss check first"
    )

"""H43 — signal_gate_analysis.would_trade must respect the IC block gate.

Before the fix, tickers in tickers_ic_blocked could appear as would_trade:true
in /diagnostics even though _would_trade() (Gate 4) blocks them in the actual
entry path. This led the operator to believe trades were firing when they were
silently rejected (confirmed in Nov-29 live snapshot: FIS would_trade=true while
in tickers_ic_blocked).

These tests verify the gate analysis logic added in H43 (Dec 2026).
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any


# ---------------------------------------------------------------------------
# Minimal replica of the gate analysis logic (extracted from main.py).
# Tests must stay in sync with the production function if it changes.
# ---------------------------------------------------------------------------
_DEAD_ZONE = (0.4, 0.6)


def _build_gate_row(
    sig: Any,
    *,
    cost_thr: float,
    ic_blocked_set: set[str],
    cooldown_set: set[str],
    probation_active: bool,
    probe_eligible: set[str],
    probe_budget_left: bool,
    managed_heat: float = 0.0,
) -> dict[str, Any]:
    """Mirror of the gate-analysis loop in main.py _pipeline_diagnostics."""
    pred_ret = float(sig.lgbm_pred_return)
    dir_prob = float(sig.lgbm_dir_prob)
    lo, hi = _DEAD_ZONE
    passes_pred = abs(pred_ret) > cost_thr
    passes_dir = not (lo < dir_prob < hi)
    passes_both = passes_pred and passes_dir
    cooldown_active = sig.ticker in cooldown_set
    probation_block = probation_active and not (
        probe_budget_left and sig.ticker in probe_eligible
    )
    ic_block = sig.ticker in ic_blocked_set

    return {
        "ticker": sig.ticker,
        "passes_pred_return_gate": passes_pred,
        "passes_dir_prob_gate": passes_dir,
        "passes_both_gates": passes_both,
        "would_trade": passes_both and not cooldown_active and not probation_block and not ic_block,
        "blocked_by": (
            []
            + (["pred_return_too_small"] if not passes_pred else [])
            + (["dir_prob_in_dead_zone"] if not passes_dir else [])
            + (["ticker_cooldown"] if cooldown_active else [])
            + (["kelly_probation"] if probation_block else [])
            + (["ic_blocked"] if ic_block else [])
            + (["managed_heat_too_high"] if managed_heat >= 0.80 else [])
        ),
    }


def _make_sig(ticker: str, pred_return: float, dir_prob: float) -> Any:
    return SimpleNamespace(
        ticker=ticker,
        lgbm_pred_return=pred_return,
        lgbm_dir_prob=dir_prob,
        ensemble_signal=pred_return,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_ic_blocked_ticker_would_trade_is_false():
    """An IC-blocked ticker that passes signal gates must still show would_trade=False."""
    sig = _make_sig("FIS", pred_return=0.004175, dir_prob=0.6097)
    row = _build_gate_row(
        sig,
        cost_thr=0.00292,
        ic_blocked_set={"FIS"},
        cooldown_set=set(),
        probation_active=False,
        probe_eligible=set(),
        probe_budget_left=False,
    )
    assert row["passes_both_gates"] is True, "FIS should pass signal gates"
    assert row["would_trade"] is False, "FIS must be blocked by IC gate"
    assert "ic_blocked" in row["blocked_by"]


def test_non_ic_blocked_passing_ticker_would_trade_is_true():
    """A clean ticker passing all gates must still show would_trade=True."""
    sig = _make_sig("AAPL", pred_return=0.005, dir_prob=0.65)
    row = _build_gate_row(
        sig,
        cost_thr=0.00292,
        ic_blocked_set=set(),
        cooldown_set=set(),
        probation_active=False,
        probe_eligible=set(),
        probe_budget_left=False,
    )
    assert row["would_trade"] is True
    assert row["blocked_by"] == []


def test_cooldown_and_ic_block_both_appear_in_blocked_by():
    """When both cooldown and IC block apply, both reasons appear in blocked_by."""
    sig = _make_sig("SNDK", pred_return=0.008, dir_prob=0.65)
    row = _build_gate_row(
        sig,
        cost_thr=0.00292,
        ic_blocked_set={"SNDK"},
        cooldown_set={"SNDK"},
        probation_active=False,
        probe_eligible=set(),
        probe_budget_left=False,
    )
    assert row["would_trade"] is False
    assert "ic_blocked" in row["blocked_by"]
    assert "ticker_cooldown" in row["blocked_by"]


def test_ic_block_absent_for_non_blocked_ticker():
    """'ic_blocked' must NOT appear in blocked_by when the ticker is not blocked."""
    sig = _make_sig("MSFT", pred_return=0.005, dir_prob=0.70)
    row = _build_gate_row(
        sig,
        cost_thr=0.00292,
        ic_blocked_set={"SOME_OTHER_TICKER"},
        cooldown_set=set(),
        probation_active=False,
        probe_eligible=set(),
        probe_budget_left=False,
    )
    assert "ic_blocked" not in row["blocked_by"]


def test_signal_below_pred_gate_not_masked_by_ic_block():
    """A ticker failing pred_return gate shows pred_return_too_small, not just ic_blocked."""
    sig = _make_sig("ABBV", pred_return=0.001, dir_prob=0.65)
    row = _build_gate_row(
        sig,
        cost_thr=0.00292,
        ic_blocked_set={"ABBV"},
        cooldown_set=set(),
        probation_active=False,
        probe_eligible=set(),
        probe_budget_left=False,
    )
    assert row["would_trade"] is False
    assert "pred_return_too_small" in row["blocked_by"]
    assert "ic_blocked" in row["blocked_by"]

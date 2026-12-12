"""H44: Diagnostics would_trade must reflect Phase 5 long-only direction guard.

signal_loop.py blocks entries where direction < 0 (pred_return <= 0) in Phase 5.
build_signal_gate_analysis (src/agents/signal_gate_analysis.py) must mirror that
guard so the operator sees accurate would_trade / blocked_by output for bearish
signals.

Failure mode before fix: a bearish signal (pred_ret = -0.0045, dir_prob = 0.19)
showed passes_both_gates=True and would show would_trade=True with no Kelly block,
even though the actual entry path blocks direction < 0. This was live on 2026-12-11
when NVDA appeared as the only "passing" signal in /diagnostics, misleading the
operator into thinking Kelly probation was the only barrier.
"""

from __future__ import annotations

from types import SimpleNamespace

from src.agents.signal_gate_analysis import build_signal_gate_analysis

DEAD_ZONE = (0.4, 0.6)
COST_THR = 0.0036


def _sig(ticker: str = "TEST", pred_ret: float = 0.005, dir_prob: float = 0.72) -> SimpleNamespace:
    return SimpleNamespace(
        ticker=ticker,
        ensemble_signal=0.25,
        lgbm_pred_return=pred_ret,
        lgbm_dir_prob=dir_prob,
    )


def _run(
    pred_ret: float,
    dir_prob: float,
    *,
    probation: bool = False,
    cooldown: bool = False,
    probe_budget_left: bool = True,
) -> dict:
    gates = build_signal_gate_analysis(
        raw_signals=[_sig(pred_ret=pred_ret, dir_prob=dir_prob)],
        cost_thr=COST_THR,
        dir_prob_dead_zone=DEAD_ZONE,
        ticker_cooldown={"TEST"} if cooldown else set(),
        probation_active=probation,
        probe_eligible={"TEST"},
        probe_budget_left=probe_budget_left,
    )
    return gates[0]


class TestDiagnosticsDirectionGate:
    def test_bullish_signal_would_trade(self) -> None:
        """A bullish signal above cost threshold should have would_trade=True."""
        g = _run(pred_ret=0.005, dir_prob=0.72)

        assert g["passes_pred_return_gate"] is True
        assert g["passes_dir_prob_gate"] is True
        assert g["passes_both_gates"] is True
        assert g["passes_direction_gate"] is True
        assert g["would_trade"] is True
        assert g["blocked_by"] == []

    def test_bearish_signal_would_trade_false(self) -> None:
        """H44 fix: bearish pred_return must NOT show would_trade=True.

        Before fix: pred_ret=-0.0045 (like Dec-11 NVDA) passed pred_return and
        dir_prob gates via abs(), yielding would_trade=True when Kelly was clear.
        The actual signal_loop.py entry path would block direction < 0.
        """
        g = _run(pred_ret=-0.0045, dir_prob=0.196)

        # Gate function uses abs(), so both gates still pass
        assert g["passes_pred_return_gate"] is True
        assert g["passes_dir_prob_gate"] is True
        assert g["passes_both_gates"] is True
        # Direction guard fires — the fix
        assert g["passes_direction_gate"] is False
        assert g["would_trade"] is False
        assert "long_only_direction_blocked" in g["blocked_by"]

    def test_bearish_large_magnitude_still_blocked(self) -> None:
        """Large bearish pred_return still blocked by direction guard."""
        g = _run(pred_ret=-0.015, dir_prob=0.20)

        assert g["passes_direction_gate"] is False
        assert g["would_trade"] is False
        assert "long_only_direction_blocked" in g["blocked_by"]

    def test_zero_pred_return_treated_as_non_long(self) -> None:
        """pred_ret=0.0 is not a long signal (not strictly positive)."""
        g = _run(pred_ret=0.0, dir_prob=0.65)

        assert g["passes_direction_gate"] is False
        assert g["would_trade"] is False
        assert "long_only_direction_blocked" in g["blocked_by"]

    def test_bullish_blocked_by_probation_no_direction_flag(self) -> None:
        """Bullish signal blocked only by Kelly probation must NOT list direction."""
        g = _run(pred_ret=0.006, dir_prob=0.75, probation=True, probe_budget_left=False)

        assert g["passes_direction_gate"] is True
        assert g["would_trade"] is False
        assert "kelly_probation" in g["blocked_by"]
        assert "long_only_direction_blocked" not in g["blocked_by"]

    def test_bullish_blocked_by_cooldown_no_direction_flag(self) -> None:
        """Bullish signal blocked by cooldown must NOT list direction."""
        g = _run(pred_ret=0.005, dir_prob=0.70, cooldown=True)

        assert g["passes_direction_gate"] is True
        assert g["would_trade"] is False
        assert "ticker_cooldown" in g["blocked_by"]
        assert "long_only_direction_blocked" not in g["blocked_by"]

    def test_bearish_in_dead_zone_shows_both_blocks(self) -> None:
        """Signal with both bearish direction and dir_prob in dead zone lists both."""
        g = _run(pred_ret=-0.005, dir_prob=0.50)

        assert g["passes_pred_return_gate"] is True
        assert g["passes_dir_prob_gate"] is False
        assert g["passes_direction_gate"] is False
        assert "dir_prob_in_dead_zone" in g["blocked_by"]
        assert "long_only_direction_blocked" in g["blocked_by"]
        assert g["would_trade"] is False

    def test_too_small_magnitude_blocked_by_pred_return_not_direction(self) -> None:
        """Bullish but tiny pred_return: blocked by pred_return_too_small, not direction."""
        g = _run(pred_ret=0.001, dir_prob=0.70)

        assert g["passes_pred_return_gate"] is False
        assert g["passes_direction_gate"] is True
        assert "pred_return_too_small" in g["blocked_by"]
        assert "long_only_direction_blocked" not in g["blocked_by"]
        assert g["would_trade"] is False

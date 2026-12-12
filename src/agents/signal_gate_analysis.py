"""Signal gate analysis helper — shared by /diagnostics and tests.

Extracted from main.py so the logic is unit-testable without booting FastAPI.
"""

from __future__ import annotations

from typing import Any


def build_signal_gate_analysis(
    raw_signals: list[Any],
    cost_thr: float,
    dir_prob_dead_zone: tuple[float, float],
    ticker_cooldown: set[str],
    probation_active: bool,
    probe_eligible: set[str],
    probe_budget_left: bool,
    managed_heat: float = 0.0,
) -> list[dict[str, Any]]:
    """Compute per-signal gate diagnostics for the /diagnostics endpoint.

    Returns a list of dicts — one per signal — describing which entry gates
    pass or fail and whether the signal would result in an actual entry.

    Phase 5 is long-only: in addition to the two gates checked by
    _sizing_entry_gate_open (pred_return magnitude and dir_prob dead zone),
    the actual entry path in signal_loop.py also blocks direction < 0
    (i.e. pred_return <= 0). This guard is reflected in ``passes_direction_gate``
    and ``would_trade`` so the operator sees an accurate picture.
    """
    lo, hi = dir_prob_dead_zone
    result: list[dict[str, Any]] = []

    for sig in raw_signals[:10]:
        pred_ret = float(sig.lgbm_pred_return)
        dir_prob = float(sig.lgbm_dir_prob)

        passes_pred = abs(pred_ret) > cost_thr
        passes_dir = not (lo < dir_prob < hi)
        passes_both = passes_pred and passes_dir
        # Phase 5 long-only guard applied after the gate in signal_loop.py
        is_long_direction = pred_ret > 0
        cooldown_active = sig.ticker in ticker_cooldown
        probation_block = probation_active and not (
            probe_budget_left and sig.ticker in probe_eligible
        )

        result.append({
            "ticker": sig.ticker,
            "ensemble_signal": round(float(sig.ensemble_signal), 4),
            "lgbm_pred_return": round(pred_ret, 6),
            "lgbm_dir_prob": round(dir_prob, 4),
            "passes_pred_return_gate": passes_pred,
            "passes_dir_prob_gate": passes_dir,
            "passes_both_gates": passes_both,
            "passes_direction_gate": is_long_direction,
            "would_trade": (
                passes_both and is_long_direction
                and not cooldown_active and not probation_block
            ),
            "blocked_by": (
                []
                + (["pred_return_too_small"] if not passes_pred else [])
                + (["dir_prob_in_dead_zone"] if not passes_dir else [])
                + (["long_only_direction_blocked"] if not is_long_direction else [])
                + (["ticker_cooldown"] if cooldown_active else [])
                + (["kelly_probation"] if probation_block else [])
                + (["managed_heat_too_high"] if managed_heat >= 0.80 else [])
            ),
        })

    return result

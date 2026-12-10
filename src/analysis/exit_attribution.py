"""H47 — Per-exit-type PnL attribution for a closed-trade window.

Answers the question: "Where does the edge (or hole) live in the current
strategy?" by splitting the closed-trade pool into exit-reason buckets and
computing standard performance stats for each.

No DB, no Railway — accepts a plain list of trade dicts (as returned by the
/trades endpoint or by deserialising the live-snapshot trades.json).

Usage::

    from src.analysis.exit_attribution import compute_exit_attribution
    attribution = compute_exit_attribution(trades_list)

The returned dict maps exit_reason → ExitBucketStats.  Callers that want
the raw numbers can also call :func:`bucket_trades` and work with the lists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExitBucketStats:
    """Aggregate performance for one exit-reason bucket."""

    exit_reason: str
    n: int
    n_wins: int
    n_losses: int
    win_rate: float
    gross_profit: float    # sum of positive pnl
    gross_loss: float      # sum of abs(negative pnl), always >= 0
    net_pnl: float
    profit_factor: float   # gross_profit / gross_loss; inf when gross_loss == 0
    expectancy: float      # net_pnl / n
    max_win: float
    max_loss: float        # most negative pnl (a loss), 0.0 if no losses


@dataclass
class _Accumulator:
    pnls: list[float] = field(default_factory=list)

    def add(self, pnl: float) -> None:
        self.pnls.append(pnl)

    def to_stats(self, exit_reason: str) -> ExitBucketStats:
        n = len(self.pnls)
        if n == 0:
            return ExitBucketStats(
                exit_reason=exit_reason, n=0, n_wins=0, n_losses=0,
                win_rate=0.0, gross_profit=0.0, gross_loss=0.0,
                net_pnl=0.0, profit_factor=0.0, expectancy=0.0,
                max_win=0.0, max_loss=0.0,
            )
        wins = [p for p in self.pnls if p > 0.0]
        losses = [p for p in self.pnls if p < 0.0]
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))
        net_pnl = sum(self.pnls)
        pf = gross_profit / gross_loss if gross_loss > 0 else float("inf")
        return ExitBucketStats(
            exit_reason=exit_reason,
            n=n,
            n_wins=len(wins),
            n_losses=len(losses),
            win_rate=len(wins) / n,
            gross_profit=round(gross_profit, 2),
            gross_loss=round(gross_loss, 2),
            net_pnl=round(net_pnl, 2),
            profit_factor=round(pf, 3) if pf != float("inf") else float("inf"),
            expectancy=round(net_pnl / n, 2),
            max_win=round(max(wins, default=0.0), 2),
            max_loss=round(min(losses, default=0.0), 2),
        )


def bucket_trades(
    trades: list[dict[str, Any]],
    *,
    pnl_key: str = "pnl_usd",
    exit_key: str = "exit_reason",
    closed_only: bool = True,
) -> dict[str, list[float]]:
    """Group pnl_usd values by exit_reason.

    Args:
        trades: List of trade dicts from /trades or snapshot.
        pnl_key: Field name for the realised PnL (default "pnl_usd").
        exit_key: Field name for the exit reason (default "exit_reason").
        closed_only: When True, skip rows where pnl_key is None (open trades).

    Returns:
        Dict mapping exit_reason → list[float] of pnl values.
    """
    buckets: dict[str, list[float]] = {}
    for trade in trades:
        pnl = trade.get(pnl_key)
        if closed_only and pnl is None:
            continue
        reason = trade.get(exit_key) or "unknown"
        buckets.setdefault(reason, []).append(float(pnl))
    return buckets


def compute_exit_attribution(
    trades: list[dict[str, Any]],
    *,
    pnl_key: str = "pnl_usd",
    exit_key: str = "exit_reason",
    closed_only: bool = True,
) -> dict[str, ExitBucketStats]:
    """Compute per-exit-type performance stats for a list of closed trades.

    Args:
        trades: List of trade dicts from /trades or live-snapshot trades.json.
        pnl_key: Field name for the realised PnL.
        exit_key: Field name for the exit reason.
        closed_only: Skip trades where pnl_key is None (open positions).

    Returns:
        Dict mapping exit_reason → ExitBucketStats.  Also contains a special
        key ``"_all"`` with the aggregate across all exits.
    """
    buckets = bucket_trades(
        trades, pnl_key=pnl_key, exit_key=exit_key, closed_only=closed_only
    )
    result: dict[str, ExitBucketStats] = {}
    all_acc = _Accumulator()
    for reason, pnls in buckets.items():
        acc = _Accumulator()
        for p in pnls:
            acc.add(p)
            all_acc.add(p)
        result[reason] = acc.to_stats(reason)
    result["_all"] = all_acc.to_stats("_all")
    return result


def strategy_exits_only(
    trades: list[dict[str, Any]],
    *,
    pnl_key: str = "pnl_usd",
    exit_key: str = "exit_reason",
    exclude: tuple[str, ...] = ("integrity_broker_reconcile",),
) -> ExitBucketStats:
    """Return aggregate stats for strategy exits, excluding IBR and other noise.

    Args:
        trades: Original list of trade dicts (same as passed to
            :func:`compute_exit_attribution`).
        pnl_key: Field name for the realised PnL.
        exit_key: Field name for the exit reason.
        exclude: Exit reasons to drop before aggregating.

    Returns:
        A single :class:`ExitBucketStats` with key ``"_strategy_only"``.
    """
    filtered = [
        t for t in trades
        if t.get(pnl_key) is not None and t.get(exit_key) not in exclude
    ]
    attribution = compute_exit_attribution(
        filtered, pnl_key=pnl_key, exit_key=exit_key
    )
    stats = attribution.get("_all")
    if stats is None:
        return _Accumulator().to_stats("_strategy_only")
    # Return with corrected label
    return ExitBucketStats(
        exit_reason="_strategy_only",
        n=stats.n,
        n_wins=stats.n_wins,
        n_losses=stats.n_losses,
        win_rate=stats.win_rate,
        gross_profit=stats.gross_profit,
        gross_loss=stats.gross_loss,
        net_pnl=stats.net_pnl,
        profit_factor=stats.profit_factor,
        expectancy=stats.expectancy,
        max_win=stats.max_win,
        max_loss=stats.max_loss,
    )

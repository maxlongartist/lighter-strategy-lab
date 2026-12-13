"""Backtest metrics: win rate, avg R:R, expectancy, max drawdown.

Operates on a flat list of TradeResult records produced by the replay engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from strategy.types import SetupType


@dataclass
class TradeResult:
    """One completed trade (entry + exit) from a backtest or live session."""
    symbol: str
    setup_type: SetupType
    tier: int
    entry_price: float
    stop_price: float
    target_price: float
    exit_price: float
    exit_reason: str         # "tp" | "sl" | "flip_exit" | "eod"
    entry_time: int          # unix seconds
    exit_time: int
    size_usdc: float
    pnl_usdc: float
    pnl_r: float             # profit/loss in R-multiples (risk units)
    conviction_tier: int


@dataclass
class Metrics:
    total_trades: int
    wins: int
    losses: int
    win_rate: float          # 0..1
    avg_rr: float            # average R-multiple per trade
    expectancy: float        # avg R-multiple (same as avg_rr when all trades risk 1R)
    profit_factor: float     # gross_win / gross_loss in R
    max_drawdown_r: float    # worst peak-to-trough in R
    avg_win_r: float
    avg_loss_r: float
    by_tier: dict[int, dict[str, float]]   # per-tier breakdown
    by_model: dict[str, dict[str, float]]  # per-setup-type breakdown

    def summary(self) -> str:
        lines = [
            f"Trades: {self.total_trades}  Win rate: {self.win_rate:.1%}",
            f"Avg R:R: {self.avg_rr:.2f}  Expectancy: {self.expectancy:.2f}R",
            f"Profit factor: {self.profit_factor:.2f}  Max DD: {self.max_drawdown_r:.2f}R",
            f"Avg win: {self.avg_win_r:.2f}R  Avg loss: {self.avg_loss_r:.2f}R",
        ]
        for tier in sorted(self.by_tier):
            d = self.by_tier[tier]
            lines.append(f"  Tier {tier}: n={int(d['n'])} WR={d['wr']:.1%} avgR={d['avg_r']:.2f}")
        return "\n".join(lines)


def compute(trades: list[TradeResult]) -> Metrics:
    if not trades:
        return Metrics(
            total_trades=0, wins=0, losses=0, win_rate=0.0, avg_rr=0.0,
            expectancy=0.0, profit_factor=0.0, max_drawdown_r=0.0,
            avg_win_r=0.0, avg_loss_r=0.0, by_tier={}, by_model={},
        )
    wins = [t for t in trades if t.pnl_r > 0]
    losses = [t for t in trades if t.pnl_r <= 0]
    win_rs = [t.pnl_r for t in wins]
    loss_rs = [t.pnl_r for t in losses]
    gross_win = sum(win_rs)
    gross_loss = abs(sum(loss_rs))

    # Max drawdown in R.
    peak = 0.0
    max_dd = 0.0
    running = 0.0
    for t in sorted(trades, key=lambda t: t.exit_time):
        running += t.pnl_r
        peak = max(peak, running)
        dd = peak - running
        max_dd = max(max_dd, dd)

    # Per-tier breakdown.
    by_tier: dict[int, dict[str, float]] = {}
    for t in trades:
        d = by_tier.setdefault(t.tier, {"n": 0, "wins": 0, "r_sum": 0.0})
        d["n"] += 1
        d["r_sum"] += t.pnl_r
        if t.pnl_r > 0:
            d["wins"] += 1
    for d in by_tier.values():
        n = d["n"]
        d["wr"] = d["wins"] / n
        d["avg_r"] = d["r_sum"] / n

    # Per-model breakdown.
    by_model: dict[str, dict[str, float]] = {}
    for t in trades:
        key = t.setup_type.value
        d = by_model.setdefault(key, {"n": 0, "wins": 0, "r_sum": 0.0})
        d["n"] += 1
        d["r_sum"] += t.pnl_r
        if t.pnl_r > 0:
            d["wins"] += 1
    for d in by_model.values():
        n = d["n"]
        d["wr"] = d["wins"] / n
        d["avg_r"] = d["r_sum"] / n

    return Metrics(
        total_trades=len(trades),
        wins=len(wins),
        losses=len(losses),
        win_rate=len(wins) / len(trades),
        avg_rr=sum(t.pnl_r for t in trades) / len(trades),
        expectancy=sum(t.pnl_r for t in trades) / len(trades),
        profit_factor=gross_win / gross_loss if gross_loss > 0 else float("inf"),
        max_drawdown_r=max_dd,
        avg_win_r=sum(win_rs) / len(win_rs) if win_rs else 0.0,
        avg_loss_r=sum(loss_rs) / len(loss_rs) if loss_rs else 0.0,
        by_tier=by_tier,
        by_model=by_model,
    )

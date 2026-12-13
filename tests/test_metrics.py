"""Unit tests for backtest metrics."""

import pytest

from backtest.metrics import TradeResult, compute
from strategy.types import SetupType


def _trade(symbol, tier, entry, exit_p, pnl_r, exit_reason="tp", t=0) -> TradeResult:
    return TradeResult(
        symbol=symbol, setup_type=SetupType.M1_ACCUMULATION, tier=tier,
        entry_price=entry, stop_price=entry * 0.95, target_price=entry * 1.10,
        exit_price=exit_p, exit_reason=exit_reason, entry_time=t, exit_time=t + 100,
        size_usdc=1000, pnl_usdc=pnl_r * 100, pnl_r=pnl_r, conviction_tier=tier,
    )


class TestMetrics:
    def test_empty(self):
        m = compute([])
        assert m.total_trades == 0
        assert m.win_rate == 0.0

    def test_all_winners(self):
        trades = [_trade("ETH", 1, 100, 110, 2.0) for _ in range(5)]
        m = compute(trades)
        assert m.total_trades == 5
        assert m.wins == 5
        assert m.win_rate == 1.0
        assert m.avg_rr == 2.0

    def test_mixed(self):
        trades = [
            _trade("ETH", 1, 100, 110, 2.0),
            _trade("ETH", 2, 100, 95, -1.0),
            _trade("ETH", 1, 100, 115, 3.0),
        ]
        m = compute(trades)
        assert m.total_trades == 3
        assert m.win_rate == pytest.approx(2 / 3)
        assert m.avg_rr == pytest.approx((2.0 - 1.0 + 3.0) / 3)
        assert m.profit_factor == pytest.approx(5.0 / 1.0)
        assert m.max_drawdown_r == 1.0  # only one losing trade

    def test_max_drawdown(self):
        # Sequence: +2, +2, -3, -1 => peak 4, trough -1, DD=5
        trades = [
            _trade("ETH", 1, 100, 110, 2.0, t=1),
            _trade("ETH", 1, 100, 110, 2.0, t=2),
            _trade("ETH", 2, 100, 85, -3.0, t=3),
            _trade("ETH", 2, 100, 95, -1.0, t=4),
        ]
        m = compute(trades)
        # peak after 2 trades = 4.0. final = 2+2-3-1 = 0. DD = 4 - 0 = 4? No: DD measured as peak-to-trough.
        # Running: 2, 4, 1, 0. peak=4. min after peak=0. DD=4.
        assert m.max_drawdown_r == 4.0

    def test_per_tier_breakdown(self):
        trades = [
            _trade("ETH", 1, 100, 110, 2.0),
            _trade("ETH", 1, 100, 110, 2.0),
            _trade("ETH", 2, 100, 95, -1.0),
        ]
        m = compute(trades)
        assert 1 in m.by_tier and 2 in m.by_tier
        assert m.by_tier[1]["n"] == 2
        assert m.by_tier[1]["wr"] == 1.0
        assert m.by_tier[2]["n"] == 1
        assert m.by_tier[2]["wr"] == 0.0

    def test_summary_string(self):
        trades = [_trade("ETH", 1, 100, 110, 2.0)]
        m = compute(trades)
        s = m.summary()
        assert "Win rate" in s
        assert "Tier 1" in s

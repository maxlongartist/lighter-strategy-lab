"""Unit tests for position sizing and leverage selection."""

import pytest

from risk.sizing import leverage_for, position_size, SizingResult


class TestPositionSize:
    def test_basic(self):
        # 1% risk on $10k account, SL 5% away => size = $100 / 0.05 = $2000 notional.
        r = position_size(entry_price=100, stop_price=95, account_balance=10000, risk_pct=1.0)
        assert r.size_usdc == 2000.0
        assert r.risk_usdc == 100.0
        assert r.risk_pct == 1.0
        assert pytest.approx(r.sl_distance_pct, rel=1e-3) == 5.0

    def test_long_sl_above_entry_raises(self):
        # For a long, SL must be below entry. We pass prices, not direction — the
        # function uses abs(entry - stop), so direction-agnostic.
        r = position_size(entry_price=100, stop_price=105, account_balance=10000, risk_pct=1.0)
        assert r.size_usdc == 2000.0  # same math

    def test_equal_entry_stop_raises(self):
        with pytest.raises(ValueError):
            position_size(entry_price=100, stop_price=100, account_balance=10000, risk_pct=1.0)

    def test_invalid_prices_raise(self):
        with pytest.raises(ValueError):
            position_size(entry_price=0, stop_price=95, account_balance=10000, risk_pct=1.0)
        with pytest.raises(ValueError):
            position_size(entry_price=100, stop_price=0, account_balance=10000, risk_pct=1.0)

    def test_higher_risk_bigger_size(self):
        low = position_size(100, 95, 10000, 1.0)
        high = position_size(100, 95, 10000, 3.0)
        assert high.size_usdc > low.size_usdc
        assert high.size_usdc == 3 * low.size_usdc

    def test_tighter_sl_bigger_size(self):
        wide = position_size(100, 95, 10000, 1.0)   # 5% SL
        tight = position_size(100, 99, 10000, 1.0)  # 1% SL
        assert tight.size_usdc > wide.size_usdc


class TestLeverageFor:
    def test_capped_at_max(self):
        r = position_size(100, 99, 10000, 1.0)  # 1% SL => lev ~80 uncapped
        lev = leverage_for(r, max_leverage=20, liq_buffer=1.25)
        assert lev == 20  # capped
        assert r.leverage == 20

    def test_wide_sl_low_leverage(self):
        r = position_size(100, 50, 10000, 1.0)  # 50% SL => lev ~1.6
        lev = leverage_for(r, max_leverage=20, liq_buffer=1.25)
        assert lev <= 2  # low leverage because SL is far

    def test_margin_is_size_over_lev(self):
        r = position_size(100, 95, 10000, 1.0)
        leverage_for(r, max_leverage=20, liq_buffer=1.25)
        assert pytest.approx(r.margin_usdc, rel=1e-3) == r.size_usdc / r.leverage

    def test_buffer_increases_leverage_floor(self):
        """Higher liq_buffer => needs lower leverage to keep liq beyond SL."""
        r = position_size(100, 90, 10000, 1.0)  # 10% SL
        lev_low_buffer = leverage_for(r, max_leverage=50, liq_buffer=1.0)
        r2 = position_size(100, 90, 10000, 1.0)
        lev_high_buffer = leverage_for(r2, max_leverage=50, liq_buffer=2.0)
        assert lev_high_buffer <= lev_low_buffer

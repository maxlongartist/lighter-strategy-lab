"""Unit tests for candle rules: rejections, volume exhaustion, sequential structure."""

import pytest

from strategy.candle_rules import (
    bearish_rejection,
    bullish_rejection,
    early_accumulation,
    early_distribution,
    failed_breakout_high,
    failed_breakout_low,
    sequential_trend,
    volume_exhaustion,
)
from strategy.types import Bar, Direction


# --------------------------------------------------------------------------- #
# Rejection
# --------------------------------------------------------------------------- #
class TestRejection:
    def test_bearish_rejection(self):
        bar = Bar(t=0, o=105, h=110, l=98, c=100.5)  # body=4.5, upper_wick=5 -> > 2*4.5=9? No.
        # Fix: need red + wick > 2*body. o=105, c=100.5 => body=4.5, wick=5 -> 5 < 9. Need bigger wick.
        bar = Bar(t=0, o=105, h=120, l=99, c=100)  # body=5, upper_wick=15 -> 15 > 10. is_red (c<o).
        assert bearish_rejection(bar) is True

    def test_bearish_rejection_red_required(self):
        bar = Bar(t=0, o=105, h=120, l=99, c=100)  # same as above, is_red.
        assert bearish_rejection(bar) is True
        # Make it green — should NOT trigger bearish rejection.
        bar2 = Bar(t=0, o=100, h=120, l=99, c=105)  # body=5, wick=15 -> 15 > 10 but is_bull.
        assert bearish_rejection(bar2) is False

    def test_bullish_rejection(self):
        bar = Bar(t=0, o=95, h=96, l=80, c=100)  # body=5, lower_wick=15 -> 15 > 10. is_bull (c>=o).
        assert bullish_rejection(bar) is True

    def test_no_rejection(self):
        bar = Bar(t=0, o=100, h=105, l=98, c=102)  # body=2, upper_wick=3 -> only 1.5x
        assert bearish_rejection(bar) is False
        assert bullish_rejection(bar) is False


# --------------------------------------------------------------------------- #
# Failed breakout / breakdown
# --------------------------------------------------------------------------- #
class TestFailedBreakout:
    def test_failed_breakout_high(self):
        bar = Bar(t=0, o=100, h=105, l=99, c=99)
        assert failed_breakout_high(bar, prev_high=103) is True

    def test_not_failed_breakout(self):
        bar = Bar(t=0, o=100, h=105, l=99, c=104)
        assert failed_breakout_high(bar, prev_high=103) is False

    def test_failed_breakdown(self):
        bar = Bar(t=0, o=100, h=101, l=95, c=101)
        assert failed_breakout_low(bar, prev_low=97) is True


# --------------------------------------------------------------------------- #
# Volume exhaustion
# --------------------------------------------------------------------------- #
class TestVolumeExhaustion:
    def test_exhaustion_detected(self):
        bars = [
            Bar(t=0, o=100, h=100, l=95, c=96, v=1000),   # big volume
            Bar(t=1, o=96, h=97, l=94, c=95, v=500),       # declining
            Bar(t=2, o=95, h=96, l=93, c=94, v=200),       # declining more
            Bar(t=3, o=94, h=95, l=92, c=93.5, v=50),      # 95% drop from peak
            Bar(t=4, o=93.5, h=95, l=93, c=94, v=30),       # price stops declining
        ]
        # 30/1000 = 0.03 decline = 97% > 80%. Lowest = 92, last = 93 > 92 -> bounced.
        assert volume_exhaustion(bars) is True

    def test_no_exhaustion_still_falling(self):
        bars = [
            Bar(t=0, o=100, h=100, l=95, c=96, v=1000),
            Bar(t=1, o=96, h=97, l=94, c=95, v=500),
            Bar(t=2, o=95, h=96, l=93, c=94, v=200),
            Bar(t=3, o=94, h=95, l=91, c=92, v=50),    # still making new lows
            Bar(t=4, o=92, h=93, l=90, c=91, v=30),    # still falling
        ]
        assert volume_exhaustion(bars) is False


# --------------------------------------------------------------------------- #
# Sequential trend
# --------------------------------------------------------------------------- #
class TestSequentialTrend:
    def test_down(self):
        bars = [Bar(t=i, o=0, h=float(10 - i), l=float(8 - i), c=float(9 - i)) for i in range(4)]
        assert sequential_trend(bars) == Direction.DOWN

    def test_up(self):
        bars = [Bar(t=i, o=0, h=float(10 + i), l=float(8 + i), c=float(9 + i)) for i in range(4)]
        assert sequential_trend(bars) == Direction.UP

    def test_flat(self):
        bars = [Bar(t=i, o=0, h=10, l=8, c=9) for i in range(4)]
        assert sequential_trend(bars) == Direction.FLAT


# --------------------------------------------------------------------------- #
# Early accumulation / distribution
# --------------------------------------------------------------------------- #
class TestEarlyPatterns:
    def test_early_accumulation(self):
        bars = [Bar(t=i, o=0, h=10, l=float(i), c=5) for i in range(6)]
        assert early_accumulation(bars) is True

    def test_early_distribution(self):
        bars = [Bar(t=i, o=0, h=float(10 - i), l=0, c=5) for i in range(6)]
        assert early_distribution(bars) is True

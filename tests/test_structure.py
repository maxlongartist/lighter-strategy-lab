"""Unit tests for market structure: swing pivots and 6-candle 2-2-2 rule."""

import pytest

from strategy.structure import (
    find_swings,
    inside_bar,
    last_msh,
    last_msl,
    pair_direction,
    pair_valid,
    recent_trend,
    validate_222,
)
from strategy.types import Bar, Direction, SwingType


def _bars(ohlc_list: list[tuple]) -> list[Bar]:
    """Helper: [(o,h,l,c), ...] -> Bar list with ascending timestamps."""
    return [Bar(t=i, o=d[0], h=d[1], l=d[2], c=d[3]) for i, d in enumerate(ohlc_list)]


# --------------------------------------------------------------------------- #
# inside_bar
# --------------------------------------------------------------------------- #
class TestInsideBar:
    def test_a_inside_b(self):
        a = Bar(t=0, o=1, h=3, l=2, c=2.5)
        b = Bar(t=1, o=0, h=4, l=1, c=3)
        assert inside_bar(a, b) is True

    def test_b_inside_a(self):
        a = Bar(t=0, o=0, h=4, l=1, c=3)
        b = Bar(t=1, o=1, h=3, l=2, c=2.5)
        assert inside_bar(b, a) is True

    def test_no_overlap(self):
        a = Bar(t=0, o=1, h=5, l=0, c=4)
        b = Bar(t=1, o=2, h=6, l=1, c=5)
        assert inside_bar(a, b) is False


# --------------------------------------------------------------------------- #
# pair_valid / pair_direction
# --------------------------------------------------------------------------- #
class TestPair:
    def test_inside_bar_invalidates(self):
        a = Bar(t=0, o=1, h=3, l=2, c=2.5)
        b = Bar(t=1, o=0, h=4, l=1, c=3)
        assert pair_valid(a, b) is False

    def test_valid_pair(self):
        a = Bar(t=0, o=1, h=3, l=0, c=2)
        b = Bar(t=1, o=2, h=5, l=1, c=4)
        assert pair_valid(a, b) is True

    def test_direction_up(self):
        a = Bar(t=0, o=1, h=3, l=0, c=2)
        b = Bar(t=1, o=3, h=6, l=2, c=5)
        assert pair_direction(a, b) == Direction.UP

    def test_direction_down(self):
        a = Bar(t=0, o=5, h=6, l=3, c=4)
        b = Bar(t=1, o=3, h=4, l=1, c=2)
        assert pair_direction(a, b) == Direction.DOWN

    def test_direction_flat(self):
        a = Bar(t=0, o=2, h=3, l=1, c=2)
        b = Bar(t=1, o=2, h=3, l=1, c=2)
        assert pair_direction(a, b) == Direction.FLAT


# --------------------------------------------------------------------------- #
# 6-candle 2-2-2 rule
# --------------------------------------------------------------------------- #
class TestValidate222:
    def _make_222_bullish(self) -> list[Bar]:
        """2 up + 2 down + 2 up, no inside bars."""
        return [
            Bar(t=0, o=100, h=102, l=99, c=101),   # leg1: up
            Bar(t=1, o=101, h=103, l=100, c=102),   # leg1: up
            Bar(t=2, o=102, h=103, l=101, c=101),   # retrace: down
            Bar(t=3, o=101, h=102, l=100, c=100),   # retrace: down
            Bar(t=4, o=100, h=102, l=99, c=101),    # leg3: up
            Bar(t=5, o=101, h=104, l=100, c=103),   # leg3: up
        ]

    def _make_222_bearish(self) -> list[Bar]:
        return [
            Bar(t=0, o=104, h=105, l=102, c=103),
            Bar(t=1, o=103, h=104, l=100, c=101),
            Bar(t=2, o=101, h=103, l=100, c=102),
            Bar(t=3, o=102, h=104, l=101, c=103),
            Bar(t=4, o=103, h=104, l=101, c=102),
            Bar(t=5, o=102, h=103, l=99, c=100),
        ]

    def test_valid_bullish(self):
        bars = self._make_222_bullish()
        valid, d, reason = validate_222(bars)
        assert valid is True
        assert d == Direction.UP

    def test_valid_bearish(self):
        bars = self._make_222_bearish()
        valid, d, reason = validate_222(bars)
        assert valid is True
        assert d == Direction.DOWN

    def test_inside_bar_leg1_invalidates(self):
        bars = self._make_222_bullish()
        # Make bar[1] inside bar[0]: shrink bar[1] to be inside bar[0]'s range.
        bars[1] = Bar(t=1, o=100.5, h=101.5, l=99.5, c=101)
        valid, d, reason = validate_222(bars)
        assert valid is False
        assert "inside bar" in reason

    def test_inside_bar_retrace_invalidates(self):
        bars = self._make_222_bullish()
        # Make bar[3] inside bar[2]: bar[2] has h=103, l=101. bar[3] needs h<=103, l>=101.
        bars[3] = Bar(t=3, o=101.5, h=102.5, l=101.1, c=101.3)
        valid, d, reason = validate_222(bars)
        assert valid is False
        assert "inside bar" in reason

    def test_not_enough_bars(self):
        valid, _, _ = validate_222([Bar(t=0, o=1, h=2, l=0, c=1)])
        assert valid is False

    def test_wrong_sequence(self):
        bars = self._make_222_bullish()
        # Flip leg3 to down -> sequence becomes up/down/down, not 2-2-2.
        bars[5] = Bar(t=5, o=101, h=102, l=98, c=99)
        valid, d, reason = validate_222(bars)
        assert valid is False


# --------------------------------------------------------------------------- #
# Swing pivots
# --------------------------------------------------------------------------- #
class TestSwings:
    def test_simple_msh(self):
        """A high flanked by two lower highs => MSH."""
        bars = [
            Bar(t=0, o=1, h=2, l=0, c=1),
            Bar(t=1, o=1, h=2.5, l=0, c=1),  # not a pivot
            Bar(t=2, o=1, h=5, l=0, c=1),    # pivot high
            Bar(t=3, o=1, h=3, l=0, c=1),
            Bar(t=4, o=1, h=2, l=0, c=1),
        ]
        swings = find_swings(bars, strength=2)
        highs = [s for s in swings if s.is_high]
        assert len(highs) == 1
        assert highs[0].price == 5.0
        assert highs[0].index == 2

    def test_simple_msl(self):
        bars = [
            Bar(t=0, o=5, h=6, l=5, c=5),
            Bar(t=1, o=4, h=5, l=3, c=4),
            Bar(t=2, o=4, h=5, l=1, c=4),  # pivot low
            Bar(t=3, o=4, h=5, l=3, c=4),
            Bar(t=4, o=5, h=6, l=5, c=5),
        ]
        swings = find_swings(bars, strength=2)
        lows = [s for s in swings if s.is_low]
        assert len(lows) == 1
        assert lows[0].price == 1.0

    def test_no_pivots_too_short(self):
        bars = [Bar(t=i, o=1, h=2, l=0, c=1) for i in range(3)]
        assert find_swings(bars, strength=2) == []

    def test_last_msh_msl(self):
        bars = [
            Bar(t=0, o=1, h=5, l=2, c=4),      # h=5
            Bar(t=1, o=4, h=4, l=3, c=3.5),
            Bar(t=2, o=3, h=3, l=0, c=1),        # l=0, pivot low candidate
            Bar(t=3, o=1, h=2, l=1, c=1.5),
            Bar(t=4, o=1.5, h=3, l=1, c=2.5),
            Bar(t=5, o=2.5, h=6, l=2, c=5),      # h=6, pivot high candidate
            Bar(t=6, o=5, h=5.5, l=4, c=4.5),
            Bar(t=7, o=4.5, h=5, l=4, c=4.2),
            Bar(t=8, o=4.2, h=4.5, l=3, c=3.5),
            Bar(t=9, o=3.5, h=4, l=2, c=3),       # l=2, second low candidate
        ]
        swings = find_swings(bars, strength=2)
        highs = [s for s in swings if s.is_high]
        lows = [s for s in swings if s.is_low]
        assert len(highs) >= 1
        assert len(lows) >= 1
        assert last_msh(swings) is not None
        assert last_msl(swings) is not None


# --------------------------------------------------------------------------- #
# Recent trend
# --------------------------------------------------------------------------- #
class TestRecentTrend:
    def test_up(self):
        bars = [Bar(t=i, o=float(i), h=float(i+1), l=float(i), c=float(i+1)) for i in range(6)]
        assert recent_trend(bars) == Direction.UP

    def test_down(self):
        bars = [Bar(t=i, o=float(10-i), h=float(10-i+1), l=float(10-i), c=float(10-i)) for i in range(6)]
        assert recent_trend(bars) == Direction.DOWN

    def test_flat(self):
        bars = [Bar(t=i, o=1, h=2, l=0, c=1) for i in range(6)]
        assert recent_trend(bars) == Direction.FLAT

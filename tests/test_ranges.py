"""Unit tests for ranges: DL2, deviation classification, EQ confirmation."""

import pytest

from strategy.ranges import (
    atr,
    classify_extreme,
    compute_dl2,
    detect_range,
    range_confirmed_by_eq,
    update_deviations,
)
from strategy.types import Bar, Range


def _hlc(*triples) -> list[Bar]:
    return [Bar(t=i, o=0, h=h, l=l, c=c) for i, (h, l, c) in enumerate(triples)]


# --------------------------------------------------------------------------- #
# DL2
# --------------------------------------------------------------------------- #
class TestDL2:
    def test_basic(self):
        rh, rl = 100, 80
        dl_up, dl_dn = compute_dl2(rh, rl, 0.30)
        assert dl_up == 106.0   # 100 + 0.30 * 20
        assert dl_dn == 74.0   # 80  - 0.30 * 20

    def test_zero_factor(self):
        dl_up, dl_dn = compute_dl2(100, 80, 0.0)
        assert dl_up == 100.0
        assert dl_dn == 80.0


# --------------------------------------------------------------------------- #
# classify_extreme
# --------------------------------------------------------------------------- #
class TestClassifyExtreme:
    def _rng(self, rh=100, rl=80, dl_up=106, dl_dn=74):
        return Range(rh=rh, rl=rl, bar_start=0, bar_end=0,
                     dl_upper=dl_up, dl_lower=dl_dn)

    def test_inside(self):
        rng = self._rng()
        bar = Bar(t=0, o=90, h=95, l=85, c=90)
        assert classify_extreme(rng, bar) == "inside"

    def test_deviation_high_wick(self):
        rng = self._rng()
        bar = Bar(t=0, o=90, h=103, l=85, c=90)  # wick above 100, closes inside DL
        assert classify_extreme(rng, bar) == "dev_high"

    def test_deviation_low_wick(self):
        rng = self._rng()
        bar = Bar(t=0, o=90, h=95, l=77, c=90)
        assert classify_extreme(rng, bar) == "dev_low"

    def test_break_high(self):
        rng = self._rng()
        bar = Bar(t=0, o=100, h=108, l=100, c=107)  # closes above DL2
        assert classify_extreme(rng, bar) == "break_high"

    def test_break_low(self):
        rng = self._rng()
        bar = Bar(t=0, o=80, h=80, l=72, c=73)
        assert classify_extreme(rng, bar) == "break_low"


# --------------------------------------------------------------------------- #
# EQ confirmation
# --------------------------------------------------------------------------- #
class TestEQConfirmation:
    def test_touches_eq(self):
        rng = Range(rh=100, rl=80, bar_start=0, bar_end=4)
        bars = [
            Bar(t=0, o=95, h=98, l=85, c=90),
            Bar(t=1, o=88, h=92, l=88, c=91),  # EQ=90, low=88<90<high=92 -> touches
            Bar(t=2, o=95, h=97, l=87, c=95),
            Bar(t=3, o=95, h=96, l=86, c=96),
            Bar(t=4, o=95, h=95, l=85, c=92),
        ]
        assert range_confirmed_by_eq(rng, bars) is True

    def test_misses_eq(self):
        rng = Range(rh=100, rl=80, bar_start=0, bar_end=4)
        bars = [
            Bar(t=0, o=95, h=99, l=92, c=95),
            Bar(t=1, o=95, h=98, l=93, c=96),
            Bar(t=2, o=95, h=99, l=93, c=97),
            Bar(t=3, o=95, h=99, l=94, c=98),
            Bar(t=4, o=95, h=99, l=92, c=95),
        ]
        assert range_confirmed_by_eq(rng, bars) is False


# --------------------------------------------------------------------------- #
# ATR
# --------------------------------------------------------------------------- #
class TestATR:
    def test_basic(self):
        bars = [
            Bar(t=0, o=100, h=105, l=95, c=102),
            Bar(t=1, o=102, h=108, l=100, c=106),
            Bar(t=2, o=106, h=110, l=104, c=108),
        ]
        a = atr(bars, n=2)
        # TR[0] = max(108-100, |108-102|, |100-102|) = max(8,6,2) = 8
        # TR[1] = max(110-104, |110-106|, |104-106|) = max(6,4,2) = 6
        # avg = (8+6)/2 = 7
        assert a == 7.0

    def test_empty(self):
        assert atr([]) == 0.0


# --------------------------------------------------------------------------- #
# detect_range
# --------------------------------------------------------------------------- #
class TestDetectRange:
    def test_range_detected(self):
        bars = [
            Bar(t=0, o=95, h=100, l=80, c=90),
            Bar(t=1, o=90, h=98, l=82, c=88),
            Bar(t=2, o=88, h=99, l=83, c=91),
            Bar(t=3, o=91, h=97, l=85, c=89),
            Bar(t=4, o=89, h=96, l=84, c=90),
            Bar(t=5, o=90, h=95, l=86, c=92),
        ]
        rng = detect_range(bars)
        assert rng is not None
        assert rng.rh == 100.0
        assert rng.rl == 80.0
        assert rng.size == 20.0
        assert 88 < rng.eq < 92  # midpoint

    def test_too_flat_rejected(self):
        """Degenerate flat line (< 0.5 ATR) returns None."""
        # Need ATR to be meaningful: use bars with normal range THEN flat bars.
        bars = [Bar(t=i, o=100, h=100.01, l=99.99, c=100) for i in range(6)]
        rng = detect_range(bars, min_bars=6)
        # ATR of these nearly-flat bars is ~0.02, range size is 0.02. 0.02 >= 0.5*0.02 = 0.01.
        # This actually passes the threshold! The test data needs a larger preceding ATR.
        # Use bars with prior normal movement so ATR is higher, then flat window.
        all_bars = (
            [Bar(t=i, o=90+i, h=95+i, l=85+i, c=90+i) for i in range(6)] +  # normal ATR ~10
            [Bar(t=i+6, o=100, h=100.01, l=99.99, c=100) for i in range(6)]  # flat
        )
        rng = detect_range(all_bars, min_bars=6)
        assert rng is None  # size=0.02, ATR~10, 0.02 < 0.5*10

    def test_too_short(self):
        bars = [Bar(t=0, o=1, h=2, l=0, c=1)]
        assert detect_range(bars) is None

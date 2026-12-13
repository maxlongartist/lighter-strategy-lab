"""Unit tests for TCT models: M1/M2 accumulation & distribution."""

import pytest

from strategy.models import (
    detect_m1_accumulation,
    detect_m1_distribution,
    detect_m2_accumulation,
    detect_m2_distribution,
    fill_trade_plan,
)
from strategy.types import Bar, Range, SetupType


def _range(rh=100, rl=80, dl_up=106, dl_dn=74) -> Range:
    return Range(rh=rh, rl=rl, bar_start=0, bar_end=19,
                 dl_upper=dl_up, dl_lower=dl_dn)


def _bars_tapping_below(rl=80, dl_dn=74, taps: list[float] = None) -> list[Bar]:
    """Generate bars where some tap below RL at the given prices."""
    bars = []
    t = 0
    base = 85
    for price in taps or []:
        bars.append(Bar(t=t, o=base, h=base + 1, l=price, c=base + 0.5))
        t += 1
    # Pad out to 20 bars.
    for _ in range(t, 20):
        bars.append(Bar(t=t, o=base, h=base + 1, l=base - 1, c=base + 0.5))
        t += 1
    return bars


def _bars_tapping_above(rh=100, dl_up=106, taps: list[float] = None) -> list[Bar]:
    bars = []
    t = 0
    base = 95
    for price in taps or []:
        bars.append(Bar(t=t, o=base - 1, h=price, l=base - 1, c=base - 0.5))
        t += 1
    for _ in range(t, 20):
        bars.append(Bar(t=t, o=base, h=base + 1, l=base - 1, c=base - 0.5))
        t += 1
    return bars


# --------------------------------------------------------------------------- #
# M1 Accumulation (long): Tap3 < Tap2 < Tap1, all below RL.
# --------------------------------------------------------------------------- #
class TestM1Accumulation:
    def test_detected(self):
        rng = _range()
        # Three taps below RL: 78, 76, 74 (monotonic lower).
        bars = _bars_tapping_below(taps=[78, 76, 74])
        m = detect_m1_accumulation(bars, rng)
        assert m is not None
        assert m.type == SetupType.M1_ACCUMULATION
        assert m.is_long is True
        assert m.tap3.price < m.tap2.price < m.tap1.price

    def test_not_monotonic_rejected(self):
        rng = _range()
        # 78, 74, 76 -> not monotonic (Tap3 > Tap2).
        bars = _bars_tapping_below(taps=[78, 74, 76])
        m = detect_m1_accumulation(bars, rng)
        assert m is None

    def test_fewer_than_3_taps(self):
        rng = _range()
        bars = _bars_tapping_below(taps=[78, 76])
        m = detect_m1_accumulation(bars, rng)
        assert m is None

    def test_fill_trade_plan(self):
        rng = _range()
        bars = _bars_tapping_below(taps=[78, 76, 74])
        m = detect_m1_accumulation(bars, rng)
        assert m is not None
        m = fill_trade_plan(m, entry_price=82.0)
        assert m.entry == 82.0
        assert m.stop <= m.tap3.price  # beyond Tap3
        assert m.target == rng.rh       # opposite range extreme


# --------------------------------------------------------------------------- #
# M1 Distribution (short): Tap3 > Tap2 > Tap1, all above RH.
# --------------------------------------------------------------------------- #
class TestM1Distribution:
    def test_detected(self):
        rng = _range()
        bars = _bars_tapping_above(taps=[102, 104, 106])
        m = detect_m1_distribution(bars, rng)
        assert m is not None
        assert m.type == SetupType.M1_DISTRIBUTION
        assert m.is_short is True
        assert m.tap3.price > m.tap2.price > m.tap1.price

    def test_not_monotonic_rejected(self):
        rng = _range()
        bars = _bars_tapping_above(taps=[102, 106, 104])
        m = detect_m1_distribution(bars, rng)
        assert m is None

    def test_fill_trade_plan(self):
        rng = _range()
        bars = _bars_tapping_above(taps=[102, 104, 106])
        m = detect_m1_distribution(bars, rng)
        assert m is not None
        m = fill_trade_plan(m, entry_price=98.0)
        assert m.entry == 98.0
        assert m.stop >= m.tap3.price
        assert m.target == rng.rl


# --------------------------------------------------------------------------- #
# M2 Accumulation: Tap1, Tap2 (aggressive), Tap3 = higher low + liquidity sweep.
# --------------------------------------------------------------------------- #
class TestM2Accumulation:
    def test_detected_with_sweeps(self):
        rng = _range()
        # Tap3 (76) > Tap2 (74) = higher low. Pass sweeps >= 2.
        bars = _bars_tapping_below(taps=[78, 74, 76])
        m = detect_m2_accumulation(bars, rng, liquidity_sweeps=3, sweeps_min=2)
        assert m is not None
        assert m.type == SetupType.M2_ACCUMULATION
        assert m.tap3.price > m.tap2.price

    def test_rejected_no_sweeps(self):
        rng = _range()
        bars = _bars_tapping_below(taps=[78, 74, 76])
        m = detect_m2_accumulation(bars, rng, liquidity_sweeps=0, sweeps_min=2)
        assert m is None

    def test_rejected_lower_low(self):
        rng = _range()
        bars = _bars_tapping_below(taps=[78, 76, 74])  # still monotonic down
        m = detect_m2_accumulation(bars, rng, liquidity_sweeps=3, sweeps_min=2)
        assert m is None


# --------------------------------------------------------------------------- #
# M2 Distribution: Tap3 = lower high + liquidity sweep.
# --------------------------------------------------------------------------- #
class TestM2Distribution:
    def test_detected(self):
        rng = _range()
        bars = _bars_tapping_above(taps=[102, 106, 104])  # lower high
        m = detect_m2_distribution(bars, rng, liquidity_sweeps=3, sweeps_min=2)
        assert m is not None
        assert m.type == SetupType.M2_DISTRIBUTION
        assert m.tap3.price < m.tap2.price

    def test_rejected_higher_high(self):
        rng = _range()
        bars = _bars_tapping_above(taps=[102, 104, 106])  # still monotonic up
        m = detect_m2_distribution(bars, rng, liquidity_sweeps=3, sweeps_min=2)
        assert m is None

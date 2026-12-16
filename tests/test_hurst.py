"""Unit tests for Hurst cycle helpers."""

import pytest

from strategy.hurst import (
    confluence,
    constant_width_envelope,
    center_line,
    cycle_phase,
    estimate_subcycle,
    NOMINAL_CYCLES_DAYS,
    TRADABLE_CYCLES_DAYS,
)


class TestHurstConstants:
    def test_nominal_counts(self):
        assert len(NOMINAL_CYCLES_DAYS) == 12
        assert NOMINAL_CYCLES_DAYS[0] > NOMINAL_CYCLES_DAYS[-1]

    def test_tradable_short_cycles(self):
        for c in TRADABLE_CYCLES_DAYS:
            assert c <= 0.50 * 365.25 + 1  # <= ~6 months


class TestCyclePhase:
    def test_phase_0_at_start(self):
        ph = cycle_phase(epoch_anchor=0, now_unix=0, cycle_days=1)
        assert 0 <= ph < 0.01

    def test_phase_mid(self):
        ph = cycle_phase(epoch_anchor=0, now_unix=0.5 * 86400, cycle_days=1)
        assert 0.49 < ph < 0.51


class TestEstimateSubcycle:
    def test_basic(self):
        span = 21 * 7  # 21 weeks in days
        result = estimate_subcycle(span, 3)
        assert result == span / 3


class TestCenterLine:
    def test_midpoint(self):
        assert center_line(110, 90) == 100.0


class TestConstantWidthEnvelope:
    def test_basic(self):
        prices = [100, 101, 99, 100, 102, 98, 100, 101, 99, 100]
        result = constant_width_envelope(prices)
        assert result is not None
        upper, lower = result
        assert upper > lower
        assert all(lower <= p <= upper for p in prices)

    def test_empty(self):
        assert constant_width_envelope([]) is None


class TestConfluence:
    def test_structure(self):
        c = confluence(now_unix=0)
        assert hasattr(c, "near_cycle_low")
        assert hasattr(c, "nearest_cycle_days")
        assert 0 <= c.phase <= 1

    def test_phase_is_zero_at_cycle_low(self):
        c = confluence(now_unix=0)
        assert c.near_cycle_low is True
        assert c.phase == pytest.approx(0.0)
        assert c.nearest_cycle_days in TRADABLE_CYCLES_DAYS

    def test_phase_matches_cycle_phase_of_nearest_cycle(self):
        # Pick a time inside the shortest cycle; its phase must be reported as-is.
        shortest = min(TRADABLE_CYCLES_DAYS)
        now = 0.25 * shortest * 86400
        c = confluence(now_unix=now, tolerance=0.0)
        assert c.phase == pytest.approx(cycle_phase(now, c.nearest_cycle_days))
        assert 0 <= c.phase <= 1

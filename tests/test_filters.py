"""Unit tests for scoring filters: B1-B4, manipulation, conviction tiers."""

import datetime as dt
import pytest

from strategy.candle_rules import bearish_rejection, bullish_rejection
from strategy.filters import (
    ScoringContext,
    assign_tier,
    b1_rtz_score,
    b2_inefficiency_score,
    in_utc_window,
    manipulation_timing,
    score_model,
)
from strategy.types import (
    BScore,
    Bar,
    Manipulation,
    Range,
    SetupType,
    Swing,
    SwingType,
    Tap,
    TCTModel,
)


# --------------------------------------------------------------------------- #
# Manipulation timing
# --------------------------------------------------------------------------- #
class TestManipulationTiming:
    def _make(self, hour: int, minute: int = 0) -> dt.datetime:
        return dt.datetime(2026, 6, 16, hour, minute)

    def test_ny_open(self):
        ny = (dt.time(13, 30), dt.time(14, 30))
        assert manipulation_timing(self._make(13, 30), ny, (dt.time(7, 0), dt.time(8, 0)), False) is True
        assert manipulation_timing(self._make(14, 0), ny, (dt.time(7, 0), dt.time(8, 0)), False) is True
        assert manipulation_timing(self._make(14, 30), ny, (dt.time(7, 0), dt.time(8, 0)), False) is False

    def test_sunday(self):
        sunday = dt.datetime(2026, 6, 14, 15, 0)  # Sunday 15:00 UTC
        assert manipulation_timing(sunday, (dt.time(13, 30), dt.time(14, 30)),
                                  (dt.time(7, 0), dt.time(8, 0)), True) is True

    def test_no_sunday_flag(self):
        sunday = dt.datetime(2026, 6, 14, 15, 0)
        assert manipulation_timing(sunday, (dt.time(13, 30), dt.time(14, 30)),
                                  (dt.time(7, 0), dt.time(8, 0)), False) is False


# --------------------------------------------------------------------------- #
# Conviction tiers
# --------------------------------------------------------------------------- #
class TestConvictionTiers:
    def _m1(self) -> TCTModel:
        return TCTModel(
            type=SetupType.M1_ACCUMULATION,
            tap1=Tap(0, 74, True), tap2=Tap(1, 76, True), tap3=Tap(2, 78, True),
            range=Range(rh=100, rl=80, bar_start=0, bar_end=5, dl_upper=106, dl_lower=74),
        )

    def _m2(self) -> TCTModel:
        m = self._m1()
        m.type = SetupType.M2_ACCUMULATION
        return m

    def test_tier1_m1_all_b_double_manip(self):
        b = BScore(b1_rtz=0.8, b2_inefficiency=0.9, b3_target=True, b4_session=True)
        m = Manipulation(timing=True, technical=True)
        tier, _ = assign_tier(self._m1(), b, m)
        assert tier == 1

    def test_tier2_m1_all_b_single_manip(self):
        b = BScore(b1_rtz=0.8, b2_inefficiency=0.9, b3_target=True, b4_session=True)
        m = Manipulation(timing=True, technical=False)
        tier, _ = assign_tier(self._m1(), b, m)
        assert tier == 2

    def test_tier3_m1_most_b(self):
        b = BScore(b1_rtz=0.8, b2_inefficiency=0.9, b3_target=True, b4_session=False)
        m = Manipulation(timing=False, technical=False)
        tier, _ = assign_tier(self._m1(), b, m)
        assert tier == 3

    def test_tier4_m2_double_manip(self):
        b = BScore(b1_rtz=0.3, b2_inefficiency=0.3, b3_target=True, b4_session=True)
        m = Manipulation(timing=True, technical=True)
        tier, _ = assign_tier(self._m2(), b, m)
        assert tier == 4

    def test_tier6_m2_single_manip(self):
        b = BScore(b1_rtz=0.3, b2_inefficiency=0.3, b3_target=True, b4_session=False)
        m = Manipulation(timing=True, technical=False)
        tier, _ = assign_tier(self._m2(), b, m)
        assert tier == 6

    def test_score_model_checks_swings_on_aggressive_move_side(self):
        model = self._m1()
        bars = [Bar(t=i, o=80, h=81, l=79, c=80) for i in range(3)]
        ctx = ScoringContext(
            bars=bars, swings_before_move=[Swing(index=0, price=90, kind=SwingType.MSH, t=0)],
            now_utc=dt.datetime(2026, 6, 16, 15, 0),
            ny_window=(dt.time(13, 30), dt.time(14, 30)),
            london_window=(dt.time(7, 0), dt.time(8, 0)),
            sunday_flag=False,
        )
        # Long accumulation: aggressive move is down, so prior swing highs are not demand.
        assert score_model(model, ctx).manipulation.technical is True
        ctx.swings_before_move = [Swing(index=0, price=70, kind=SwingType.MSL, t=0)]
        assert score_model(model, ctx).manipulation.technical is False
        # Short distribution: aggressive move is up, so prior swing highs are supply.
        model.type = SetupType.M1_DISTRIBUTION
        assert score_model(model, ctx).manipulation.technical is True
        ctx.swings_before_move = [Swing(index=0, price=90, kind=SwingType.MSH, t=0)]
        assert score_model(model, ctx).manipulation.technical is False


# --------------------------------------------------------------------------- #
# B1 RTZ curvature
# --------------------------------------------------------------------------- #
class TestB1RTZ:
    def test_smooth_leg_high_score(self):
        bars = [Bar(t=i, o=0, h=float(80 + i), l=float(79 + i), c=float(80 + i)) for i in range(10)]
        rng = Range(rh=100, rl=80, bar_start=0, bar_end=9)
        score = b1_rtz_score(bars, rng)
        assert score > 0.5  # smooth slope = high

    def test_vertical_spike_low_score(self):
        bars = [Bar(t=0, o=80, h=81, l=79, c=80)]
        bars += [Bar(t=1, o=80, h=100, l=79, c=99)]  # one massive candle
        bars += [Bar(t=2, o=99, h=100, l=98, c=99)]
        rng = Range(rh=100, rl=80, bar_start=0, bar_end=2)
        score = b1_rtz_score(bars, rng)
        assert score < 0.5  # vertical = low quality


# --------------------------------------------------------------------------- #
# B2 range inefficiency
# --------------------------------------------------------------------------- #
class TestB2Inefficiency:
    def test_inefficient_on_discount_side(self):
        """Price concentrated in premium (top 3 deciles), discount empty => high inefficiency."""
        rng = Range(rh=100, rl=80, bar_start=0, bar_end=9)
        bars = [Bar(t=i, o=0, h=98, l=92, c=95) for i in range(10)]  # all near top
        score = b2_inefficiency_score(bars, rng, "discount")
        assert score > 0.5  # efficient in premium, inefficient in discount

    def test_efficient_on_both_sides(self):
        """Price spread across the whole range -> both sides have some time-at-price."""
        rng = Range(rh=100, rl=80, bar_start=0, bar_end=9)
        # Spread bars across all deciles: closes at 81, 83, 85, 87, 89, 91, 93, 95, 97, 99.
        bars = [Bar(t=i, o=0, h=float(80 + 2*i + 1), l=float(80 + 2*i - 1), c=float(81 + 2*i))
                for i in range(10)]
        score = b2_inefficiency_score(bars, rng, "discount")
        # Discount buckets (deciles 0,1,2) have 3 bars -> spent=0.3 -> score = 1 - 0.3/0.5 = 0.4
        assert 0.2 < score < 0.8

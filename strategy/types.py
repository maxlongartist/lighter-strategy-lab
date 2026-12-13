"""Shared strategy data types.

Candles here are plain dataclasses (independent of the SDK Candle) so the whole
strategy layer is testable with synthetic data and reusable in the backtester
without a live exchange connection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


@dataclass(frozen=True)
class Bar:
    """One OHLCV candle. `t` is the open timestamp (unix seconds)."""
    t: int
    o: float
    h: float
    l: float
    c: float
    v: float = 0.0

    @property
    def body(self) -> float:
        return abs(self.c - self.o)

    @property
    def upper_wick(self) -> float:
        return self.h - max(self.o, self.c)

    @property
    def lower_wick(self) -> float:
        return min(self.o, self.c) - self.l

    @property
    def is_bull(self) -> bool:
        return self.c >= self.o

    @property
    def is_red(self) -> bool:
        return self.c < self.o

    @property
    def range(self) -> float:
        return self.h - self.l


class Direction(str, Enum):
    UP = "up"
    DOWN = "down"
    FLAT = "flat"


class SwingType(str, Enum):
    MSH = "MSH"   # Market Structure High (swing high)
    MSL = "MSL"   # Market Structure Low (swing low)


@dataclass(frozen=True)
class Swing:
    """A confirmed swing pivot: an MSH (high) or MSL (low) at index `i`."""
    index: int
    price: float
    kind: SwingType
    t: int = 0

    @property
    def is_high(self) -> bool:
        return self.kind == SwingType.MSH

    @property
    def is_low(self) -> bool:
        return self.kind == SwingType.MSL


@dataclass
class Range:
    """A horizontal consolidation with defined high/low and deviation tracking.

    RH/RL are the range extremes. EQ is the midpoint. DL2 bands are computed via
    ranges.compute_dl2; stored here for convenience.
    """
    rh: float                       # range high
    rl: float                       # range low
    bar_start: int
    bar_end: int
    dl_upper: Optional[float] = None
    dl_lower: Optional[float] = None
    deviations_high: int = 0        # count of taps/deviations above RH
    deviations_low: int = 0         # count of taps/deviations below RL

    @property
    def eq(self) -> float:
        return 0.5 * (self.rh + self.rl)

    @property
    def size(self) -> float:
        return self.rh - self.rl

    @property
    def too_many_deviations(self) -> bool:
        """>3 deviations on either side => wrong-timeframe flag (per TF Range Growth)."""
        return max(self.deviations_high, self.deviations_low) > 3

    def price_side(self, price: float) -> str:
        """'premium' | 'discount' | 'eq' relative to range midpoint."""
        if price > self.eq:
            return "premium"
        if price < self.eq:
            return "discount"
        return "eq"


class SetupType(str, Enum):
    M1_ACCUMULATION = "M1_accumulation"     # long
    M2_ACCUMULATION = "M2_accumulation"     # long
    M1_DISTRIBUTION = "M1_distribution"     # short
    M2_DISTRIBUTION = "M2_distribution"     # short


@dataclass
class Tap:
    """One liquidity tap in a TCT model. `price` is the extreme, `deviated` True if beyond DL."""
    index: int
    price: float
    deviated: bool = False
    t: int = 0


@dataclass
class TCTModel:
    """A detected accumulation/distribution model with its 3 taps + entry/SL/target."""
    type: SetupType
    tap1: Tap
    tap2: Tap
    tap3: Tap
    range: Range
    # Trade plan (filled in by the engine once BoS confirms).
    entry: Optional[float] = None
    stop: Optional[float] = None
    target: Optional[float] = None
    confirmed: bool = False          # True once BoS past the MSP triggers entry
    flip_caution: bool = False       # deviations on both extremes pre-confirmation

    @property
    def is_long(self) -> bool:
        return self.type in (SetupType.M1_ACCUMULATION, SetupType.M2_ACCUMULATION)

    @property
    def is_short(self) -> bool:
        return self.type in (SetupType.M1_DISTRIBUTION, SetupType.M2_DISTRIBUTION)

    @property
    def direction(self) -> Direction:
        return Direction.UP if self.is_long else Direction.DOWN

    def rr(self) -> Optional[float]:
        """Risk:reward of the trade plan, if fully specified."""
        if self.entry is None or self.stop is None or self.target is None:
            return None
        risk = abs(self.entry - self.stop)
        reward = abs(self.target - self.entry)
        if risk <= 0:
            return None
        return reward / risk


@dataclass
class BScore:
    """B1-B4 high-probability variable scores (0..1) + booleans."""
    b1_rtz: float = 0.0           # RTZ curvature quality
    b2_inefficiency: float = 0.0  # range inefficiency on reversal side
    b3_target: bool = False       # obvious technical target
    b4_session: bool = False      # session/manipulation alignment

    def met_count(self, b1_min: float, b2_min: float) -> int:
        n = 0
        n += 1 if self.b1_rtz >= b1_min else 0
        n += 1 if self.b2_inefficiency >= b2_min else 0
        n += 1 if self.b3_target else 0
        n += 1 if self.b4_session else 0
        return n

    @property
    def all_met(self) -> bool:
        return self.met_count(0.5, 0.5) == 4


@dataclass
class Manipulation:
    timing: bool = False
    technical: bool = False

    @property
    def double(self) -> bool:
        return self.timing and self.tactical

    # 'tactical' alias kept for clarity in scoring; technical==tactical here.
    @property
    def tactical(self) -> bool:
        return self.technical


@dataclass
class ScoredSetup:
    """A fully evaluated, scored setup ready for the engine to act on."""
    model: TCTModel
    bscore: BScore
    manipulation: Manipulation
    tier: int                       # 1 (best) .. 6 (worst)
    reasons: list[str] = field(default_factory=list)

    @property
    def is_high_conviction(self) -> bool:
        return self.tier <= 2

"""TCT models: M1/M2 accumulation & distribution detection.

TCT rules (from Model Mechanics, Pattern Reference):
- M1 (3-tap): Tap1 (range extreme) -> Tap2 (first deviation) -> Tap3 (further
  deviation, SAME sign as Tap2). Monotonic deviations on one side.
  - Accumulation (long): taps below RL; Tap3 lower than Tap2.
  - Distribution (short): taps above RH; Tap3 higher than Tap2.
- M2 (2-tap aggressive): Tap1 -> Tap2 (aggressive deviation) -> Tap3 = higher low
  (accumulation) or lower high (distribution). Tap3 must mitigate extreme demand/
  supply or grab extreme liquidity. (Heuristic proxy: Tap3 sweeps >=N prior swings.)
- Entry: on bullish/bearish BoS past the MSP between Tap2 and Tap3.
- Stop: beyond Tap3 extreme. Target: opposite range extreme (always).
- Flip caution: deviations present on BOTH range extremes pre-confirmation.
"""

from __future__ import annotations

import math

from strategy.types import Bar, Direction, Range, SetupType, TCTModel, Tap


def _sign(x: float) -> int:
    return 0 if math.isclose(x, 0.0) else (1 if x > 0 else -1)


def _taps_below(bars: list[Bar], rl: float, dl_lower: float) -> list[Tap]:
    """Find taps below RL (deviations that didn't close beyond DL_lower)."""
    taps: list[Tap] = []
    for i, b in enumerate(bars):
        if b.l < rl and b.c >= dl_lower:        # wicked below RL, closed inside DL
            taps.append(Tap(index=i, price=b.l, deviated=True, t=b.t))
        elif b.l < rl and b.c < rl:             # closed below RL but inside DL
            taps.append(Tap(index=i, price=b.l, deviated=True, t=b.t))
    return taps


def _taps_above(bars: list[Bar], rh: float, dl_upper: float) -> list[Tap]:
    taps: list[Tap] = []
    for i, b in enumerate(bars):
        if b.h > rh and b.c <= dl_upper:
            taps.append(Tap(index=i, price=b.h, deviated=True, t=b.t))
        elif b.h > rh and b.c > rh:
            taps.append(Tap(index=i, price=b.h, deviated=True, t=b.t))
    return taps


def _last_three_distinct(taps: list[Tap]) -> list[Tap] | None:
    """Collapse to the 3 most recent distinct taps (by index, no dups)."""
    if len(taps) < 3:
        return None
    return taps[-3:]


def detect_m1_accumulation(bars: list[Bar], rng: Range) -> TCTModel | None:
    """M1 accumulation: 3 taps below RL with Tap3 < Tap2 < ... monotonic lower."""
    if rng.dl_lower is None:
        return None
    taps = _taps_below(bars, rng.rl, rng.dl_lower)
    last3 = _last_three_distinct(taps)
    if not last3:
        return None
    t1, t2, t3 = last3
    # Monotonic deviations: each tap lower than the previous.
    if not (t3.price < t2.price < t1.price):
        return None
    return TCTModel(
        type=SetupType.M1_ACCUMULATION,
        tap1=t1, tap2=t2, tap3=t3, range=rng,
        flip_caution=rng.deviations_high > 0,
    )


def detect_m2_accumulation(bars: list[Bar], rng: Range,
                           liquidity_sweeps: int = 0,
                           sweeps_min: int = 2) -> TCTModel | None:
    """M2 accumulation: Tap1 -> Tap2 (aggressive) -> Tap3 = higher low.

    Tap3 must mitigate extreme demand or take extreme liquidity. We approximate
    "extreme liquidity" as `liquidity_sweeps >= sweeps_min`.
    """
    if rng.dl_lower is None:
        return None
    taps = _taps_below(bars, rng.rl, rng.dl_lower)
    if len(taps) < 3:
        return None
    t1, t2, t3 = taps[-3], taps[-2], taps[-1]
    if not (t3.price > t2.price):                 # higher low
        return None
    if liquidity_sweeps < sweeps_min:             # extreme liquidity requirement
        return None
    return TCTModel(
        type=SetupType.M2_ACCUMULATION,
        tap1=t1, tap2=t2, tap3=t3, range=rng,
        flip_caution=rng.deviations_high > 0,
    )


def detect_m1_distribution(bars: list[Bar], rng: Range) -> TCTModel | None:
    """M1 distribution: 3 taps above RH with Tap3 > Tap2 monotonic higher."""
    if rng.dl_upper is None:
        return None
    taps = _taps_above(bars, rng.rh, rng.dl_upper)
    last3 = _last_three_distinct(taps)
    if not last3:
        return None
    t1, t2, t3 = last3
    if not (t3.price > t2.price > t1.price):
        return None
    return TCTModel(
        type=SetupType.M1_DISTRIBUTION,
        tap1=t1, tap2=t2, tap3=t3, range=rng,
        flip_caution=rng.deviations_low > 0,
    )


def detect_m2_distribution(bars: list[Bar], rng: Range,
                           liquidity_sweeps: int = 0,
                           sweeps_min: int = 2) -> TCTModel | None:
    if rng.dl_upper is None:
        return None
    taps = _taps_above(bars, rng.rh, rng.dl_upper)
    if len(taps) < 3:
        return None
    t1, t2, t3 = taps[-3], taps[-2], taps[-1]
    if not (t3.price < t2.price):                 # lower high
        return None
    if liquidity_sweeps < sweeps_min:
        return None
    return TCTModel(
        type=SetupType.M2_DISTRIBUTION,
        tap1=t1, tap2=t2, tap3=t3, range=rng,
        flip_caution=rng.deviations_low > 0,
    )


def fill_trade_plan(model: TCTModel, entry_price: float) -> TCTModel:
    """Fill entry/stop/target once BoS confirms entry at `entry_price`.

    Stop beyond Tap3 extreme; target is always the opposite range extreme.
    """
    if model.is_long:
        stop = min(model.tap3.price, model.range.dl_lower or model.tap3.price)
        target = model.range.rh
    else:
        stop = max(model.tap3.price, model.range.dl_upper or model.tap3.price)
        target = model.range.rl
    model.entry = entry_price
    model.stop = stop
    model.target = target
    model.confirmed = True
    return model


def detect_models(bars: list[Bar], rng: Range,
                  liquidity_sweeps_low: int = 0,
                  liquidity_sweeps_high: int = 0,
                  sweeps_min: int = 2) -> list[TCTModel]:
    """Run all four detectors and return any that fire (priority: M1 > M2)."""
    out: list[TCTModel] = []
    # Accumulation side (longs): prefer M1, fall back to M2.
    m1a = detect_m1_accumulation(bars, rng)
    if m1a:
        out.append(m1a)
    else:
        m2a = detect_m2_accumulation(bars, rng, liquidity_sweeps_low, sweeps_min)
        if m2a:
            out.append(m2a)
    # Distribution side (shorts).
    m1d = detect_m1_distribution(bars, rng)
    if m1d:
        out.append(m1d)
    else:
        m2d = detect_m2_distribution(bars, rng, liquidity_sweeps_high, sweeps_min)
        if m2d:
            out.append(m2d)
    return out


def exit_signal(model: TCTModel, bars: list[Bar]) -> bool:
    """Per TCT Model Flipping: trend break against target direction => exit.

    Uses the 3-declining/rising closes micro-trend from candle_rules as the
    "trend break" proxy.
    """
    # Lazy import to avoid cycle.
    from strategy.candle_rules import sequential_trend

    trend = sequential_trend(bars[-6:])
    if model.is_long and trend == Direction.DOWN:
        return True
    if model.is_short and trend == Direction.UP:
        return True
    return False

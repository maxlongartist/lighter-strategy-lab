"""Standalone candle-pattern rules: rejections, volume exhaustion, sequential structure.

These are the deterministic "reference card" rules from the Pattern Library.
They're used both as primary signals (Bear/Bullish Rejection, Volume Exhaustion)
and as scoring inputs / exit proxies.
"""

from __future__ import annotations

from strategy.types import Bar, Direction


def bearish_rejection(bar: Bar, wick_to_body: float = 2.0) -> bool:
    """Upper wick > 2x body AND candle is red."""
    return bar.is_red and bar.body > 0 and bar.upper_wick > wick_to_body * bar.body


def bullish_rejection(bar: Bar, wick_to_body: float = 2.0) -> bool:
    """Lower wick > 2x body AND candle is green."""
    return bar.is_bull and bar.body > 0 and bar.lower_wick > wick_to_body * bar.body


def failed_breakout_high(bar: Bar, prev_high: float) -> bool:
    """New high + lower close => Tap-1 failed breakout."""
    return bar.h > prev_high and bar.c < prev_high


def failed_breakout_low(bar: Bar, prev_low: float) -> bool:
    """New low + higher close => Tap-1 failed breakdown."""
    return bar.l < prev_low and bar.c > prev_low


def volume_exhaustion(bars: list[Bar], decline_pct: float = 0.80,
                      lookback: int = 10) -> bool:
    """Volume exhaustion signature.

    1. Sharp move down on 2-3x average volume (a peak).
    2. Volume declines >= decline_pct from peak to bottom.
    3. Price stops making new lows.
    4. Immediate bounce above the low.

    We check the last `lookback` bars: find the peak-volume bar, confirm the
    most recent volume is <= (1-decline_pct)*peak, and that price has bounced
    above the lowest low in the window.
    """
    if len(bars) < 5:
        return False
    window = bars[-lookback:] if len(bars) >= lookback else bars
    vols = [b.v for b in window]
    peak = max(vols)
    if peak <= 0:
        return False
    peak_idx = vols.index(peak)
    # Volume must decline substantially AFTER the peak.
    after = window[peak_idx + 1:]
    if not after:
        return False
    last_vol = after[-1].v
    if last_vol > (1 - decline_pct) * peak:
        return False
    # Price stopped making new lows and bounced.
    lowest_low = min(b.l for b in window)
    last = window[-1]
    if last.l > lowest_low and last.c > lowest_low:
        return True
    return False


def sequential_trend(bars: list[Bar]) -> Direction:
    """3 declining closes -> DOWN; 3 rising closes -> UP; else FLAT."""
    if len(bars) < 4:
        return Direction.FLAT
    closes = [b.c for b in bars[-4:]]
    if all(closes[i] < closes[i - 1] for i in range(1, len(closes))):
        return Direction.DOWN
    if all(closes[i] > closes[i - 1] for i in range(1, len(closes))):
        return Direction.UP
    return Direction.FLAT


def early_distribution(bars: list[Bar]) -> bool:
    """6 consecutive lower highs => early distribution (reference card)."""
    if len(bars) < 6:
        return False
    highs = [b.h for b in bars[-6:]]
    return all(highs[i] < highs[i - 1] for i in range(1, len(highs)))


def early_accumulation(bars: list[Bar]) -> bool:
    """6 consecutive higher lows => early accumulation (reference card)."""
    if len(bars) < 6:
        return False
    lows = [b.l for b in bars[-6:]]
    return all(lows[i] > lows[i - 1] for i in range(1, len(lows)))

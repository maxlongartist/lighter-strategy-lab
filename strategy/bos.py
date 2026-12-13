"""Break of Structure (BoS) vs Swing Failure Pattern (SFP).

TCT rules (from Pattern Library):
- A BoS requires a candle CLOSE beyond an MSH (bullish break up) or MSL (down).
  A wick beyond without a close is NOT a BoS — it's an SFP.
- "Good BoS": closing price beyond the MS with good distance, AND at least 1
  candle spent beyond (the breaking candle doesn't count) before retracing.
- "Bad BoS": second candle immediately closes back inside, no distance.
- Multiple consecutive bad BoS = trend shift likely incoming.
- SFP outcomes (3):
  1. Full rotation to the other side.
  2. Reaction away without touching opposite MS -> wick extreme becomes the new MS.
  3. Immediate close beyond on the next candle -> still a valid BoS.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from strategy.structure import Swing
from strategy.types import Bar, Direction


class BreakKind(str, Enum):
    NONE = "none"
    BOS_GOOD = "bos_good"          # closed beyond + >=1 candle spent beyond
    BOS_BAD = "bos_bad"            # closed beyond but snapped straight back
    SFP = "sfp"                    # wicked beyond, no close


def check_break_up(bars: list[Bar], pivot: Swing,
                   candles_beyond_min: int = 1) -> tuple[BreakKind, float]:
    """Classify the most recent price action vs an MSH (looking for bullish BoS).

    Examines bars strictly after `pivot.index`. Returns (kind, breaking_close).
    """
    after = [b for b in bars[pivot.index + 1:] if b.t >= pivot.t]
    if not after:
        return BreakKind.NONE, 0.0
    last = after[-1]

    # SFP: a bar wicked above the MSH but closed back below.
    wicked_above = any(b.h > pivot.price for b in after)
    closed_above = any(b.c > pivot.price for b in after)

    if not closed_above:
        if wicked_above:
            return BreakKind.SFP, last.c
        return BreakKind.NONE, last.c

    # At least one close beyond. Determine good vs bad by counting candles spent
    # beyond the pivot BEFORE any close back inside.
    spent_beyond = 0
    snapped = False
    breaking_close = 0.0
    for b in after:
        if b.c > pivot.price:
            spent_beyond += 1
            breaking_close = max(breaking_close, b.c)
        else:
            if spent_beyond > 0:
                snapped = True
                break

    if spent_beyond - 1 < candles_beyond_min and snapped:
        # The breaking candle plus immediate snap = bad BoS.
        return BreakKind.BOS_BAD, breaking_close
    if spent_beyond >= candles_beyond_min + 1:
        return BreakKind.BOS_GOOD, breaking_close
    # Closed beyond this bar but no confirmation yet — treat as good-pending.
    return BreakKind.BOS_GOOD, breaking_close


def check_break_down(bars: list[Bar], pivot: Swing,
                     candles_beyond_min: int = 1) -> tuple[BreakKind, float]:
    """Classify price action vs an MSL (bearish BoS). Mirror of check_break_up."""
    after = [b for b in bars[pivot.index + 1:] if b.t >= pivot.t]
    if not after:
        return BreakKind.NONE, 0.0
    last = after[-1]

    wicked_below = any(b.l < pivot.price for b in after)
    closed_below = any(b.c < pivot.price for b in after)

    if not closed_below:
        if wicked_below:
            return BreakKind.SFP, last.c
        return BreakKind.NONE, last.c

    spent_beyond = 0
    snapped = False
    breaking_close = pivot.price * 1e9  # track min close below pivot
    for b in after:
        if b.c < pivot.price:
            spent_beyond += 1
            breaking_close = min(breaking_close, b.c)
        else:
            if spent_beyond > 0:
                snapped = True
                break

    if spent_beyond - 1 < candles_beyond_min and snapped:
        return BreakKind.BOS_BAD, breaking_close
    if spent_beyond >= candles_beyond_min + 1:
        return BreakKind.BOS_GOOD, breaking_close
    return BreakKind.BOS_GOOD, breaking_close


def domino_agrees(ltf_kind: BreakKind, mtf_kind: BreakKind,
                  direction: Direction) -> bool:
    """Domino Effect: LTF break should agree with MTF break in the trade direction.

    For a long: we want LTF & MTF to have broken UP (or not broken down).
    For a short: LTF & MTF broken DOWN (or not broken up).
    """
    good = {BreakKind.BOS_GOOD, BreakKind.BOS_BAD}  # any close-beyond counts as broken
    if direction == Direction.UP:
        ltf_ok = ltf_kind in good or ltf_kind == BreakKind.NONE
        mtf_ok = mtf_kind in good or mtf_kind == BreakKind.NONE
        return ltf_ok and mtf_ok
    if direction == Direction.DOWN:
        ltf_ok = ltf_kind in good or ltf_kind == BreakKind.NONE
        mtf_ok = mtf_kind in good or mtf_kind == BreakKind.NONE
        return ltf_ok and mtf_ok
    return False

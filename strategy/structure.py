"""Market structure: swing pivots (MSL/MSH) and the 6-candle 2-2-2 rule.

TCT rules implemented (from Pattern Library / Six Candle Rule):
- MSL/MSH found via pivot strength: a high with `strength` lower highs on each
  side => MSH; a low with `strength` higher lows on each side => MSL.
- 6-candle (2-2-2): 2 candles in trend direction + 2 retracing + 2 continuing.
  Inside-bar pairs (one candle's range fully inside the other's) disqualify the
  pair. The retracement count must come from the retracement leg itself.
- inside_bar(A, B) = A.h <= B.h AND A.l >= B.l  (A is inside B).
"""

from __future__ import annotations

from strategy.types import Bar, Direction, Swing, SwingType


def find_swings(bars: list[Bar], strength: int = 2) -> list[Swing]:
    """Return MSH/MSL pivots in chronological order.

    A pivot at index i requires `strength` bars on each side with strictly
    lower highs (for MSH) or higher lows (for MSL). Edges are never pivots.
    """
    n = len(bars)
    if n < 2 * strength + 1:
        return []
    swings: list[Swing] = []
    for i in range(strength, n - strength):
        h_i, l_i, t_i = bars[i].h, bars[i].l, bars[i].t
        is_high = all(bars[i].h > bars[i + k].h and bars[i].h > bars[i - k].h
                      for k in range(1, strength + 1))
        is_low = all(bars[i].l < bars[i + k].l and bars[i].l < bars[i - k].l
                     for k in range(1, strength + 1))
        # A bar can't be both; prefer the closer-to-extreme tiebreak.
        if is_high and is_low:
            # Treat as whichever is "more extreme" relative to neighbors' mean.
            nb_h = sum(bars[i + k].h + bars[i - k].h for k in range(1, strength + 1)) / (2 * strength)
            nb_l = sum(bars[i + k].l + bars[i - k].l for k in range(1, strength + 1)) / (2 * strength)
            is_high = (nb_h - h_i) < (l_i - nb_l)
            is_low = not is_high
        if is_high:
            swings.append(Swing(index=i, price=h_i, kind=SwingType.MSH, t=t_i))
        elif is_low:
            swings.append(Swing(index=i, price=l_i, kind=SwingType.MSL, t=t_i))
    return swings


def last_msh(swings: list[Swing]) -> Swing | None:
    return next((s for s in reversed(swings) if s.is_high), None)


def last_msl(swings: list[Swing]) -> Swing | None:
    return next((s for s in reversed(swings) if s.is_low), None)


def inside_bar(a: Bar, b: Bar) -> bool:
    """True if bar A's range is fully inside bar B's range."""
    return a.h <= b.h and a.l >= b.l


def pair_valid(a: Bar, b: Bar) -> bool:
    """A 2-candle pair counts only if neither is an inside bar of the other."""
    return not (inside_bar(a, b) or inside_bar(b, a))


def pair_direction(a: Bar, b: Bar) -> Direction:
    """Direction of a 2-candle pair by close progression (UP/DOWN/FLAT)."""
    if b.c > a.c:
        return Direction.UP
    if b.c < a.c:
        return Direction.DOWN
    return Direction.FLAT


def validate_222(bars: list[Bar], end: int | None = None) -> tuple[bool, Direction | None, str]:
    """Validate the 6-candle 2-2-2 rule ending at index `end` (default: last bar).

    Returns (valid, trend_direction, reason). A valid 2-2-2 needs:
      - 2 bars in trend direction, each pair valid (no inside bars)
      - 2 bars retracing against trend, each pair valid
      - 2 bars resuming trend, each pair valid
    """
    if end is None:
        end = len(bars) - 1
    if end < 5:
        return False, None, "not enough bars for 2-2-2"
    # Six consecutive bars ending at `end`:
    # idx: end-5 end-4 | end-3 end-2 | end-1 end
    b = bars[end - 5: end + 1]
    p1a, p1b = b[0], b[1]   # leg 1
    p2a, p2b = b[2], b[3]   # retracement
    p3a, p3b = b[4], b[5]   # leg 3

    if not pair_valid(p1a, p1b):
        return False, None, "leg1 pair has inside bar"
    if not pair_valid(p2a, p2b):
        return False, None, "retrace pair has inside bar"
    if not pair_valid(p3a, p3b):
        return False, None, "leg3 pair has inside bar"

    d1 = pair_direction(p1a, p1b)
    d2 = pair_direction(p2a, p2b)
    d3 = pair_direction(p3a, p3b)
    if d1 == Direction.FLAT or d2 == Direction.FLAT or d3 == Direction.FLAT:
        return False, None, "a pair is flat (no close progression)"

    # Bullish 2-2-2: up, down, up. Bearish: down, up, down.
    if d1 == Direction.UP and d2 == Direction.DOWN and d3 == Direction.UP:
        return True, Direction.UP, "valid bullish 2-2-2"
    if d1 == Direction.DOWN and d2 == Direction.UP and d3 == Direction.DOWN:
        return True, Direction.DOWN, "valid bearish 2-2-2"
    return False, None, f"sequence not 2-2-2 (got {d1.value},{d2.value},{d3.value})"


def recent_trend(bars: list[Bar], n: int = 6) -> Direction:
    """Coarse micro-trend over the last n closes (3 declining -> down, etc.)."""
    closes = [b.c for b in bars[-n:]] if len(bars) >= n else [b.c for b in bars]
    if len(closes) < 2:
        return Direction.FLAT
    up = sum(1 for i in range(1, len(closes)) if closes[i] > closes[i - 1])
    down = sum(1 for i in range(1, len(closes)) if closes[i] < closes[i - 1])
    if down >= 3 and down > up:
        return Direction.DOWN
    if up >= 3 and up > down:
        return Direction.UP
    return Direction.FLAT

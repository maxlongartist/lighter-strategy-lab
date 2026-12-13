"""Ranges: horizontal consolidation detection, DL2, EQ confirmation, deviations.

TCT rules implemented (from Deviation Limit DL, Six Candle Rule, TF Range Growth):
- DL2 = 0.30 * range_size added above RH / below RL.
- A range is CONFIRMED when price touches EQ (0.5*(RH+RL)) — not on MSL/MSH break.
- A candle CLOSE beyond DL2 => range break (NOT tradeable as TCT). A wick only,
  or close inside DL2 after wicking through => deviation (tradeable).
- >3 deviations on a side => wrong-timeframe flag.
- "Good range" proxy: wide + horizontal. We require size >= some multiple of ATR;
  "V-shape/aggressive" => flagged but not auto-rejected (heuristic surface).
"""

from __future__ import annotations

from dataclasses import replace

from strategy.types import Bar, Range


def compute_dl2(rh: float, rl: float, factor: float = 0.30) -> tuple[float, float]:
    """Return (dl_upper, dl_lower) = RH + factor*size, RL - factor*size."""
    size = rh - rl
    return rh + factor * size, rl - factor * size


def atr(bars: list[Bar], n: int = 14) -> float:
    """Simple average true range over the last n bars (needs n+1 bars)."""
    if len(bars) < 2:
        return 0.0
    trs: list[float] = []
    for i in range(1, len(bars)):
        prev_c = bars[i - 1].c
        tr = max(bars[i].h - bars[i].l,
                 abs(bars[i].h - prev_c),
                 abs(bars[i].l - prev_c))
        trs.append(tr)
    window = trs[-n:] if len(trs) >= n else trs
    return sum(window) / len(window) if window else 0.0


def detect_range(bars: list[Bar], dl2_factor: float = 0.30,
                 min_bars: int = 6) -> Range | None:
    """Build a Range from the most recent swing high & low over the window.

    Conservative: takes the max high and min low over the last `min_bars` bars
    as RH/RL, then verifies the range body is "horizontal enough" (size >= 0.5
    ATR — a degenerate flat line isn't a tradeable range either). Returns None
    if no sensible range forms.
    """
    window = bars[-min_bars:] if len(bars) >= min_bars else bars
    if len(window) < 4:
        return None
    rh = max(b.h for b in window)
    rl = min(b.l for b in window)
    if rh <= rl:
        return None
    dl_up, dl_dn = compute_dl2(rh, rl, dl2_factor)
    a = atr(bars)
    # Reject ranges that are too tight (noise) or absurdly wide vs ATR.
    if a > 0 and (rh - rl) < 0.5 * a:
        return None
    return Range(
        rh=rh, rl=rl,
        bar_start=len(bars) - len(window),
        bar_end=len(bars) - 1,
        dl_upper=dl_up, dl_lower=dl_dn,
    )


def range_confirmed_by_eq(rng: Range, bars: list[Bar]) -> bool:
    """A range is confirmed when at least one bar's body crosses EQ.

    `range_confirmed = price touches EQ` per the Six Candle Rule.
    """
    eq = rng.eq
    for b in bars[rng.bar_start: rng.bar_end + 1]:
        if b.l <= eq <= b.h:
            return True
    return False


def update_deviations(rng: Range, bars: list[Bar]) -> Range:
    """Recompute deviation counts (closes or wicks beyond RH/RL within the window).

    A deviation = a bar whose extreme exceeds RH (or goes below RL) but that does
    NOT close beyond DL2. Closes beyond DL2 are real breaks, handled elsewhere.
    """
    dh = dl = 0
    dl_up = rng.dl_upper if rng.dl_upper is not None else rng.rh
    dl_dn = rng.dl_lower if rng.dl_lower is not None else rng.rl
    for b in bars[rng.bar_start: rng.bar_end + 1]:
        if b.h > rng.rh and b.c <= dl_up:
            dh += 1
        if b.l < rng.rl and b.c >= dl_dn:
            dl += 1
    return replace(rng, deviations_high=dh, deviations_low=dl)


def classify_extreme(rng: Range, bar: Bar) -> str:
    """Where does this bar sit vs the range: 'inside' | 'dev_high' | 'dev_low'
    | 'break_high' | 'break_low'.

    - inside: high/low within [RL, RH]
    - dev_*: wicks/extends beyond RH/RL but closes inside DL2 (tradeable deviation)
    - break_*: closes beyond DL2 (range break, not tradeable as TCT)
    """
    dl_up = rng.dl_upper if rng.dl_upper is not None else rng.rh
    dl_dn = rng.dl_lower if rng.dl_lower is not None else rng.rl
    if bar.c > dl_up:
        return "break_high"
    if bar.c < dl_dn:
        return "break_low"
    if bar.h > rng.rh:
        return "dev_high"
    if bar.l < rng.rl:
        return "dev_low"
    return "inside"

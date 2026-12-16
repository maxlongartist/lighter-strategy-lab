"""Scoring filters: B1-B4 high-probability variables + manipulation + conviction tier.

Deterministic parts:
- B3 obvious target: boolean — opposite range extreme is the target by definition.
- B4 session alignment: from manipulation timing module.
- Manipulation timing: NY 13:30-14:30 UTC, Sunday, London window.
- Manipulation technical: no S/D on the left side of the aggressive move (proxy:
  count of prior swings on the move's side; 0 => manipulation).

Heuristic parts (explicitly approximations):
- B1 RTZ curvature: stddev of bar-to-bar slope normalized by range; smoother =>
  higher score. We measure the curvature of the leg from Tap2 to Tap3.
- B2 range inefficiency: time-at-price proxy. We bucket the last N bars by which
  decile of the range they traded in; concentration on the entry side's opposite
  => inefficiency on the reversal side => higher score.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass

from strategy.types import Bar, BScore, Manipulation, Range, ScoredSetup, Swing, TCTModel


# --------------------------------------------------------------------------- #
# Manipulation timing (deterministic, UTC-normalized).
# --------------------------------------------------------------------------- #
def in_utc_window(now: dt.datetime, start: dt.time, end: dt.time) -> bool:
    """Is `now` (assumed UTC) within [start, end)? Handles naive times."""
    t = now.timetz() if now.tzinfo is None else now.astimezone(dt.timezone.utc).timetz()
    # Normalize to naive comparison.
    t_naive = dt.time(t.hour, t.minute, t.second)
    if start <= end:
        return start <= t_naive < end
    # Wraps midnight (unlikely for session windows, but be safe).
    return t_naive >= start or t_naive < end


def manipulation_timing(now_utc: dt.datetime, ny_window: tuple[dt.time, dt.time],
                        london_window: tuple[dt.time, dt.time],
                        sunday_flag: bool) -> bool:
    if in_utc_window(now_utc, ny_window[0], ny_window[1]):
        return True
    if in_utc_window(now_utc, london_window[0], london_window[1]):
        return True
    if sunday_flag and now_utc.weekday() == 6:  # Sunday
        return True
    return False


# --------------------------------------------------------------------------- #
# Manipulation technical (heuristic).
# --------------------------------------------------------------------------- #
def manipulation_technical(swings_before_move: list[Swing], move_is_up: bool) -> bool:
    """Aggressive move = manipulation if NO significant S/D (swings) on its left.

    `swings_before_move`: swings occurring before the aggressive expansion.
    move_is_up: True if the suspicious move is upward (manip of highs).
    For an up-move, "left side" = prior swing HIGHS acting as supply.
    """
    if move_is_up:
        relevant = [s for s in swings_before_move if s.is_high]
    else:
        relevant = [s for s in swings_before_move if s.is_low]
    return len(relevant) == 0


# --------------------------------------------------------------------------- #
# B1 — RTZ curvature heuristic.
# --------------------------------------------------------------------------- #
def b1_rtz_score(leg_bars: list[Bar], rng: Range) -> float:
    """Score RTZ quality from the curvature of a leg of bars.

    Smooth, time-displaced legs (gentle slope, low variance) score higher.
    Vertical/sudden legs (one big candle) score low. Returns 0..1.
    """
    if len(leg_bars) < 2:
        return 0.0
    closes = [b.c for b in leg_bars]
    # Slopes between consecutive closes.
    slopes = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    if not slopes:
        return 0.0
    mean_slope = sum(slopes) / len(slopes)
    var = sum((s - mean_slope) ** 2 for s in slopes) / len(slopes)
    std = math.sqrt(var)
    size = rng.size or 1.0
    # Normalize std by range size; lower normalized std => smoother => higher.
    norm_std = std / size if size > 0 else std
    # Map: norm_std 0 -> 1.0 ; norm_std >= 0.10 -> 0.0
    score = max(0.0, min(1.0, 1.0 - norm_std / 0.10))
    # Penalize very short legs (rushed = lower RTZ quality).
    if len(leg_bars) < 3:
        score *= 0.6
    return score


# --------------------------------------------------------------------------- #
# B2 — range inefficiency heuristic via time-at-price proxy.
# --------------------------------------------------------------------------- #
def b2_inefficiency_score(bars: list[Bar], rng: Range, reversal_side: str) -> float:
    """Time-at-price proxy for range inefficiency on the reversal side.

    reversal_side: 'premium' (we're shorting from the top) or 'discount' (long
    from the bottom). We want the reversal side to have LOW time-at-price
    (inefficient) — i.e. price hasn't spent much time there => high score.
    """
    if not bars or rng.size <= 0:
        return 0.0
    buckets = [0] * 10
    for b in bars:
        frac = (b.c - rng.rl) / rng.size
        idx = min(9, max(0, int(frac * 10)))
        buckets[idx] += 1
    total = sum(buckets) or 1
    # Premium = top 3 deciles (7,8,9). Discount = bottom 3 (0,1,2).
    if reversal_side == "premium":
        spent = sum(buckets[7:]) / total
    elif reversal_side == "discount":
        spent = sum(buckets[:3]) / total
    else:
        spent = 0.5
    # Less time spent => higher inefficiency score. spent 0 -> 1.0 ; spent >=0.5 -> 0.0
    return max(0.0, min(1.0, 1.0 - spent / 0.5))


# --------------------------------------------------------------------------- #
# Conviction tier (1 best .. 6 worst), per Pattern Reference conviction ladder.
# --------------------------------------------------------------------------- #
def assign_tier(model: TCTModel, b: BScore, manip: Manipulation) -> tuple[int, list[str]]:
    """Return (tier, reasons). Mirrors the conviction ladder in the Pattern Library.

    1. M1 + all B1-B4 + double manipulation
    2. M1 + all B1-B4 + single manipulation
    3. M1 + most B1-B4
    4. M2 + double manipulation (== M1 conviction)
    5. extended tab / good RTZ
    6. M2 + single manipulation
    """
    is_m1 = model.type.value.startswith("M1")
    is_m2 = model.type.value.startswith("M2")
    all_b = b.all_met
    reasons: list[str] = []
    if is_m1 and all_b and manip.double:
        reasons.append("M1 + all B1-B4 + double manipulation")
        return 1, reasons
    if is_m1 and all_b and (manip.timing or manip.technical):
        reasons.append("M1 + all B1-B4 + single manipulation")
        return 2, reasons
    if is_m1 and b.b1_rtz >= 0.5 and b.b2_inefficiency >= 0.5:
        reasons.append("M1 + most B1-B4")
        return 3, reasons
    if is_m2 and manip.double:
        reasons.append("M2 + double manipulation (M1-level)")
        return 4, reasons
    if b.b1_rtz >= 0.6:
        reasons.append("extended tab / good RTZ")
        return 5, reasons
    reasons.append("M2 + single manipulation" if is_m2 else "low conviction")
    return 6, reasons


# --------------------------------------------------------------------------- #
# Top-level scorer.
# --------------------------------------------------------------------------- #
@dataclass
class ScoringContext:
    bars: list[Bar]
    swings_before_move: list[Swing]
    now_utc: dt.datetime
    ny_window: tuple[dt.time, dt.time]
    london_window: tuple[dt.time, dt.time]
    sunday_flag: bool
    b1_min: float = 0.5
    b2_min: float = 0.5


def score_model(model: TCTModel, ctx: ScoringContext) -> ScoredSetup:
    """Score a detected model and assign a conviction tier."""
    rng = model.range
    bars = ctx.bars

    # B1: curvature of the leg from Tap2 to Tap3.
    if 0 <= model.tap2.index <= model.tap3.index < len(bars):
        leg = bars[model.tap2.index: model.tap3.index + 1]
    else:
        leg = bars[-6:]
    b1 = b1_rtz_score(leg, rng)

    # B2: inefficiency on the reversal side.
    reversal_side = "discount" if model.is_long else "premium"
    b2 = b2_inefficiency_score(bars, rng, reversal_side)

    # B3: obvious target — opposite range extreme always qualifies.
    b3 = True

    # B4 + manipulation timing.
    manip_timing = manipulation_timing(
        ctx.now_utc, ctx.ny_window, ctx.london_window, ctx.sunday_flag
    )
    # Manipulation technical: aggressive move opposite the trade direction had no
    # swings on its left side.
    manip_tech = manipulation_technical(
        ctx.swings_before_move, move_is_up=not model.is_long
    )
    b4 = manip_timing  # session alignment

    bscore = BScore(b1_rtz=b1, b2_inefficiency=b2, b3_target=b3, b4_session=b4)
    manip = Manipulation(timing=manip_timing, technical=manip_tech)
    tier, reasons = assign_tier(model, bscore, manip)

    return ScoredSetup(model=model, bscore=bscore, manipulation=manip,
                       tier=tier, reasons=reasons)

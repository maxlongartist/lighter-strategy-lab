"""Strategy engine: orchestrate one market scan end to end.

Given a set of multi-timeframe candles for a market, produce a list of
ScoredSetups (possibly empty). Pure function — no I/O — so the backtester and
the live loop both call exactly the same code.

Pipeline per the TCT execution procedure:
  1. find_swings (HTF) -> structure
  2. detect_range + update_deviations -> Range (with DL2 + wrong-TF flag)
  3. range_confirmed_by_eq -> gate
  4. detect_models -> candidate TCT models
  5. score_model -> ScoredSetup with conviction tier
  6. BoS confirmation on LTF for the highest-tier setup (entry trigger)
"""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass

from strategy import bos, candle_rules, models, ranges, structure
from strategy.filters import ScoringContext, score_model
from strategy.types import Bar, Direction, ScoredSetup, Swing

log = logging.getLogger("lighter_tct_bot.engine")


@dataclass
class MarketCandles:
    """Multi-timeframe candle set for one market (domino Black/Red/Blue + entry)."""
    htf: list[Bar]   # Black — dominant structure, range source
    mtf: list[Bar]   # Red   — confirmation
    ltf: list[Bar]   # Blue  — pivot origin
    entry: list[Bar]  # entry TF — breaker BoS


def find_recent_swings(bars: list[Bar], strength: int) -> list[Swing]:
    return structure.find_swings(bars, strength=strength)


def scan_market(
    candles: MarketCandles,
    *,
    now_utc: dt.datetime,
    ny_window: tuple[dt.time, dt.time],
    london_window: tuple[dt.time, dt.time],
    sunday_flag: bool,
    dl2_factor: float = 0.30,
    swing_strength: int = 2,
    wrong_tf_max: int = 3,
    bos_candles_beyond_min: int = 1,
    b1_min: float = 0.5,
    b2_min: float = 0.5,
    sweeps_min: int = 2,
) -> list[ScoredSetup]:
    """Run the full detection+scoring pipeline. Returns scored setups (may be empty)."""
    htf = candles.htf
    if len(htf) < 8:
        return []

    # 1. Structure
    swings = find_recent_swings(htf, swing_strength)
    if len(swings) < 2:
        return []

    # 2. Range + DL2 + deviations
    rng = ranges.detect_range(htf, dl2_factor=dl2_factor)
    if rng is None:
        return []
    rng = ranges.update_deviations(rng, htf)
    if max(rng.deviations_high, rng.deviations_low) > wrong_tf_max:
        log.debug("range wrong-TF flag (devH=%d devL=%d) -> skip",
                  rng.deviations_high, rng.deviations_low)
        return []

    # 3. EQ confirmation gate
    if not ranges.range_confirmed_by_eq(rng, htf):
        log.debug("range not confirmed by EQ touch -> skip")
        return []

    # 4. Detect models. Liquidity-sweep counts from LTF swings beyond DL.
    sweeps_low = _count_sweeps_beyond(candles.ltf, rng.rl, below=True)
    sweeps_high = _count_sweeps_beyond(candles.ltf, rng.rh, below=False)
    candidates = models.detect_models(
        htf, rng,
        liquidity_sweeps_low=sweeps_low,
        liquidity_sweeps_high=sweeps_high,
        sweeps_min=sweeps_min,
    )
    if not candidates:
        return []

    # 5. Score each.
    scored: list[ScoredSetup] = []
    # Swings before the most recent aggressive move, for manipulation technical.
    swings_before = swings[:-1] if swings else []
    ctx = ScoringContext(
        bars=htf, swings_before_move=swings_before, now_utc=now_utc,
        ny_window=ny_window, london_window=london_window,
        sunday_flag=sunday_flag, b1_min=b1_min, b2_min=b2_min,
    )
    for m in candidates:
        s = score_model(m, ctx)
        # 6. BoS confirmation on entry TF for the MSP between Tap2 and Tap3.
        #    The MSP is the extreme swing between Tap2 and Tap3 opposite the move.
        confirmed, entry_price = _confirm_bos_entry(candles.entry, m, bos_candles_beyond_min)
        if confirmed and entry_price is not None:
            models.fill_trade_plan(m, entry_price)
        scored.append(s)
    return scored


def _count_sweeps_beyond(ltf: list[Bar], level: float, *, below: bool) -> int:
    """Count LTF bars that swept beyond `level` (wick only)."""
    if below:
        return sum(1 for b in ltf if b.l < level)
    return sum(1 for b in ltf if b.h > level)


def _confirm_bos_entry(entry_bars: list[Bar], model, candles_beyond_min: int) -> tuple[bool, float | None]:
    """Confirm LPSY breaker entry: BoS past the MSP between Tap2 and Tap3.

    For an accumulation (long), the MSP is the swing HIGH between Tap2 and Tap3.
    BoS up past it => enter on the breaker close. Mirror for distribution.
    """
    if len(entry_bars) < 6:
        return False, None
    # Look at entry-TF bars after Tap3's timestamp.
    after_t3 = [b for b in entry_bars if b.t >= model.tap3.t]
    if len(after_t3) < 3:
        return False, None
    if model.is_long:
        msp = max(b.h for b in after_t3[:-1])  # highest high before the last bar
        # BoS up: last bar closes above that MSP.
        last = after_t3[-1]
        if last.c > msp:
            return True, last.c
        return False, None
    else:
        msp = min(b.l for b in after_t3[:-1])
        last = after_t3[-1]
        if last.c < msp:
            return True, last.c
        return False, None


def should_exit(scored: ScoredSetup, bars: list[Bar]) -> bool:
    """TCT Model Flipping: trend break against target direction => exit."""
    return models.exit_signal(scored.model, bars)

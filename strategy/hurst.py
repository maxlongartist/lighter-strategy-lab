"""Hurst Time Cycle Theory — reference module + optional confluence filter.

From the Hurst notes in the Pattern Library:
- 12 nominal cycle durations (calendar), each ~half the next longer (2:1 nesting):
    18y, 9y, 4.5y, 3.0y, 1.5y(18mo), 1.0y(12mo), 0.75y(9mo),
    0.50y(6mo/26wk), 0.25y(3mo/13wk), 0.125y(6.5wk), 0.0625y(3.25wk),
    0.03125y(1.625wk)
- Frequency-division estimate: if N gallops between two envelope lows =>
  sub_cycle ~= envelope_span / N.
- Center line = (upper_envelope + lower_envelope) / 2 = TCT equilibrium.

v1 scope: expose the nominal durations and a simple "is the current bar near a
nominal cycle low" confluence check. Full envelope nesting is future work.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Nominal cycle durations in DAYS (calendar).
NOMINAL_CYCLES_DAYS = [
    18 * 365.25, 9 * 365.25, 4.5 * 365.25, 3.0 * 365.25, 1.5 * 365.25,
    1.0 * 365.25, 0.75 * 365.25, 0.50 * 365.25, 0.25 * 365.25,
    0.125 * 365.25, 0.0625 * 365.25, 0.03125 * 365.25,
]

# Short cycles (<= 6mo) are the ones relevant to intraday/swing perp trading.
TRADABLE_CYCLES_DAYS = [c for c in NOMINAL_CYCLES_DAYS if c <= 0.50 * 365.25]


@dataclass
class CycleConfluence:
    near_cycle_low: bool
    nearest_cycle_days: float
    phase: float  # 0..1 within the cycle (0 = at a low)


def estimate_subcycle(envelope_span_days: float, num_gallops: int) -> float:
    """If N gallops between two envelope lows => sub_cycle ~= span / N."""
    if num_gallops <= 0:
        return envelope_span_days
    return envelope_span_days / num_gallops


def cycle_phase(now_unix: float, cycle_days: float, epoch_anchor: float = 0.0) -> float:
    """Phase 0..1 within `cycle_days` from an arbitrary anchor.

    Hurst cycles aren't pinned to a calendar date in our data, so we use a
    rolling phase. The anchor is configurable; default 0 gives a stable mapping.
    """
    span_sec = cycle_days * 86400.0
    if span_sec <= 0:
        return 0.0
    elapsed = (now_unix - epoch_anchor) % span_sec
    return elapsed / span_sec


def confluence(now_unix: float, tolerance: float = 0.10) -> CycleConfluence:
    """Is `now` near a nominal cycle low (phase near 0) for any tradable cycle?

    tolerance: fraction of the cycle period either side of the low that counts
    as "near". Default 0.10 = within 10% of the cycle.
    """
    nearest = TRADABLE_CYCLES_DAYS[0]
    nearest_ph = cycle_phase(now_unix, nearest)
    nearest_dist = min(nearest_ph, 1.0 - nearest_ph)
    for c in TRADABLE_CYCLES_DAYS[1:]:
        ph = cycle_phase(now_unix, c)
        # Distance to nearest low (phase 0 or 1).
        dist = min(ph, 1.0 - ph)
        if dist < nearest_dist:
            nearest_dist = dist
            nearest_ph = ph
            nearest = c
    near = nearest_dist <= tolerance
    return CycleConfluence(near_cycle_low=near, nearest_cycle_days=nearest,
                           phase=nearest_ph)


def center_line(upper_envelope: float, lower_envelope: float) -> float:
    """Hurst center = mean of envelopes = TCT equilibrium."""
    return 0.5 * (upper_envelope + lower_envelope)


def constant_width_envelope(prices: list[float]) -> tuple[float, float] | None:
    """Construct a constant-width envelope enclosing ALL prices (rare outliers excepted).

    Uses mean +/- k*MAD for robustness; returns (upper, lower).
    """
    if not prices:
        return None
    med = sorted(prices)[len(prices) // 2]
    mad = sorted(abs(p - med) for p in prices)[len(prices) // 2] or 1.0
    k = 3.0  # ~99.7% coverage, discards obvious outliers
    return med + k * mad * 1.4826, med - k * mad * 1.4826

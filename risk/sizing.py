"""Position sizing and leverage selection.

TCT rules from Risk Management TCT:
- Risk 1-3% of total account per trade.
- Position Size = Risk Amount / (SL % / 100).
- Leverage: pick leverage so liquidation price is BEYOND the stop loss.
  leverage = position_size / margin. Risk stays the same as long as liq > SL.
- Isolated margin only (never cross).
"""

from __future__ import annotations

from dataclasses import dataclass



@dataclass
class SizingResult:
    size_usdc: float          # notional in USDC
    margin_usdc: float        # required margin
    leverage: int             # integer leverage for the order
    risk_usdc: float          # dollar risk (entry - SL) * size / entry
    risk_pct: float           # risk as % of account
    sl_distance_pct: float    # |entry - SL| / entry * 100


def position_size(
    entry_price: float,
    stop_price: float,
    account_balance: float,
    risk_pct: float,
) -> SizingResult:
    """Compute position size from risk budget and SL distance.

    Formula: size = Risk / (SL_pct / 100).
    """
    if entry_price <= 0 or stop_price <= 0:
        raise ValueError(f"invalid prices: entry={entry_price}, stop={stop_price}")
    sl_dist_pct = abs(entry_price - stop_price) / entry_price * 100
    if sl_dist_pct <= 0:
        raise ValueError(f"entry and stop are equal ({entry_price})")

    risk_usdc = account_balance * risk_pct / 100.0
    size_usdc = risk_usdc / (sl_dist_pct / 100.0)

    return SizingResult(
        size_usdc=size_usdc,
        margin_usdc=0,           # filled by leverage_for
        leverage=1,              # filled by leverage_for
        risk_usdc=risk_usdc,
        risk_pct=risk_pct,
        sl_distance_pct=sl_dist_pct,
    )


def leverage_for(sizing: SizingResult, max_leverage: int = 20,
                  liq_buffer: float = 1.25) -> int:
    """Pick the minimum leverage where liquidation is beyond SL.

    Liquidation for isolated margin perp ≈ entry ± (position / margin).
    We need: liq_distance >= liq_buffer * SL_distance.
    liq_distance ≈ entry / leverage (simplified).
    leverage >= entry / (liq_buffer * |entry - SL|).
    """
    if sizing.size_usdc <= 0:
        return 1
    # Simplified: liq_distance ≈ entry / leverage (in percent terms).
    # leverage >= 100 / (liq_buffer * sl_dist_pct)
    lev = int(100.0 / (liq_buffer * sizing.sl_distance_pct))
    lev = max(1, min(lev, max_leverage))
    sizing.leverage = lev
    sizing.margin_usdc = sizing.size_usdc / lev
    return lev

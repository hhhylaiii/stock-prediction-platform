"""Support and resistance from confirmed turning points (technical prereg section 5)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from apps.research.technical.pivots import Grid, Mask, Turns, recent_lows

LOOKBACK = 120


@dataclass(frozen=True)
class Levels:
    support: Grid
    resistance: Grid


def carry(prices: Grid) -> Grid:
    """Prices with each gap filled by the last one before it."""
    return pd.DataFrame(prices).ffill().to_numpy(dtype=np.float64)


def _highest(turns: Turns, usable: Mask, row: int) -> Grid:
    """Highest usable turning price of the last LOOKBACK rows; NaN without one."""
    recent = usable & (row - turns.rows <= LOOKBACK)
    best = np.where(recent, turns.prices, -np.inf).max(axis=1)
    return np.where(np.isfinite(best), best, np.nan)


def support_resistance(high: Grid, low: Grid, close: Grid) -> Levels:
    """Nearest turning low at or under the close, nearest turning high above it, per day and stock.

    Rows are trading days, oldest first; a day without a bar stands at the last close.
    """
    closes = carry(close)
    lows = np.where(np.isnan(low), closes, low)
    highs = np.where(np.isnan(high), closes, high)
    support = np.full(closes.shape, np.nan)
    resistance = np.full(closes.shape, np.nan)
    known = zip(recent_lows(lows), recent_lows(-highs), strict=True)
    for row, (under, over) in enumerate(known):
        level = closes[row][:, None]
        support[row] = _highest(under, under.prices <= level, row)
        resistance[row] = -_highest(over, over.prices < -level, row)
    return Levels(support, resistance)

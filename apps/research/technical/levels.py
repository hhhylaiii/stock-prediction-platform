"""Support and resistance from confirmed turning points (technical prereg section 5)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from apps.research.technical.pivots import NEVER, Grid, Mask, Rows, Turns, recent_lows

LOOKBACK = 120


@dataclass(frozen=True)
class Levels:
    """Prices with the rows of the bars they turned on, NEVER where there is no price."""

    support: Grid
    resistance: Grid
    support_row: Rows
    resistance_row: Rows


def carry(prices: Grid) -> Grid:
    """Prices with each gap filled by the last one before it."""
    return pd.DataFrame(prices).ffill().to_numpy(dtype=np.float64)


def _highest(turns: Turns, usable: Mask, row: int) -> tuple[Grid, Rows]:
    """Highest usable turning price of the last LOOKBACK rows and its latest row, if any."""
    recent = usable & (row - turns.rows <= LOOKBACK)
    prices = np.where(recent, turns.prices, -np.inf)
    at = np.arange(len(prices)), prices.argmax(axis=1)
    found = np.isfinite(prices[at])
    return np.where(found, prices[at], np.nan), np.where(found, turns.rows[at], NEVER)


def support_resistance(high: Grid, low: Grid, close: Grid) -> Levels:
    """Nearest turning low at or under the close, nearest turning high above it, per day and stock.

    Rows are trading days, oldest first; a day without a bar stands at the last close.
    """
    closes = carry(close)
    lows = np.where(np.isnan(low), closes, low)
    highs = np.where(np.isnan(high), closes, high)
    support = np.full(closes.shape, np.nan)
    resistance = np.full(closes.shape, np.nan)
    support_row, resistance_row = (np.full(closes.shape, NEVER, dtype=np.int64) for _ in range(2))
    known = zip(recent_lows(lows), recent_lows(-highs), strict=True)
    for row, (under, over) in enumerate(known):
        level = closes[row][:, None]
        support[row], support_row[row] = _highest(under, under.prices <= level, row)
        mirrored, resistance_row[row] = _highest(over, over.prices < -level, row)
        resistance[row] = -mirrored
    return Levels(support, resistance, support_row, resistance_row)

"""Flat hand-made markets for the technical book's tests."""

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from apps.research.technical.book import Quotes
from tests.research.conftest import weekday_calendar

FIRST = date(2016, 1, 4)
CALENDAR = weekday_calendar(FIRST, date(2016, 12, 30))
DAYS = list(CALENDAR.between(FIRST, date(2016, 12, 30)))


def quotes(days: int = 40, names: int = 1, **changed: Any) -> Quotes:
    """Bars flat at 100 with an ATR of 2 and every score at 1.0, and what the test changes."""
    shape = (days, names)
    flat = np.full(shape, 100.0)
    none = np.zeros(shape, dtype=bool)
    grids: dict[str, Any] = {
        "opens": flat,
        "highs": flat + 1,
        "lows": flat - 1,
        "closes": flat,
        "factor": np.ones(shape),
        "atr": np.full(shape, 2.0),
        "score": np.ones(shape),
        "limit_up_open": none,
        "limit_down_open": none,
        "limit_down_close": none,
        "delisted": np.full(names, days, dtype=np.int64),
    }
    return Quotes(DAYS[:days], [str(1000 + k) for k in range(names)], **{**grids, **changed})


def edited(grid: Any, cells: Any, value: Any) -> Any:
    out = grid.copy()
    out[cells] = value
    return out


def halted(market: Quotes, cells: Any) -> dict[str, Any]:
    """The price grids with no bar on the cells."""
    names = ("opens", "highs", "lows", "closes", "factor")
    return {name: edited(getattr(market, name), cells, np.nan) for name in names}


def locked(market: Quotes, cells: Any, price: float) -> dict[str, Any]:
    """The price grids with one limit-down price all day on the cells."""
    names = ("opens", "highs", "lows", "closes")
    grids = {name: edited(getattr(market, name), cells, price) for name in names}
    flags = ("limit_down_open", "limit_down_close")
    return {**grids, **{name: edited(getattr(market, name), cells, True) for name in flags}}


def weekdays(start: str, count: int) -> pd.DatetimeIndex:
    """The first count Mondays to Fridays from start."""
    days = pd.date_range(start, periods=2 * count + 7)
    return days[days.dayofweek < 5][:count]

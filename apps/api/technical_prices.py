"""Stored raw prices put on the latest day's basis and the exchange's ticks, for the pages."""

import math
from collections.abc import Collection
from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import Any

import numpy as np

from apps.api.stocks import PRICE_DIGITS
from apps.market.adjust import PRICE_COLUMNS
from apps.market.calendar import OutsideCalendarError, TradingDays
from apps.market.models import DailyPrice
from apps.research.pricelimit import tick_size

BARS = 30
LOOKBACK = 90
SLACK = 1e-6
CENTS = 2


class Way(Enum):
    """How a price between two ticks is shown: a stop never higher, a target never lower."""

    DOWN = "down"
    NEAREST = "nearest"
    UP = "up"


def on_tick(price: float, way: Way = Way.NEAREST) -> float:
    tick = float(tick_size(np.array([price]))[0])
    steps = price / tick
    if way is Way.DOWN:
        count = math.floor(steps + SLACK)
    elif way is Way.UP:
        count = math.ceil(steps - SLACK)
    else:
        count = math.floor(steps + 0.5 + SLACK)
    return round(count * tick, CENTS)


@dataclass(frozen=True)
class Basis:
    """The day a row's raw prices belong to, its factor and the stock's latest factor."""

    day: date
    factor: float | None
    latest: float | None

    def shown(self, raw: float | None, way: Way = Way.NEAREST) -> float | None:
        """The raw price on the latest day's basis, on a tick; None without a price or a bar."""
        if raw is None or self.factor is None or self.latest is None:
            return None
        return on_tick(raw * self.factor / self.latest, way)

    def fields(self) -> dict[str, Any]:
        return {"base_date": self.day, "base_factor": self.factor, "latest_factor": self.latest}


def _traded(row: dict[str, Any]) -> bool:
    """Whether the stock traded that day; a close without an open is a halt, as in the books."""
    return row["close"] is not None and (row["open"] or 0) > 0


@dataclass(frozen=True)
class Prices:
    """Each stock's stored bars through one day, oldest first, and its latest factor of all."""

    rows: dict[str, list[dict[str, Any]]]
    latest: dict[str, float]

    def basis(self, stock: str, day: date) -> Basis:
        found = (row["adj_factor"] for row in self.rows.get(stock, ()) if row["date"] == day)
        return Basis(day, next(found, None), self.latest.get(stock))

    def _rebased(self, row: dict[str, Any], column: str) -> float:
        factor: float = row["adj_factor"]
        return float(row[column]) * factor / self.latest[row["stock_id"]]

    def last_close(self, stock: str) -> tuple[date, float] | None:
        """The last traded close and its day, on the latest day's basis, carried over a halt."""
        for row in reversed(self.rows.get(stock, ())):
            if _traded(row):
                return row["date"], self._rebased(row, "close")
        return None

    def bars(self, stock: str) -> list[dict[str, Any]]:
        """The last traded bars on the latest day's basis."""
        traded = [
            row
            for row in self.rows.get(stock, ())
            if _traded(row) and all(row[column] is not None for column in PRICE_COLUMNS)
        ]
        return [
            {
                "date": row["date"],
                **{
                    column: round(self._rebased(row, column), PRICE_DIGITS)
                    for column in PRICE_COLUMNS
                },
            }
            for row in traded[-BARS:]
        ]


def load_prices(
    stocks: Collection[str], through: date, since: Collection[date], calendar: TradingDays
) -> Prices:
    """Bars of the last LOOKBACK sessions through a day, reaching back to every day in since."""
    try:
        start = calendar.shift(through, -LOOKBACK)
    except OutsideCalendarError:
        start = calendar.start
    start = min([start, *since])
    stored = DailyPrice.objects.filter(stock_id__in=stocks)
    rows: dict[str, list[dict[str, Any]]] = {}
    for row in (
        stored.filter(date__range=(start, through))
        .order_by("stock_id", "date")
        .values("stock_id", "date", "adj_factor", *PRICE_COLUMNS)
    ):
        rows.setdefault(row["stock_id"], []).append(row)
    newest = stored.filter(date__gte=start).order_by("stock_id", "-date").distinct("stock_id")
    return Prices(rows, dict(newest.values_list("stock_id", "adj_factor")))

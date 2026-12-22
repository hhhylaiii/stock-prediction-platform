"""The technical model's fit on every settled pool row of the database."""

from datetime import date

import numpy as np

from apps.market.calendar import TradingDays
from apps.market.models import StockMaster
from apps.research.models import TechnicalModel
from apps.research.technical.features import Values
from apps.research.technical.levels import support_resistance
from apps.research.technical.model import Rows
from apps.research.technical.pool import pool_part, pool_rows
from apps.research.technical.store import clear_temporary, freeze
from apps.research.universe import load_universe_panel

HISTORY_START = date(2010, 1, 4)
CHUNK = 250


def _levels(high: Values, low: Values, close: Values) -> tuple[Values, Values]:
    found = support_resistance(high, low, close)
    return found.support, found.resistance


def history_rows(through: date, calendar: TradingDays, chunk: int = CHUNK) -> Rows:
    """Every pool row up to the day, read a chunk of stocks at a time to bound the memory."""
    stocks = list(StockMaster.objects.order_by("stock_id").values_list("stock_id", flat=True))
    days = np.array(calendar.between(HISTORY_START, through), dtype="datetime64[D]")
    parts = []
    for at in range(0, len(stocks), chunk):
        panel = load_universe_panel(calendar, HISTORY_START, through, stocks[at : at + chunk])
        if len(panel):
            parts.append(pool_part(panel, days, _levels))
    return pool_rows(parts)


def fit_through(as_of: date, calendar: TradingDays) -> TechnicalModel:
    """Freeze a model fit through as_of, first used on the next session; needs the research lock."""
    clear_temporary()
    rows = history_rows(as_of, calendar)
    today = rows.dates == np.datetime64(as_of)
    latest = Rows(rows.dates[today], rows.listings[today], rows.features[today], rows.target[today])
    return freeze(rows, latest, as_of, calendar.shift(as_of, 1), calendar)

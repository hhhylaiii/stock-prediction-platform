"""How the technical list's two shadow books did: live, and in the backtest kept with the code.

scripts/technical_backtest.py writes the backtest file from the two result folders.
"""

import functools
import json
from collections.abc import Sequence
from datetime import date
from itertools import accumulate
from pathlib import Path
from typing import Any

import numpy as np
from django.db.models import Avg, Count, Max, Min, Q
from rest_framework.request import Request
from rest_framework.response import Response

from apps.api.envelope import envelope
from apps.api.stocks import RATIO_DIGITS
from apps.api.technical_state import MAIN_BOOK, main_lists
from apps.api.views import ReadOnlyView
from apps.market.models import IndexDaily, IndexId
from apps.research.metrics.turnover import yearly_turnover
from apps.research.models import BookPhase, TechnicalBookDay, TechnicalTrade
from apps.research.technical.costs import DISCOUNTED, FULL
from apps.research.technical.models import TechnicalBook
from apps.research.technical.position import Reason
from apps.research.technical.summary import YEAR_DAYS

BACKTEST = Path(__file__).with_name("technical_backtest.json")
TARGET_DAYS = 60
START_VALUE = 1.0
COSTS = {TechnicalBook.DISCOUNTED: DISCOUNTED.name, TechnicalBook.FULL: FULL.name}
STOPS = (Reason.STOP.value, Reason.GAP.value)
Row = dict[str, Any]


@functools.cache
def backtest_part() -> Row:
    data: Row = json.loads(BACKTEST.read_text(encoding="utf-8"))
    return data


def rounded(value: float | None) -> float | None:
    return None if value is None else round(value, RATIO_DIGITS)


def growth(values: Sequence[float]) -> Row:
    """Return and largest drawdown of a line that opens at its base; None before a second value."""
    if len(values) < 2:
        return {"return": None, "max_drawdown": None}
    peaks = accumulate(values, max)
    falls = (value / peak - 1 for value, peak in zip(values, peaks, strict=True))
    return {"return": rounded(values[-1] / values[0] - 1), "max_drawdown": rounded(min(falls))}


def turnover(traded: Sequence[float], values: Sequence[float]) -> float | None:
    """A year's turnover from the fills' trades and the values with their start before them."""
    if not traded:
        return None
    return rounded(yearly_turnover(np.array([0.0, *traded]), np.array(values), YEAR_DAYS))


def trades_part(cost: str) -> Row:
    """The trades one book put money in; the rate and the mean count only those it has left."""
    net, spent = f"net_{cost}", f"spent_{cost}"
    left = Q(exit_date__isnull=False)
    found = TechnicalTrade.objects.filter(**{f"{spent}__isnull": False}).aggregate(
        closed=Count("stock_id", filter=left),
        open=Count("stock_id", filter=~left),
        won=Count("stock_id", filter=left & Q(**{f"{net}__gt": 0})),
        avg_net=Avg(net, filter=left),
        stops=Count("stock_id", filter=left & Q(exit_reason__in=STOPS)),
    )
    closed = found["closed"]
    return {
        "closed": closed,
        "open": found["open"],
        "win_rate": rounded(found["won"] / closed) if closed else None,
        "avg_net": rounded(found["avg_net"]),
        "stops": found["stops"],
    }


def index_part(days: list[date]) -> Row:
    """TAIEX_TR over the first day's close; a missing close blanks its day, the first one all.

    Without the last day's close there is no return, as the books' runs a day further.
    """
    rows = IndexDaily.objects.filter(index_id=IndexId.TAIEX_TR, date__in=days)
    closes = {day: float(close) for day, close in rows.values_list("date", "close")}
    base = closes.get(days[0]) if days else None
    values = [closes[day] / base if base and day in closes else None for day in days]
    return {
        "points": [
            {"date": day, "value": rounded(value)} for day, value in zip(days, values, strict=True)
        ],
        **growth([] if values[-1:] == [None] else [value for value in values if value is not None]),
    }


def live_part() -> Row:
    """Both books and the index from the first signal day's close, where each is 1.0."""
    span = main_lists().aggregate(
        first=Min("signal_date"), last=Max("signal_date"), count=Count("signal_date")
    )
    fills: dict[str, list[Row]] = {}
    filled = TechnicalBookDay.objects.filter(phase=BookPhase.FILL).order_by("trade_date")
    for book, day, value, traded in filled.values_list("book", "trade_date", "value", "traded"):
        fills.setdefault(book, []).append({"trade_date": day, "value": value, "traded": traded})
    opening = [] if span["first"] is None else [span["first"]]
    books = {}
    for book, cost in COSTS.items():
        rows = fills.get(book, [])
        days = [*opening, *(row["trade_date"] for row in rows)]
        values = [START_VALUE for _ in opening] + [row["value"] for row in rows]
        books[cost] = {
            "points": [
                {"date": day, "value": rounded(value)}
                for day, value in zip(days, values, strict=True)
            ],
            **growth(values),
            "turnover": turnover([row["traded"] for row in rows], values),
            **trades_part(cost),
        }
    main = [*opening, *(row["trade_date"] for row in fills.get(MAIN_BOOK, []))]
    return {
        "start": span["first"],
        "last_signal": span["last"],
        "signal_days": span["count"],
        "target_days": TARGET_DAYS,
        "books": books,
        "index": index_part(main),
    }


class TechnicalPerformanceView(ReadOnlyView):
    def get(self, request: Request) -> Response:
        return envelope({"live": live_part(), "backtest": backtest_part()})

"""Raw daily bars for the stock page's technical chart, newest first, paged by date."""

from typing import Any

from django.db.models import Max, Min, Q
from rest_framework.request import Request
from rest_framework.response import Response

from apps.api.envelope import envelope
from apps.api.params import BarsQuery, parse
from apps.api.stocks import require_stock
from apps.api.views import ReadOnlyView
from apps.market.adjust import PRICE_COLUMNS
from apps.market.models import DailyPrice

AMOUNTS = ("volume", "turnover", "adj_factor")
FIELDS = ("date", *PRICE_COLUMNS, *AMOUNTS)


def raw_bar(row: dict[str, Any]) -> dict[str, Any]:
    prices = {key: None if row[key] is None else float(row[key]) for key in PRICE_COLUMNS}
    return {"date": row["date"], **prices, **{key: row[key] for key in AMOUNTS}}


class StockBarsView(ReadOnlyView):
    def get(self, request: Request, stock_id: str) -> Response:
        query = parse(BarsQuery, request)
        require_stock(stock_id)
        prices = DailyPrice.objects.filter(stock_id=stock_id)
        span = prices.aggregate(first=Min("date", filter=Q(close__isnull=False)), last=Max("date"))
        meta: dict[str, Any] = {
            "before": query.get("before"),
            "limit": query["limit"],
            "first_date": span["first"],
            "adjusted_to": span["last"],
            "anchor_factor": None,
            "next_before": None,
        }
        if span["first"] is None:
            return envelope([], meta)
        meta["anchor_factor"] = prices.get(date=span["last"]).adj_factor
        traded = prices.filter(close__isnull=False)
        if "before" in query:
            traded = traded.filter(date__lt=query["before"])
        rows = list(traded.order_by("-date").values(*FIELDS)[: query["limit"] + 1])
        page = rows[: query["limit"]]
        if len(rows) > len(page):
            meta["next_before"] = page[-1]["date"]
        return envelope([raw_bar(row) for row in page], meta)

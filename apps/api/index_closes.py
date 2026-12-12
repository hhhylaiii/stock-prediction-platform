"""Taiwan index closes for the stock chart's compare mode, over a bounded window."""

from typing import Any

from rest_framework.exceptions import NotFound
from rest_framework.request import Request
from rest_framework.response import Response

from apps.api.envelope import envelope
from apps.api.params import WindowQuery, parse
from apps.api.stock_chips import bounded
from apps.api.views import ReadOnlyView
from apps.market.models import IndexDaily, IndexId

COMPARABLE = (IndexId.TAIEX, IndexId.TPEX)


class IndexClosesView(ReadOnlyView):
    def get(self, request: Request, index_id: str) -> Response:
        query = parse(WindowQuery, request)
        if index_id not in COMPARABLE:
            raise NotFound(f"找不到可比較的指數 {index_id}。")
        start, end = bounded(query["start"], query["end"])
        rows = (
            IndexDaily.objects.filter(index_id=index_id, date__range=(start, end))
            .order_by("date")
            .values_list("date", "close")
        )
        data: list[dict[str, Any]] = [{"date": day, "close": float(close)} for day, close in rows]
        meta = {"index_id": index_id, "name": IndexId(index_id).label, "start": start, "end": end}
        return envelope(data, meta)

"""Chip, valuation, big-holder and event series for the stock chart, over a bounded date window."""

from collections import defaultdict
from datetime import date
from typing import Any

from rest_framework.exceptions import ValidationError
from rest_framework.request import Request
from rest_framework.response import Response

from apps.api.envelope import envelope
from apps.api.params import WindowQuery, parse
from apps.api.sessions import load_calendar
from apps.api.stocks import require_stock
from apps.api.views import ReadOnlyView
from apps.market.models import (
    DailyChip,
    DailyValuation,
    DispositionEvent,
    DispositionType,
    DividendEvent,
    FinancialStatement,
    MonthlyRevenue,
    WeeklyHolding,
)

MAX_SESSIONS = 1000
CHIP_FIELDS = (
    "fi_net",
    "it_net",
    "dealer_self_net",
    "dealer_hedge_net",
    "margin_balance",
    "margin_limit",
    "short_balance",
    "sbl_short_balance",
    "fi_holding_pct",
    "day_trade_volume",
)
VALUATION_FIELDS = ("pe", "pb", "dividend_yield")
BIG_LEVELS = range(12, 16)
TOP_LEVEL = 15
HOLDER_LEVELS = range(1, 16)
MARKED = (DispositionType.ATTENTION, DispositionType.DISPOSITION)


def window(request: Request, stock_id: str) -> tuple[date, date]:
    """The asked window, once the stock exists and the window spans at most 1,000 sessions."""
    query = parse(WindowQuery, request)
    require_stock(stock_id)
    return bounded(query["start"], query["end"])


def bounded(start: date, end: date) -> tuple[date, date]:
    """The window itself, refused when it spans more than 1,000 sessions of the calendar."""
    calendar = load_calendar()
    low, high = max(start, calendar.start), min(end, calendar.end)
    sessions = len(calendar.between(low, high)) if low <= high else 0
    if sessions > MAX_SESSIONS:
        detail = f"視窗最多 {MAX_SESSIONS:,} 個交易日，這次是 {sessions:,} 個。"
        raise ValidationError({"start": [detail]})
    return start, end


def chip_rows(stock_id: str, start: date, end: date) -> list[dict[str, Any]]:
    """One row per date with chips or valuations; a column missing that day stays null."""
    days: dict[date, dict[str, Any]] = defaultdict(
        lambda: dict.fromkeys((*CHIP_FIELDS, *VALUATION_FIELDS))
    )
    span = {"stock_id": stock_id, "date__range": (start, end)}
    for row in DailyChip.objects.filter(**span).values("date", *CHIP_FIELDS):
        days[row.pop("date")].update(row)
    for row in DailyValuation.objects.filter(**span).values("date", *VALUATION_FIELDS):
        days[row.pop("date")].update(row)
    return [{"date": day, **days[day]} for day in sorted(days)]


def holder_rows(stock_id: str, start: date, end: date) -> list[dict[str, Any]]:
    """Per TDCC week: the share held in lots above 400 and above 1,000, and the holder count."""
    rows = WeeklyHolding.objects.filter(
        stock_id=stock_id, data_date__range=(start, end), level__in=HOLDER_LEVELS
    ).values("data_date", "publish_date", "level", "holders", "pct")
    weeks: dict[date, dict[str, Any]] = {}
    for row in rows.order_by("data_date", "level"):
        week = weeks.setdefault(
            row["data_date"],
            {
                "data_date": row["data_date"],
                "publish_date": row["publish_date"],
                "above_400_pct": None,
                "above_1000_pct": None,
                "holders": 0,
            },
        )
        week["holders"] += row["holders"]
        if row["level"] in BIG_LEVELS:
            week["above_400_pct"] = (week["above_400_pct"] or 0.0) + row["pct"]
        if row["level"] == TOP_LEVEL:
            week["above_1000_pct"] = row["pct"]
    return list(weeks.values())


def event_rows(stock_id: str, start: date, end: date) -> list[dict[str, Any]]:
    """Ex-dates, revenue and statement announcements, attention and disposition starts, by date."""
    span = {"stock_id": stock_id, "announce_date__range": (start, end)}
    dividends = DividendEvent.objects.filter(stock_id=stock_id, ex_date__range=(start, end))
    statements = FinancialStatement.objects.filter(**span).values("announce_date", "period")
    marks = DispositionEvent.objects.filter(
        stock_id=stock_id, start_date__range=(start, end), type__in=MARKED
    )
    events = [
        {
            "date": dividend.ex_date,
            "kind": "ex_dividend",
            "cash_dividend": float(dividend.cash_dividend),
            "stock_dividend": float(dividend.stock_dividend),
            "announce_date": dividend.announce_date,
        }
        for dividend in dividends
    ]
    events += [
        {"date": revenue.announce_date, "kind": "revenue", "period": revenue.period}
        for revenue in MonthlyRevenue.objects.filter(**span).only("announce_date", "period")
    ]
    events += [
        {"date": statement["announce_date"], "kind": "statement", "period": statement["period"]}
        for statement in statements.order_by("announce_date", "period").distinct()
    ]
    events += [
        {"date": mark.start_date, "kind": mark.type, "end_date": mark.end_date} for mark in marks
    ]
    return sorted(events, key=lambda event: (event["date"], event["kind"]))


class StockChipsView(ReadOnlyView):
    def get(self, request: Request, stock_id: str) -> Response:
        start, end = window(request, stock_id)
        meta = {"start": start, "end": end}
        return envelope(chip_rows(stock_id, start, end), meta)


class StockHoldersView(ReadOnlyView):
    def get(self, request: Request, stock_id: str) -> Response:
        start, end = window(request, stock_id)
        meta = {"start": start, "end": end}
        return envelope(holder_rows(stock_id, start, end), meta)


class StockEventsView(ReadOnlyView):
    def get(self, request: Request, stock_id: str) -> Response:
        start, end = window(request, stock_id)
        meta = {"start": start, "end": end}
        return envelope(event_rows(stock_id, start, end), meta)

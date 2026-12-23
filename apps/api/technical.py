"""The technical list: its state, the day's candidates and what the main shadow book holds."""

from collections.abc import Collection, Iterable
from datetime import date
from typing import Any

from django.db.models import Q
from rest_framework.request import Request
from rest_framework.response import Response

from apps.api.envelope import envelope
from apps.api.params import DateQuery, parse
from apps.api.sessions import load_calendar
from apps.api.stocks import RATIO_DIGITS, require_stock
from apps.api.technical_plan import LIMITS, compared_with, day_plan, is_new
from apps.api.technical_prices import Prices, Way, load_prices, on_tick
from apps.api.technical_state import OWN_LIST, Standing, standing
from apps.api.views import ReadOnlyView
from apps.market.calendar import OutsideCalendarError, TradingDays
from apps.market.models import StockMaster
from apps.research.models import (
    BookPhase,
    TechnicalBookDay,
    TechnicalSignal,
    TechnicalTrade,
)
from apps.research.technical.models import TechnicalBook
from apps.research.technical.position import CAP, CHECK_EVERY, until_check

SHOWN = 10
LIST_FIELDS = (
    "signal_date",
    "trade_date",
    "pool_count",
    "scored_count",
    "backfilled",
    "rule_version",
)
RANK_FIELDS = ("rank_pct", "tech_pct", "platform_pct", "platform_pct_universe")
ACTION_FIELDS = (
    "next_action",
    "reason",
    "next_check_date",
    "next_check_kind",
    "check_deferred",
    "sell_due_since",
)
Row = dict[str, Any]


def ratio(value: float | None) -> float | None:
    return None if value is None else round(value, RATIO_DIGITS)


def _away(price: float | None, entry: float) -> float | None:
    return None if price is None else ratio(price / entry - 1)


def names_of(stocks: Collection[str]) -> dict[str, str]:
    rows = StockMaster.objects.filter(stock_id__in=stocks)
    return dict(rows.values_list("stock_id", "name"))


def listed(signal: TechnicalSignal) -> bool:
    """Whether the stock is one of the candidates the list shows."""
    return signal.buy_order is not None and signal.buy_order <= SHOWN


def signal_part(signal: TechnicalSignal, prices: Prices, held: bool) -> Row:
    """A pool stock's scores and levels, on the latest day's prices; percentages before ticks."""
    basis = prices.basis(signal.stock_id, signal.date)
    return {
        **{field: ratio(getattr(signal, field)) for field in RANK_FIELDS},
        "buy_order": signal.buy_order,
        "listed": listed(signal),
        "held": held,
        "tags": signal.tags,
        "entry_ref": basis.shown(signal.entry_ref),
        "stop": basis.shown(signal.stop, Way.DOWN),
        "target_ref": basis.shown(signal.target_ref, Way.UP),
        "stop_pct": _away(signal.stop, signal.entry_ref),
        "target_pct": _away(signal.target_ref, signal.entry_ref),
        "support": basis.shown(signal.support),
        "support_date": signal.support_date,
        "resistance": basis.shown(signal.resistance),
        "resistance_date": signal.resistance_date,
        **basis.fields(),
    }


def _after(day: date, sessions: int, calendar: TradingDays) -> date | None:
    try:
        return calendar.shift(day, sessions)
    except OutsideCalendarError:
        return None


def trade_day(shown: TechnicalBookDay, calendar: TradingDays) -> date:
    """The session the list trades on; the stored one may have been closed since."""
    return _after(shown.signal_date, 1, calendar) or shown.trade_date


def check_day(action: Row, entered: date, trade: date, calendar: TradingDays) -> date | None:
    """A kept holding's next check, counted by the book's own rule from the actual trade day."""
    if action["next_check_date"] is None:
        return None
    age = len(calendar.between(entered, trade)) - 1
    return _after(trade, until_check(age, action["check_deferred"]), calendar)


def trade_part(trade: TechnicalTrade, day: date, prices: Prices, calendar: TradingDays) -> Row:
    """An open trade as of the list's day; its return is before any cost."""
    basis = prices.basis(trade.stock_id, trade.entry_date)
    last = prices.last_close(trade.stock_id)
    entry = None
    if basis.factor is not None and basis.latest is not None:
        entry = trade.entry_price * basis.factor / basis.latest
    return {
        "signal_date": trade.signal_date,
        "entry_date": trade.entry_date,
        "entry_price": basis.shown(trade.entry_price),
        "stop": basis.shown(trade.stop, Way.DOWN),
        "target_ref": basis.shown(trade.target_ref, Way.UP),
        "last_price": None if last is None else on_tick(last[1]),
        "last_price_date": None if last is None else last[0],
        "return_pct": None if last is None or entry is None else ratio(last[1] / entry - 1),
        "days_held": len(calendar.between(trade.entry_date, day)) - 1,
        "last_exit_date": _after(trade.entry_date, CAP, calendar),
        **basis.fields(),
    }


def open_trades(day: date, stocks: Collection[str]) -> dict[str, TechnicalTrade]:
    """The main book's trades still open after the day's close, by stock."""
    rows = TechnicalTrade.objects.filter(
        Q(exit_date__isnull=True) | Q(exit_date__gt=day),
        stock_id__in=stocks,
        entry_date__lte=day,
        spent_discounted__isnull=False,
    )
    return {trade.stock_id: trade for trade in rows.order_by("entry_date")}


def holding_part(
    action: Row,
    trade: TechnicalTrade | None,
    signal: TechnicalSignal | None,
    prices: Prices,
    shown: TechnicalBookDay,
    calendar: TradingDays,
) -> Row:
    """What the next open does with a holding, its trade and, while in the pool, its signal."""
    day, trades_on = shown.signal_date, trade_day(shown, calendar)
    pool: Row = {"rank_pct": None, "tags": [], "support": None, "resistance": None}
    if signal is not None:
        part = signal_part(signal, prices, True)
        pool = {field: part[field] for field in pool}
    if trade is None:
        raise ValueError(f"{action['stock_id']} is held on {day} without an open trade")
    check = action["next_check_date"]
    if trades_on != shown.trade_date:
        check = check_day(action, trade.entry_date, trades_on, calendar)
    return {
        **{field: action[field] for field in ACTION_FIELDS},
        "next_check_date": check,
        **trade_part(trade, day, prices, calendar),
        **pool,
    }


def full_actions(day: date) -> list[Row]:
    """What the full-cost book does with its holdings on the day's list, in its ledger's order."""
    rows = (
        TechnicalBookDay.objects.filter(
            book=TechnicalBook.FULL, phase=BookPhase.LIST, signal_date=day
        )
        .values_list("actions", flat=True)
        .first()
    )
    return rows or []


def full_holdings(day: date) -> list[str]:
    return [action["stock_id"] for action in full_actions(day)]


def list_part(shown: TechnicalBookDay | None, calendar: TradingDays) -> Row:
    """The list's own fields; the first check is that of a stock bought on its trade day."""
    if shown is None:
        return {**dict.fromkeys(LIST_FIELDS), "first_check_date": None, "model": None}
    run = shown.technical_run
    model = None if run is None else {"trained_to": run.train_end, "first_signal": run.first_signal}
    return {
        **{field: getattr(shown, field) for field in LIST_FIELDS},
        "trade_date": trade_day(shown, calendar),
        "first_check_date": _after(shown.signal_date, 1 + CHECK_EVERY, calendar),
        "model": model,
    }


def _entries(trades: Iterable[TechnicalTrade]) -> list[date]:
    return [trade.entry_date for trade in trades]


def day_parts(at: Standing, calendar: TradingDays) -> Row:
    """The list's plan, candidates and holdings, each stock with its last bars in one read.

    An older list shown in place of a missing one gets no plan: its open is not the next one.
    """
    shown = at.shown
    if shown is None:
        return {"plan": None, "compared": None, "candidates": [], "holdings": [], "full_only": []}
    day, actions = shown.signal_date, shown.actions or []
    of_full = full_actions(day)
    held, full = ([action["stock_id"] for action in rows] for rows in (actions, of_full))
    signals = {
        signal.stock_id: signal
        for signal in TechnicalSignal.objects.filter(
            Q(buy_order__lte=SHOWN) | Q(stock_id__in=held), date=day
        )
    }
    candidates = sorted(
        (signal for signal in signals.values() if listed(signal)),
        key=lambda signal: signal.buy_order or 0,
    )
    plan = None
    if at.state in OWN_LIST:
        plan = day_plan(shown, trade_day(shown, calendar), of_full, candidates)
    compared = compared_with(day)
    trades = open_trades(day, held)
    stocks = {*held, *(signal.stock_id for signal in candidates)}
    names = names_of({*stocks, *full, *(plan.stocks if plan else ())})
    prices = load_prices(stocks, day, _entries(trades.values()), calendar)
    return {
        "plan": plan.fields(names) if plan else None,
        "compared": compared.fields() if compared else None,
        "candidates": [
            {
                "stock_id": signal.stock_id,
                "name": names.get(signal.stock_id),
                **signal_part(signal, prices, signal.stock_id in held),
                "is_new": is_new(signal, compared),
                "plan": plan.main.mark(signal.stock_id) if plan else None,
                "bars": prices.bars(signal.stock_id),
            }
            for signal in candidates
        ],
        "holdings": [
            {
                "stock_id": stock,
                "name": names.get(stock),
                "in_full": stock in full,
                **holding_part(
                    action, trades.get(stock), signals.get(stock), prices, shown, calendar
                ),
                "bars": prices.bars(stock),
            }
            for stock, action in zip(held, actions, strict=True)
        ],
        "full_only": [
            {"stock_id": stock, "name": names.get(stock)} for stock in full if stock not in held
        ],
    }


class TechnicalSignalsView(ReadOnlyView):
    def get(self, request: Request) -> Response:
        asked = parse(DateQuery, request).get("date")
        calendar = load_calendar()
        at = standing(calendar, asked)
        data = {**at.fields(), **list_part(at.shown, calendar), **day_parts(at, calendar)}
        return envelope(data, {"date": asked, "shown": SHOWN, **LIMITS})


def closed_trades(stock: str) -> list[Row]:
    """Every trade either book has left, newest first, each price a raw one of its own day."""
    rows = TechnicalTrade.objects.filter(stock_id=stock, exit_date__isnull=False)
    return [
        {
            "signal_date": trade.signal_date,
            "entry_date": trade.entry_date,
            "entry_price": on_tick(trade.entry_price),
            "exit_date": trade.exit_date,
            "exit_price": None if trade.exit_price is None else on_tick(trade.exit_price),
            "exit_reason": trade.exit_reason,
            "waited": trade.waited,
            "net_discounted": ratio(trade.net_discounted),
            "net_full": ratio(trade.net_full),
        }
        for trade in rows.order_by("-exit_date", "-entry_date")
    ]


def stock_parts(stock: str, shown: TechnicalBookDay | None, calendar: TradingDays) -> Row:
    """The latest list's row of one stock, whatever its place, and the main book's holding."""
    if shown is None:
        return {
            "signal_date": None,
            "trade_date": None,
            "in_pool": False,
            "signal": None,
            "position": None,
        }
    day = shown.signal_date
    signal = TechnicalSignal.objects.filter(date=day, stock_id=stock).first()
    action = next((row for row in shown.actions or [] if row["stock_id"] == stock), None)
    trades = open_trades(day, [stock]) if action else {}
    prices = load_prices([stock], day, _entries(trades.values()), calendar)
    position = None
    if action is not None:
        part = holding_part(action, trades.get(stock), signal, prices, shown, calendar)
        position = {"in_full": stock in full_holdings(day), **part}
    return {
        "signal_date": day,
        "trade_date": trade_day(shown, calendar),
        "in_pool": signal is not None,
        "signal": None if signal is None else signal_part(signal, prices, action is not None),
        "position": position,
    }


class StockTechnicalView(ReadOnlyView):
    def get(self, request: Request, stock_id: str) -> Response:
        require_stock(stock_id)
        calendar = load_calendar()
        at = standing(calendar)
        data = {
            **at.fields(),
            **stock_parts(stock_id, at.shown, calendar),
            "trades": closed_trades(stock_id),
        }
        return envelope(data)

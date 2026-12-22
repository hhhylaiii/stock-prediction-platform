"""The two shadow books' rows of one signal day: the list, then its fill at the next close.

A fill resumes from the ledger its last one stored and reads no score or ATR again, only prices.
"""

from bisect import bisect_left
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Any

import numpy as np
import pandas as pd
from django.utils import timezone

from apps.market.calendar import TradingDays
from apps.market.models import StockMaster
from apps.research.columns import BookPhase, BookStatus
from apps.research.models import TechnicalModel
from apps.research.panel import load_price_panel
from apps.research.pricelimit import apply_price_limits
from apps.research.technical.book import Held, Ledger, Quotes, Side, Trade, ordered, step
from apps.research.technical.costs import DISCOUNTED, FULL, Costs
from apps.research.technical.fills import rebase
from apps.research.technical.models import (
    TechnicalBook,
    TechnicalBookDay,
    TechnicalSignal,
    TechnicalTrade,
)
from apps.research.technical.pivots import Grid, Mask, Rows
from apps.research.technical.position import CAP, CHECK_EVERY, Reason, stop_price, target_price

RULE_VERSION = "prereg-2026-12-22"
OPEN = time(9, 0)
LIMIT_SLACK = 1.0001
BOOKS: dict[TechnicalBook, Costs] = {
    TechnicalBook.FULL: FULL,
    TechnicalBook.DISCOUNTED: DISCOUNTED,
}
Record = dict[str, Any]


@dataclass(frozen=True)
class Listed:
    """What a signal day's list rests on: its pool rows and the runs that scored them."""

    signals: list[TechnicalSignal]
    platform_run_id: str
    model: TechnicalModel


def opening(day: date) -> datetime:
    return timezone.make_aware(datetime.combine(day, OPEN))


def ledger_rows(ledger: Ledger) -> list[Record]:
    return [
        {
            "stock_id": stock,
            "entered": held.entered.isoformat(),
            "worth": held.worth,
            "stop": held.stop,
            "spent": held.spent,
            "owed": held.owed,
            "waited": held.waited,
            "unchecked": held.unchecked,
        }
        for stock, held in ledger.held.items()
    ]


def stored_ledger(book: TechnicalBook) -> Ledger:
    """The book after its last fill; a new book holds 1.0 in cash."""
    fills = TechnicalBookDay.objects.filter(book=book, phase=BookPhase.FILL)
    last = fills.order_by("-signal_date").first()
    if last is None:
        return Ledger()
    if last.cash is None or last.ledger is None:
        raise ValueError(f"{last} has no ledger")
    held = {
        row["stock_id"]: Held(
            entered=date.fromisoformat(row["entered"]),
            worth=float(row["worth"]),
            stop=float(row["stop"]),
            spent=float(row["spent"]),
            owed=None if row["owed"] is None else Reason(row["owed"]),
            waited=row["waited"],
            unchecked=row["unchecked"],
        )
        for row in last.ledger
    }
    return Ledger(last.cash, held)


def _delist_dates(stocks: Collection[str]) -> dict[str, date]:
    rows = StockMaster.objects.filter(stock_id__in=stocks, delist_date__isnull=False)
    return {stock: day for stock, day in rows.values_list("stock_id", "delist_date") if day}


def _settle_rows(days: list[date], stocks: list[str]) -> Rows:
    """The row after the first day on or after each delist_date; len(days) without one."""
    dates = _delist_dates(stocks)
    rows = [bisect_left(days, dates[s]) + 1 if s in dates else len(days) for s in stocks]
    return np.array(rows, dtype=np.int64)


def fill_quotes(
    signals: Collection[TechnicalSignal],
    held: Mapping[str, date],
    signal: date,
    trade: date,
    calendar: TradingDays,
) -> Quotes:
    """Prices from the oldest entry held through the trade day, with the stored scores and ATRs.

    A stored ATR is raw on the signal day. It goes back on that day's factor of this read, so
    step puts it on the trade day's basis with the same read's factor.
    """
    known = {row.stock_id: row for row in signals if row.rank_pct is not None}
    stocks = sorted({*known, *held})
    days = list(calendar.between(min([signal, *held.values()]), trade))
    at = days.index(signal)
    panel = apply_price_limits(load_price_panel(calendar, days[0], trade, stocks))

    def wide(values: pd.Series) -> Grid:
        frame = pd.DataFrame(
            {"date": panel["date"], "stock": panel["stock_id"], "value": values.astype("float64")}
        )
        table = frame.pivot(index="date", columns="stock", values="value")
        return table.reindex(index=days, columns=stocks).to_numpy(dtype=np.float64)

    def flags(values: pd.Series) -> Mask:
        return np.asarray(wide(values) == 1.0)

    limit_down = panel["limit_down"] * panel["adj_factor"] * LIMIT_SLACK
    factor = wide(panel["adj_factor"])
    score, atr = np.full(factor.shape, np.nan), np.full(factor.shape, np.nan)
    for k, stock in enumerate(stocks):
        row = known.get(stock)
        if row is not None:
            score[at, k] = row.rank_pct
            atr[at, k] = np.nan if row.atr is None else row.atr * factor[at, k]
    return Quotes(
        days=days,
        stocks=stocks,
        opens=wide(panel["adj_open"]),
        highs=wide(panel["adj_high"]),
        lows=wide(panel["adj_low"]),
        closes=wide(panel["adj_close"]),
        factor=factor,
        atr=atr,
        score=score,
        limit_up_open=flags(panel["limit_up_open"]),
        limit_down_open=flags(panel["adj_open"] <= limit_down),
        limit_down_close=flags(panel["adj_close"] <= limit_down),
        delisted=_settle_rows(days, stocks),
    )


def _entry(quotes: Quotes, trade: Trade, signal: date) -> TechnicalTrade:
    """A new trade's row, its levels on the entry day's raw prices as the book keeps them."""
    row, k = quotes.row[trade.day], quotes.column[trade.stock]
    entry = quotes.bar(row, k).open
    atr = float(quotes.atr[row - 1, k]) / float(quotes.factor[row, k])
    return TechnicalTrade(
        signal_date=signal,
        stock_id=trade.stock,
        entry_date=trade.day,
        entry_price=entry,
        atr=atr,
        stop=stop_price(entry, atr),
        target_ref=target_price(entry, atr),
    )


def _exit_price(quotes: Quotes, line: TechnicalTrade, trade: Trade) -> float | None:
    """The raw price without slippage: only a stop touched that very day leaves off the open."""
    if trade.reason == Reason.DELISTED:
        return None
    row, k = quotes.row[trade.day], quotes.column[trade.stock]
    if trade.reason == Reason.STOP and trade.waited == 0:
        then = float(quotes.factor[quotes.row[line.entry_date], k])
        return rebase(line.stop, then, float(quotes.factor[row, k]))
    return quotes.bar(row, k).open


def _write_trades(quotes: Quotes, done: Mapping[TechnicalBook, list[Trade]], signal: date) -> None:
    """Each entry's row once for both books, and the exit of each row that left today."""
    open_lines = TechnicalTrade.objects.filter(exit_date__isnull=True)
    lines = {(line.stock_id, line.entry_date): line for line in open_lines}
    entered, left = set[tuple[str, date]](), set[tuple[str, date]]()
    for book, trades in done.items():
        for trade in trades:
            if trade.side == Side.BUY:
                key = (trade.stock, trade.day)
                line = lines.setdefault(key, _entry(quotes, trade, signal))
                setattr(line, f"spent_{BOOKS[book].name}", trade.amount)
                entered.add(key)
                continue
            if trade.entered is None or trade.reason is None:
                raise ValueError("a sale without its entry day or its reason")
            key = (trade.stock, trade.entered)
            line = lines[key]
            line.exit_date, line.exit_reason = trade.day, trade.reason
            line.exit_price = _exit_price(quotes, line, trade)
            line.waited, line.limit_down_open = trade.waited, trade.limit_down_open
            setattr(line, f"net_{BOOKS[book].name}", trade.net)
            left.add(key)
    TechnicalTrade.objects.bulk_create(lines[key] for key in sorted(entered))
    for key in sorted(left - entered):
        lines[key].save(force_update=True)


def _traded(trades: list[Trade], costs: Costs) -> float:
    """Price times shares of every buy and sale, before fees."""
    return sum(
        trade.amount * (1 - costs.buy_fee)
        if trade.side == Side.BUY
        else trade.amount / (1 - costs.sell_fee)
        for trade in trades
    )


def write_fill(
    signal: date, trade: date, calendar: TradingDays, now: datetime
) -> dict[TechnicalBook, Ledger]:
    """Both books through the trade day on the list of the signal day; returns their ledgers."""
    ledgers = {book: stored_ledger(book) for book in BOOKS}
    held = {
        stock: min(kept.held[stock].entered for kept in ledgers.values() if stock in kept.held)
        for stock in {name for kept in ledgers.values() for name in kept.held}
    }
    signals = list(TechnicalSignal.objects.filter(date=signal))
    quotes = fill_quotes(signals, held, signal, trade, calendar)
    row = quotes.row[trade]
    scored = bool(np.isfinite(quotes.score[row - 1]).any())
    after: dict[TechnicalBook, Ledger] = {}
    done: dict[TechnicalBook, list[Trade]] = {}
    for book, costs in BOOKS.items():
        after[book], done[book] = step(quotes, row, ledgers[book], costs)
    TechnicalBookDay.objects.bulk_create(
        TechnicalBookDay(
            book=book,
            signal_date=signal,
            phase=BookPhase.FILL,
            trade_date=trade,
            status=BookStatus.TRADED if scored else BookStatus.IDLE,
            rule_version=RULE_VERSION,
            value=after[book].worth,
            cash=after[book].cash,
            held=len(after[book].held),
            buys=sum(trade.side == Side.BUY for trade in done[book]),
            sells=sum(trade.side == Side.SELL for trade in done[book]),
            traded=_traded(done[book], costs),
            ledger=ledger_rows(after[book]),
            backfilled=now >= opening(calendar.shift(trade, 1)),
            recorded_at=now,
        )
        for book, costs in BOOKS.items()
    )
    _write_trades(quotes, done, signal)
    return after


def next_action(
    stock: str, held: Held, listed: Mapping[str, float], delist: date | None, days: "Ahead"
) -> Record:
    """What the next open does with a holding, decided by the same rule as the book's step.

    A deferred check gets the first day it could happen; another day without scores moves it.
    """
    age = len(days.calendar.between(held.entered, days.trade)) - 1
    due = ordered(held, age, listed.get(stock, np.nan), bool(listed))
    reason = Reason.DELISTED if delist is not None and delist <= days.signal else due.owed
    since = days.calendar.shift(days.signal, 1 - held.waited) if held.waited else None
    wait = 1 if due.unchecked else CHECK_EVERY - age % CHECK_EVERY
    kept = reason is None
    return {
        "stock_id": stock,
        "next_action": "keep" if kept else "sell",
        "reason": reason,
        "next_check_date": days.calendar.shift(days.trade, wait).isoformat() if kept else None,
        "next_check_kind": ("cap" if age + wait >= CAP else "check") if kept else None,
        "check_deferred": kept and due.unchecked,
        "sell_due_since": since.isoformat() if since is not None else None,
    }


@dataclass(frozen=True)
class Ahead:
    """The signal day a list is written on and the trade day it is for."""

    signal: date
    trade: date
    calendar: TradingDays


def write_list(
    listed: Listed, ledgers: Mapping[TechnicalBook, Ledger], ahead: Ahead, now: datetime
) -> bool:
    """The day's pool and each book's list; returns whether it came after the trade day's open."""
    ranks = {row.stock_id: row.rank_pct for row in listed.signals if row.rank_pct is not None}
    delist = _delist_dates({stock for ledger in ledgers.values() for stock in ledger.held})
    late = now >= opening(ahead.trade)
    TechnicalSignal.objects.bulk_create(listed.signals)
    TechnicalBookDay.objects.bulk_create(
        TechnicalBookDay(
            book=book,
            signal_date=ahead.signal,
            phase=BookPhase.LIST,
            trade_date=ahead.trade,
            status=BookStatus.LISTED if ranks else BookStatus.NO_PREDICTION,
            rule_version=RULE_VERSION,
            pool_count=len(listed.signals),
            scored_count=len(ranks),
            platform_run_id=listed.platform_run_id,
            technical_run=listed.model,
            actions=[
                next_action(stock, held, ranks, delist.get(stock), ahead)
                for stock, held in ledger.held.items()
            ],
            backfilled=late,
            recorded_at=now,
        )
        for book, ledger in ledgers.items()
    )
    return late

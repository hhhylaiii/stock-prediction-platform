"""The technical books' live record beside an H70/N30 book begun the same day at the same costs.

It reads the stored record and never recomputes it (technical prereg section 6).
"""

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from django.db.models import Min

from apps.market.calendar import TradingDays
from apps.research import holding
from apps.research.columns import BookPhase, BookStatus
from apps.research.holding import BUY, SELL, SETTLE, Book, Fills, Market, Matrix, simulate
from apps.research.holding_inputs import (
    index_levels,
    labels_settled,
    load_market,
    raw_opens,
    stored_scores,
)
from apps.research.holding_report import NW_LAG
from apps.research.metrics.stats import newey_west_t
from apps.research.metrics.turnover import yearly_turnover
from apps.research.models import HoldingBookDay
from apps.research.shadow import PREFIX, RULE
from apps.research.technical.costs import DISCOUNTED, FULL, Costs
from apps.research.technical.daybook import BOOKS
from apps.research.technical.features import Values
from apps.research.technical.models import TechnicalBook, TechnicalBookDay, TechnicalTrade
from apps.research.technical.position import Reason
from apps.research.technical.summary import YEAR_DAYS, figures

SAMPLE_DAYS = 60
TECHNICAL, INDEX = "technical", "TAIEX_TR"
MAIN_BOOK = f"{PREFIX}C0"
ORDER = (DISCOUNTED, FULL)
STOPS = (Reason.STOP.value, Reason.GAP.value)
EXIT_COLUMNS = ["day", "net", "stopped"]
COLUMNS = ["return", "annual", "drawdown", "turnover", "sales", "win_rate", "stops"]


class NoRecordError(ValueError):
    """The technical books have not filled a trade day yet."""


@dataclass(frozen=True)
class Line:
    """Daily worth from 1.0 at the first signal day's close, with trades and exits for a book."""

    worth: pd.Series
    traded: pd.Series | None = None
    exits: pd.DataFrame | None = None


@dataclass(frozen=True)
class Comparison:
    """Every line runs over the same days; lines holds each ledger's technical and H70/N30 books.

    index holds TAIEX_TR's closes by day, NaN on a day without one. quiet are the signal days
    H70/N30 traded nothing on, unlisted the signal day its own book has not reached.
    """

    days: list[date]
    lines: dict[str, dict[str, Line]]
    index: pd.Series
    quiet: tuple[date, ...] = ()
    unlisted: date | None = None


def recorded(book: TechnicalBook, days: list[date]) -> Line:
    """The stored fills of a book, which must cover every day after the first."""
    rows = TechnicalBookDay.objects.filter(
        book=book, phase=BookPhase.FILL, trade_date__lte=days[-1]
    ).order_by("trade_date")
    fills = list(rows.values_list("trade_date", "value", "traded"))
    if [day for day, _, _ in fills] != days[1:]:
        raise ValueError(f"{book} has no single fill for each trade day through {days[-1]}")
    cost = BOOKS[book].name
    left = TechnicalTrade.objects.filter(
        **{f"spent_{cost}__isnull": False}, exit_date__lte=days[-1]
    ).values_list("exit_date", f"net_{cost}", "exit_reason")
    exits = [(day, net, reason in STOPS) for day, net, reason in left]
    return Line(
        pd.Series([1.0, *(value for _, value, _ in fills)], index=days),
        pd.Series([0.0, *(traded for _, _, traded in fills)], index=days),
        pd.DataFrame(exits, columns=EXIT_COLUMNS),
    )


def slipped(market: Market, raw: Matrix, costs: Costs) -> Fills | None:
    """Adjusted fill prices a ledger's ticks away from the open; None when it has no slippage."""
    if costs.ticks == 0:
        return None
    bought, sold = (
        np.divide(price, raw, out=np.full(raw.shape, np.nan), where=raw > 0)
        for price in (costs.bought_at(raw), costs.sold_at(raw))
    )
    return Fills(market.opens * bought, market.opens * sold)


def _exits(book: Book, costs: Costs) -> pd.DataFrame:
    """Each position's net return on the day it left; a position is one buy and one sale."""
    moves = book.actions
    entered: dict[str, float] = {}
    rows: list[tuple[date, float, bool]] = []
    for day, stock, action, amount in zip(
        moves["date"],
        moves["stock_id"],
        moves["action"],
        moves["amount"].astype(float),
        strict=True,
    ):
        if action == BUY:
            entered[stock] = amount * (1 + costs.buy_fee)
        elif action in (SELL, SETTLE):
            rows.append((day, amount * (1 - costs.sell_fee) / entered.pop(stock) - 1, False))
    return pd.DataFrame(rows, columns=EXIT_COLUMNS)


def held_book(market: Market, raw: Matrix, costs: Costs) -> Line:
    """H70/N30 over the market's days; cash until its first scored signal day."""
    fees = holding.Costs(costs.buy_fee, costs.sell_fee)
    book = simulate(market, RULE, fees, fills=slipped(market, raw, costs))
    daily = book.daily.set_index("date")
    return Line(
        daily["value"].astype("float64").reindex(market.days, fill_value=1.0),
        daily["traded"].astype("float64").reindex(market.days, fill_value=0.0),
        _exits(book, costs),
    )


def index_line(found: Comparison, count: int) -> Line | None:
    """TAIEX_TR over the first count returns; None without a close on their first or last day."""
    levels = found.index.iloc[: count + 1]
    if levels.iloc[[0, -1]].isna().any():
        return None
    return Line(levels.ffill() / levels.iloc[0])


def main_book_days(days: list[date]) -> tuple[list[date], tuple[date, ...], date | None]:
    """The days H70/N30's own book has listed through, its days without a prediction, and the gap.

    Predictions stored after such a day stay unused (holding-shadow-prereg.md section 4).
    """
    rows = HoldingBookDay.objects.filter(
        book=MAIN_BOOK, phase=BookPhase.LIST, signal_date__in=days[:-1]
    )
    status = dict(rows.values_list("signal_date", "status"))
    unlisted = next((day for day in days[:-1] if day not in status), None)
    kept = days if unlisted is None else days[: days.index(unlisted) + 1]
    quiet = tuple(day for day in kept[:-1] if status[day] == BookStatus.NO_PREDICTION)
    return kept, quiet, unlisted


def compare(calendar: TradingDays) -> Comparison:
    """Both books of both ledgers from the first technical signal day through the last fill."""
    rows = TechnicalBookDay.objects.all()
    start = rows.filter(phase=BookPhase.LIST).aggregate(first=Min("signal_date"))["first"]
    last = rows.filter(phase=BookPhase.FILL).order_by("-trade_date").first()
    if start is None or last is None:
        raise NoRecordError("the technical books have no filled trade day yet")
    days, quiet, unlisted = main_book_days(list(calendar.between(start, last.trade_date)))
    if len(days) < 2:
        raise ValueError(f"{MAIN_BOOK} has no list for {unlisted}, the first technical signal day")
    if not labels_settled(days[-2]):
        raise ValueError(
            f"untradable_t1 of {days[-2]} is not settled until the labels are rebuilt on "
            f"{days[-1]}'s prices; run again after the evening labels"
        )
    scores = stored_scores(start, days[-1])
    known = scores[~scores["date"].isin(quiet)]
    market = load_market(known, days[-1], calendar, start=start)
    raw = raw_opens(market)
    books = {costs.name: book for book, costs in BOOKS.items()}
    lines = {
        costs.name: {
            TECHNICAL: recorded(books[costs.name], days),
            RULE.name: held_book(market, raw, costs),
        }
        for costs in ORDER
    }
    index = index_levels(days[0], days[-1]).reindex(days)
    return Comparison(days, lines, index, quiet, unlisted)


def spans(count: int) -> list[int]:
    """The prereg's first SAMPLE_DAYS trade days once they are over, then every day so far."""
    return [SAMPLE_DAYS, count] if count > SAMPLE_DAYS else [count]


def row(line: Line, count: int) -> dict[str, float]:
    """The figures of a line's first count returns; yearly ones wait for SAMPLE_DAYS of them."""
    worth = line.worth.iloc[: count + 1]
    found = figures(worth.pct_change().iloc[1:], worth)
    long = count >= SAMPLE_DAYS
    out = {
        "return": 100 * (float(worth.iloc[-1]) - 1),
        "annual": found["annual"] if long else np.nan,
        "drawdown": found["drawdown"],
    }
    if line.traded is not None and long:
        traded = line.traded.iloc[: count + 1].to_numpy(dtype=np.float64)
        out["turnover"] = yearly_turnover(traded, worth.to_numpy(dtype=np.float64), YEAR_DAYS)
    if line.exits is not None:
        left = line.exits[line.exits["day"] <= worth.index[-1]]
        out["sales"] = len(left)
        out["win_rate"] = 100 * float((left["net"] > 0).mean()) if len(left) else np.nan
        out["stops"] = int(left["stopped"].sum())
    return out


def table(found: Comparison, ledger: str, count: int) -> pd.DataFrame:
    """One ledger's two books and the index; the holding rule has no stop to count."""
    rows = {name: row(line, count) for name, line in found.lines[ledger].items()}
    rows[RULE.name]["stops"] = np.nan
    index = index_line(found, count)
    if index is not None:
        rows[INDEX] = row(index, count)
    return pd.DataFrame.from_dict(rows, orient="index", columns=COLUMNS)


def _apart(one: Line, other: Line, count: int) -> Values:
    first, second = (line.worth.iloc[: count + 1].pct_change().iloc[1:] for line in (one, other))
    return np.asarray(first - second, dtype="float64")


def over_index(found: Comparison, ledger: str, count: int) -> float:
    """The technical book's daily net returns less TAIEX_TR's, summed in %; NaN without it."""
    index = index_line(found, count)
    if index is None:
        return np.nan
    return 100 * float(_apart(found.lines[ledger][TECHNICAL], index, count).sum())


def gap(found: Comparison, ledger: str, count: int) -> dict[str, float]:
    """Daily net return of the technical book less H70/N30's: sum and mean in %, Newey-West t."""
    books = found.lines[ledger]
    difference = _apart(books[TECHNICAL], books[RULE.name], count)
    t = newey_west_t(difference, NW_LAG) if count >= SAMPLE_DAYS else np.nan
    return {
        "sum": 100 * float(difference.sum()),
        "mean": 100 * float(difference.mean()),
        "t": t,
    }

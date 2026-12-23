"""The technical shadow book, one session at a time (technical prereg section 4).

The backtest and the daily ledger both call step. A ledger keeps each holding's worth at the
last close and its stop in the raw prices of its entry day, so it survives a later read whose
adjusted prices were rewritten by an ex-dividend date.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from datetime import date
from enum import StrEnum
from functools import cached_property

import numpy as np
import pandas as pd

from apps.research.technical.costs import OPEN_PLACES, STOP_PLACES, Costs
from apps.research.technical.fills import Bar, Fill, rebase
from apps.research.technical.levels import carry
from apps.research.technical.pivots import Grid, Mask, Rows
from apps.research.technical.position import (
    CHECK_EVERY,
    Outcome,
    Reason,
    open_order,
    session,
    stop_price,
)

SLOTS = 10
ENTRIES = 2
LOOKED_AT = 8
CASH_FLOOR = 1e-9
SUM_PLACES = 12


class Side(StrEnum):
    BUY = "buy"
    SELL = "sell"


@dataclass(frozen=True)
class Quotes:
    """Day by stock grids of one read, stocks sorted by id; prices adjusted, NaN without a bar.

    score is the combined percentile; delisted is the row whose open settles a holding of a
    delisted stock, len(days) without one.
    """

    days: list[date]
    stocks: list[str]
    opens: Grid
    highs: Grid
    lows: Grid
    closes: Grid
    factor: Grid
    atr: Grid
    score: Grid
    limit_up_open: Mask
    limit_down_open: Mask
    limit_down_close: Mask
    delisted: Rows

    @cached_property
    def traded(self) -> Mask:
        return np.isfinite(self.closes) & (np.nan_to_num(self.opens) > 0)

    @cached_property
    def marks(self) -> Grid:
        """Closes carried forward over halts, also one that left a close without an open."""
        return carry(np.where(self.traded, self.closes, np.nan))

    @cached_property
    def row(self) -> dict[date, int]:
        return {day: at for at, day in enumerate(self.days)}

    @cached_property
    def column(self) -> dict[str, int]:
        return {stock: k for k, stock in enumerate(self.stocks)}

    def bar(self, row: int, k: int) -> Bar:
        """The session in its own raw prices."""
        factor = float(self.factor[row, k])
        return Bar(
            open=float(self.opens[row, k]) / factor,
            high=float(self.highs[row, k]) / factor,
            low=float(self.lows[row, k]) / factor,
            traded=bool(self.traded[row, k]),
            limit_down_close=bool(self.limit_down_close[row, k]),
        )


@dataclass(frozen=True)
class Held:
    """A holding after a close; owed is why a sale still waits, unchecked a check still due."""

    entered: date
    worth: float
    stop: float
    spent: float
    owed: Reason | None = None
    waited: int = 0
    unchecked: bool = False


@dataclass(frozen=True)
class Ledger:
    cash: float = 1.0
    held: Mapping[str, Held] = field(default_factory=dict)

    @property
    def worth(self) -> float:
        return self.cash + sum(held.worth for held in self.held.values())


@dataclass(frozen=True)
class Trade:
    """A buy or a sale; price is raw and slipped, amount the cash spent or received.

    A sale names its entry day; a delisted holding settles without a price.
    """

    day: date
    stock: str
    side: Side
    price: float
    amount: float
    entered: date | None = None
    reason: Reason | None = None
    net: float | None = None
    sessions: int = 0
    waited: int = 0
    limit_down_open: bool = False


@dataclass(frozen=True)
class Today:
    """One session of one book: the read, its row and the costs."""

    quotes: Quotes
    row: int
    costs: Costs

    @property
    def day(self) -> date:
        return self.quotes.days[self.row]

    @cached_property
    def scored(self) -> bool:
        """Whether the signal day before holds any combined score."""
        return bool(np.isfinite(self.quotes.score[self.row - 1]).any())

    def shares(self, stock: str, held: Held) -> float:
        """The holding's shares in today's raw prices."""
        quotes, row, k = self.quotes, self.row, self.quotes.column[stock]
        return held.worth / float(quotes.marks[row - 1, k] / quotes.factor[row, k])


def daily_percentile(values: Grid, pool: Mask) -> Grid:
    """Each value's percentile among the pool's values of its day; NaN outside the pool."""
    ranked = pd.DataFrame(np.where(pool, values, np.nan)).rank(axis=1, pct=True)
    return ranked.to_numpy(dtype=np.float64)


def summed(platform_pct: Grid, technical_pct: Grid) -> Grid:
    """The two percentiles added, rounded so that equal sums stay equal."""
    return np.round(platform_pct + technical_pct, SUM_PLACES)


def combined_score(platform: Grid, technical: Grid, pool: Mask) -> Grid:
    """Daily percentile of the two models' summed percentiles, each among the pool's scores."""
    both = summed(daily_percentile(platform, pool), daily_percentile(technical, pool))
    return daily_percentile(both, pool)


def ordered(held: Held, age: int, pct: float, scored: bool) -> Held:
    """The holding with its reason to sell at the open that makes it age sessions old.

    pct is its score of the day before and scored whether that day had any; a check without
    any score is put off.
    """
    if held.owed is not None:
        return held
    due = held.unchecked or age % CHECK_EVERY == 0
    return replace(held, owed=open_order(age, due and scored, pct), unchecked=due and not scored)


def _ordered(today: Today, stock: str, held: Held) -> Held:
    age = today.row - today.quotes.row[held.entered]
    pct = float(today.quotes.score[today.row - 1, today.quotes.column[stock]])
    return ordered(held, age, pct, today.scored)


def _session(today: Today, stock: str, held: Held) -> Outcome:
    quotes, row, k = today.quotes, today.row, today.quotes.column[stock]
    if row >= quotes.delisted[k]:
        return Outcome(Fill(np.nan, at_open=True, stopped=False), Reason.DELISTED)
    then = float(quotes.factor[quotes.row[held.entered], k])
    stop = rebase(held.stop, then, float(quotes.factor[row, k]))
    return session(quotes.bar(row, k), stop, held.owed)


def _sold(today: Today, stock: str, held: Held, outcome: Outcome) -> Trade:
    """A filled sale; a delisted holding settles at its last worth, without slippage."""
    fill, costs, k = outcome.fill, today.costs, today.quotes.column[stock]
    if fill is None:
        raise ValueError(f"{stock} was not filled on {today.day}")
    price, gross = fill.price, held.worth
    if outcome.reason != Reason.DELISTED:
        places = OPEN_PLACES if fill.at_open else STOP_PLACES
        price = float(costs.sold_at(np.asarray(fill.price), places))
        gross = today.shares(stock, held) * price
    amount = gross * (1 - costs.sell_fee)
    return Trade(
        day=today.day,
        stock=stock,
        side=Side.SELL,
        price=price,
        amount=amount,
        entered=held.entered,
        reason=outcome.reason,
        net=amount / held.spent - 1,
        sessions=today.row - today.quotes.row[held.entered],
        waited=held.waited,
        limit_down_open=bool(today.quotes.limit_down_open[today.row, k]),
    )


def _open_worth(today: Today, ledger: Ledger) -> float:
    """Cash and holdings at this open; a stock that does not trade stands at its last close."""
    quotes, row = today.quotes, today.row
    worth = ledger.cash
    for stock, held in ledger.held.items():
        k = quotes.column[stock]
        moved = quotes.opens[row, k] / quotes.marks[row - 1, k] if quotes.traded[row, k] else 1.0
        worth += held.worth * float(moved)
    return worth


def entries(quotes: Quotes, row: int, taken: Mapping[str, Held]) -> list[str]:
    """New names among the best buyable scores of the day before; ties go by stock id.

    A stock without an ATR on the signal day has no stop and counts as not buyable.
    """
    score = quotes.score[row - 1]
    buyable = quotes.traded[row] & ~quotes.limit_up_open[row] & np.isfinite(quotes.atr[row - 1])
    names = np.flatnonzero(np.isfinite(score) & buyable)
    best = names[np.argsort(-score[names], kind="stable")][:LOOKED_AT]
    fresh = [quotes.stocks[k] for k in best if quotes.stocks[k] not in taken]
    return fresh[: min(ENTRIES, SLOTS - len(taken))]


def _buy(today: Today, stock: str, spent: float) -> tuple[Held, Trade]:
    """A new holding, put at what its shares were worth at the last close like the others."""
    quotes, row, k = today.quotes, today.row, today.quotes.column[stock]
    factor = float(quotes.factor[row, k])
    entry = quotes.bar(row, k).open
    stop = stop_price(entry, float(quotes.atr[row - 1, k]) / factor)
    price = float(today.costs.bought_at(np.asarray(entry)))
    shares = spent * (1 - today.costs.buy_fee) / price
    worth = shares * float(quotes.marks[row - 1, k]) / factor
    return Held(today.day, worth, stop, spent), Trade(today.day, stock, Side.BUY, price, spent)


def _closed(today: Today, stock: str, held: Held, outcome: Outcome) -> Held:
    """A kept holding at today's close, with the sale it still owes."""
    quotes, row, k = today.quotes, today.row, today.quotes.column[stock]
    worth = held.worth * float(quotes.marks[row, k] / quotes.marks[row - 1, k])
    waited = held.waited + int(outcome.waiting)
    return replace(held, worth=worth, owed=outcome.reason, waited=waited)


def _sales(
    today: Today, held: Mapping[str, Held], outcomes: Mapping[str, Outcome], at_open: bool
) -> list[Trade]:
    return [
        _sold(today, stock, held[stock], outcome)
        for stock, outcome in outcomes.items()
        if outcome.fill is not None and (outcome.fill.at_open or not at_open)
    ]


def _entered(today: Today, ledger: Ledger) -> tuple[Ledger, list[Trade]]:
    """The ledger after the open's entries, each a slot's share of its worth or the cash left."""
    each = _open_worth(today, ledger) / SLOTS
    cash, held, trades = ledger.cash, dict(ledger.held), []
    for stock in entries(today.quotes, today.row, ledger.held):
        spent = min(cash, each)
        if spent < CASH_FLOOR:
            break
        held[stock], trade = _buy(today, stock, spent)
        trades.append(trade)
        cash -= spent
    return Ledger(cash, held), trades


def step(quotes: Quotes, row: int, ledger: Ledger, costs: Costs) -> tuple[Ledger, list[Trade]]:
    """The session of row on the scores of the day before: open sales, entries, stops, close."""
    today = Today(quotes, row, costs)
    before = {stock: _ordered(today, stock, held) for stock, held in ledger.held.items()}
    outcomes = {stock: _session(today, stock, held) for stock, held in before.items()}
    first = _sales(today, before, outcomes, at_open=True)
    gone = {trade.stock for trade in first}
    kept = {stock: held for stock, held in before.items() if stock not in gone}
    entered, bought = _entered(today, Ledger(ledger.cash + _received(first), kept))
    later = {
        stock: outcomes[stock] if stock in kept else _session(today, stock, held)
        for stock, held in entered.held.items()
    }
    stopped = _sales(today, entered.held, later, at_open=False)
    closed = {
        stock: _closed(today, stock, held, later[stock])
        for stock, held in entered.held.items()
        if later[stock].fill is None
    }
    return Ledger(entered.cash + _received(stopped), closed), [*first, *bought, *stopped]


def _received(sales: list[Trade]) -> float:
    return sum(sale.amount for sale in sales)


@dataclass(frozen=True)
class Book:
    daily: pd.DataFrame
    trades: pd.DataFrame
    ledger: Ledger


def simulate(quotes: Quotes, first_signal: int, costs: Costs) -> Book:
    """One book from cash 1.0 on the first signal day through the last day, nothing closed out."""
    ledger = Ledger()
    rows = [(quotes.days[first_signal], ledger.worth, ledger.cash, 0)]
    trades: list[Trade] = []
    for row in range(first_signal + 1, len(quotes.days)):
        ledger, done = step(quotes, row, ledger, costs)
        trades += done
        rows.append((quotes.days[row], ledger.worth, ledger.cash, len(ledger.held)))
    daily = pd.DataFrame(rows, columns=["date", "worth", "cash", "held"])
    columns = [item.name for item in fields(Trade)]
    return Book(daily, pd.DataFrame(trades, columns=columns), ledger)

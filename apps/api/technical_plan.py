"""What the technical list expects its books to do at the next open, and what they then did."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from django.db.models import Q
from django.utils import timezone

from apps.api.technical_state import main_lists
from apps.research.models import (
    BookPhase,
    BookStatus,
    TechnicalBookDay,
    TechnicalSignal,
    TechnicalTrade,
)
from apps.research.technical.book import ENTRIES, LOOKED_AT, SLOTS
from apps.research.technical.daybook import opening
from apps.research.technical.models import TechnicalBook
from apps.research.technical.position import Reason

Row = dict[str, Any]
LIMITS = {"slots": SLOTS, "entries": ENTRIES, "looked_at": LOOKED_AT}


@dataclass(frozen=True)
class Pick:
    """A stock the book may buy; after is how many before it must be unbuyable first."""

    stock: str
    after: int = 0


@dataclass(frozen=True)
class Plan:
    """One book's next open if every holding opens above its stop and every sale goes through."""

    kept: tuple[str, ...]
    sold: tuple[str, ...]
    room: int
    buys: tuple[Pick, ...]
    backups: tuple[Pick, ...]
    no_buy: str | None

    def mark(self, stock: str) -> str:
        """The one word a candidate's card says of it."""
        if stock in self.kept:
            return "kept"
        for name, picks in (("buy", self.buys), ("backup", self.backups)):
            if any(pick.stock == stock for pick in picks):
                return name
        return "sell" if stock in self.sold else "skip"


def _no_buy(scored: bool, room: int, order: Sequence[str]) -> str:
    if not scored:
        return "no_scores"
    if room == 0:
        return "full"
    return "held" if order else "no_order"


def plan_of(actions: Iterable[Mapping[str, Any]], order: Sequence[str], scored: bool) -> Plan:
    """The buys of the book's entries, for the first places of the list in buying order.

    entries drops the unbuyable before it takes the best LOOKED_AT, so each one lets the next
    place in; a stock that only unsold holdings stand before is never reached.
    """
    sells = {row["stock_id"]: row["reason"] for row in actions if row["next_action"] == "sell"}
    kept = tuple(row["stock_id"] for row in actions if row["next_action"] != "sell")
    room = min(ENTRIES, SLOTS - len(kept))
    places = [stock for stock in order if sells.get(stock) != Reason.DELISTED]
    fresh = [(place, stock) for place, stock in enumerate(places, 1) if stock not in kept]
    picks = [
        Pick(stock, max(turn - room, place - LOOKED_AT, 0))
        for turn, (place, stock) in enumerate(fresh, 1)
    ]
    reached = [pick for before, pick in enumerate(picks) if pick.after <= before] if room else []
    buys = tuple(pick for pick in reached if not pick.after)
    backups = tuple(pick for pick in reached if pick.after)
    no_buy = None if buys else _no_buy(scored, room, places)
    return Plan(kept, tuple(sells), room, buys, backups, no_buy)


@dataclass(frozen=True)
class Compared:
    """The earlier list the first places are compared with; previous is the one just before."""

    day: date
    previous: date
    top: frozenset[str]

    def fields(self) -> Row:
        return {"date": self.day, "previous": self.previous}


def compared_with(day: date) -> Compared | None:
    """The last list before the day that had scores, None without one."""
    lists = main_lists().filter(signal_date__lt=day).order_by("-signal_date")
    scored = lists.filter(status=BookStatus.LISTED)
    last = scored.values_list("signal_date", flat=True).first()
    previous = lists.values_list("signal_date", flat=True).first()
    if last is None or previous is None:
        return None
    top = TechnicalSignal.objects.filter(date=last, buy_order__lte=LOOKED_AT)
    return Compared(last, previous, frozenset(top.values_list("stock_id", flat=True)))


def is_new(signal: TechnicalSignal, compared: Compared | None) -> bool | None:
    """Whether the stock is in the first places now and was not on the compared list."""
    if compared is None:
        return None
    place = signal.buy_order
    return place is not None and place <= LOOKED_AT and signal.stock_id not in compared.top


@dataclass(frozen=True)
class Filled:
    """The main book's fill of a list: its trade day and the trades it entered and left."""

    day: date
    entered: list[TechnicalTrade]
    left: list[TechnicalTrade]

    @property
    def stocks(self) -> set[str]:
        return {trade.stock_id for trade in (*self.entered, *self.left)}

    def fields(self, names: Mapping[str, str]) -> Row:
        return {
            "trade_date": self.day,
            "buys": [_named(trade.stock_id, names) for trade in self.entered],
            "sells": [
                {
                    **_named(trade.stock_id, names),
                    "reason": trade.exit_reason,
                    "waited": trade.waited,
                    "at_open": trade.exit_reason != Reason.STOP or bool(trade.waited),
                }
                for trade in self.left
            ],
        }


def filled_on(signal: date) -> Filled | None:
    fill = TechnicalBookDay.objects.filter(
        book=TechnicalBook.DISCOUNTED, phase=BookPhase.FILL, signal_date=signal
    )
    day = fill.values_list("trade_date", flat=True).first()
    if day is None:
        return None
    rows = TechnicalTrade.objects.filter(
        Q(entry_date=day) | Q(exit_date=day), spent_discounted__isnull=False
    )
    trades = list(rows.order_by("stock_id", "entry_date"))
    return Filled(
        day,
        [trade for trade in trades if trade.entry_date == day],
        [trade for trade in trades if trade.exit_date == day],
    )


def _named(stock: str, names: Mapping[str, str]) -> Row:
    return {"stock_id": stock, "name": names.get(stock)}


def _book_fields(
    plan: Plan,
    actions: Iterable[Mapping[str, Any]],
    places: Mapping[str, int | None],
    names: Mapping[str, str],
) -> Row:

    def pick_fields(pick: Pick) -> Row:
        return {
            **_named(pick.stock, names),
            "buy_order": places[pick.stock],
            "same_day": pick.stock in plan.sold,
        }

    return {
        "kept": len(plan.kept),
        "room": plan.room,
        "no_buy": plan.no_buy,
        "buys": [pick_fields(pick) for pick in plan.buys],
        "backups": [{**pick_fields(pick), "after": pick.after} for pick in plan.backups],
        "sells": [
            {
                **_named(row["stock_id"], names),
                "reason": row["reason"],
                "sell_due_since": row["sell_due_since"],
            }
            for row in actions
            if row["next_action"] == "sell"
        ],
    }


@dataclass(frozen=True)
class DayPlan:
    """Both books' plans of a list that is the day's own, and the main book's fill of it."""

    trade: date
    actions: Mapping[str, Sequence[Mapping[str, Any]]]
    places: Mapping[str, int | None]
    books: Mapping[str, Plan]
    filled: Filled | None

    @property
    def main(self) -> Plan:
        return self.books["discounted"]

    @property
    def stocks(self) -> set[str]:
        return self.filled.stocks if self.filled else set()

    def fields(self, names: Mapping[str, str]) -> Row:
        return {
            "opened": timezone.now() >= opening(self.trade),
            "books": {
                name: _book_fields(plan, self.actions[name], self.places, names)
                for name, plan in self.books.items()
            },
            "filled": self.filled.fields(names) if self.filled else None,
        }


def day_plan(
    shown: TechnicalBookDay,
    trade: date,
    full: Sequence[Mapping[str, Any]],
    candidates: Sequence[TechnicalSignal],
) -> DayPlan:
    """The plans of a shown list, from its candidates in buying order."""
    actions = {"discounted": shown.actions or [], "full": full}
    places = {signal.stock_id: signal.buy_order for signal in candidates}
    scored = shown.status == BookStatus.LISTED
    books = {name: plan_of(rows, list(places), scored) for name, rows in actions.items()}
    return DayPlan(trade, actions, places, books, filled_on(shown.signal_date))

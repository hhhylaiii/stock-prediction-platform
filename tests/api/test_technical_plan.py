"""The plan of a list against the entries of the shadow book itself."""

from collections.abc import Sequence
from dataclasses import replace
from itertools import combinations
from random import Random
from typing import Any

import numpy as np
import pytest

from apps.api.technical import SHOWN
from apps.api.technical_plan import Plan, plan_of
from apps.research.technical.book import (
    ENTRIES,
    LOOKED_AT,
    SLOTS,
    Held,
    Ledger,
    Side,
    entries,
    step,
)
from apps.research.technical.costs import DISCOUNTED
from apps.research.technical.position import Reason
from tests.research.technical_quotes import DAYS, edited, halted, quotes
from tests.technical_rows import keep, sell

ROW = 1
POOL = 24


def ranked(scores: Sequence[float]) -> list[str]:
    """The stocks as the list orders them: best score first, ties by stock id."""
    return [str(1000 + k) for k in np.argsort(-np.array(scores), kind="stable")]


def planned(order: Sequence[str], kept: Sequence[str], sold: Sequence[str] = ()) -> Plan:
    actions = [*(keep(stock, DAYS[6]) for stock in kept), *(sell(s, "check") for s in sold)]
    return plan_of(actions, order[:SHOWN], scored=True)


def bought(scores: Sequence[float], kept: Sequence[str], closed: Sequence[str]) -> list[str]:
    """What entries buys at the open with the closed stocks halted."""
    market = quotes(2, len(scores), score=np.tile(np.array(scores), (2, 1)))
    out = [int(stock) - 1000 for stock in closed]
    taken = {stock: Held(DAYS[0], 0.1, 50.0, 0.1) for stock in kept}
    return entries(replace(market, **halted(market, (ROW, out))), ROW, taken)


def derived(plan: Plan, closed: Sequence[str]) -> list[str]:
    """The buys a reader works out from the page: expected ones first, then those reached."""
    picks = [*plan.buys, *plan.backups]
    names = [pick.stock for pick in picks]
    out = [
        pick.stock
        for at, pick in enumerate(picks)
        if pick.stock not in closed and sum(name in closed for name in names[:at]) >= pick.after
    ]
    return out[: plan.room]


def test_the_plan_and_its_backups_give_the_buys_of_the_book() -> None:
    """Any holdings, ties and up to two halts among the names the plan shows."""
    random, seen = Random(7), set[int]()  # noqa: S311
    for _ in range(1500):
        scores = [random.randint(1, 30) / 30 for _ in range(POOL)]
        order = ranked(scores)
        kept = random.sample(order[: random.choice([10, 14, POOL])], random.randint(0, SLOTS))
        plan = planned(order, kept)
        names = [pick.stock for pick in (*plan.buys, *plan.backups)]
        assert [pick.stock for pick in plan.buys] == bought(scores, kept, [])
        for halts in range(3):
            for closed in combinations(names, halts):
                actual = bought(scores, kept, closed)
                shown = [stock for stock in actual if stock in order[:SHOWN]]
                assert derived(plan, closed) == shown
                seen.add(halts)
    assert seen == {0, 1, 2}


def test_a_name_past_the_eighth_enters_when_one_before_it_cannot_be_bought() -> None:
    scores = [1 - k / 100 for k in range(POOL)]
    order = ranked(scores)
    kept = order[:6]

    plan = planned(order, kept)

    assert [pick.stock for pick in plan.buys] == order[6:8]
    assert [(pick.stock, pick.after) for pick in plan.backups] == [(order[8], 1), (order[9], 2)]
    assert bought(scores, kept, order[6:7]) == [order[7], order[8]]
    assert bought(scores, kept, order[6:8]) == [order[8], order[9]]


def test_a_backup_behind_a_holding_needs_more_halts_than_its_turn() -> None:
    scores = [1 - k / 100 for k in range(POOL)]
    order = ranked(scores)
    kept = [*order[:6], order[8]]

    plan = planned(order, kept)

    assert [(pick.stock, pick.after) for pick in plan.backups] == [(order[9], 2)]
    assert bought(scores, kept, order[6:7]) == [order[7]]
    assert bought(scores, kept, order[6:8])[0] == order[9]


def test_a_kept_holding_that_cannot_trade_lets_one_more_in_than_planned() -> None:
    """Known and told on the page: the plan takes every holding it keeps to trade."""
    scores = [1 - k / 100 for k in range(POOL)]
    order = ranked(scores)

    plan = planned(order, order[:LOOKED_AT])

    assert (plan.buys, plan.no_buy) == ((), "held")
    assert bought(scores, order[:LOOKED_AT], []) == []
    assert bought(scores, order[:LOOKED_AT], order[:1]) == [order[8]]


def test_a_name_only_holdings_stand_before_is_no_backup() -> None:
    scores = [1 - k / 100 for k in range(POOL)]
    order = ranked(scores)
    kept = [*order[:7], order[8]]

    plan = planned(order, kept)

    assert ([pick.stock for pick in plan.buys], plan.backups) == ([order[7]], ())
    assert order[9] not in bought(scores, kept, [order[7]])


@pytest.mark.parametrize(
    ("kept", "sold", "room", "buys", "no_buy"),
    [
        (SLOTS, 0, 0, 0, "full"),
        (SLOTS - 1, 0, 1, 1, None),
        (SLOTS - 1, 1, 1, 1, None),
        (SLOTS - 2, 2, 2, 2, None),
        (0, 0, ENTRIES, ENTRIES, None),
    ],
)
def test_the_room_is_what_the_kept_holdings_leave(
    kept: int, sold: int, room: int, buys: int, no_buy: str | None
) -> None:
    order = [str(1000 + k) for k in range(POOL)]
    others = order[SHOWN:]

    plan = planned(order, others[:kept], others[kept : kept + sold])

    assert (plan.room, len(plan.buys), plan.no_buy) == (room, buys, no_buy)
    assert bool(plan.backups) == bool(buys)


def test_the_first_places_all_held_leave_nothing_to_buy() -> None:
    order = [str(1000 + k) for k in range(POOL)]
    plan = planned(order, order[:LOOKED_AT])
    assert (plan.room, plan.buys, plan.backups, plan.no_buy) == (2, (), (), "held")


@pytest.mark.parametrize(("scored", "said"), [(False, "no_scores"), (True, "no_order")])
def test_a_list_without_places_says_why(scored: bool, said: str) -> None:
    """A full book on a day without scores also says that, not that it is full."""
    full = [keep(str(1000 + k), DAYS[6]) for k in range(SLOTS)]
    assert plan_of([], [], scored).no_buy == said
    assert plan_of(full, [], scored=False).no_buy == "no_scores"


def test_a_stock_sold_at_the_open_can_be_bought_back() -> None:
    order = [str(1000 + k) for k in range(POOL)]
    plan = planned(order, [], [order[0]])
    assert (plan.buys[0].stock, plan.mark(order[0])) == (order[0], "buy")
    assert (plan.sold, plan.mark(order[9])) == (
        (order[0],),
        "backup",
    )


def test_a_delisted_holding_is_never_bought_back() -> None:
    order = [str(1000 + k) for k in range(POOL)]
    plan = plan_of([sell(order[0], Reason.DELISTED)], order[:SHOWN], scored=True)
    assert [pick.stock for pick in plan.buys] == order[1:3]
    assert plan.mark(order[0]) == "sell"


def gapped(names: int, down: Sequence[int]) -> Any:
    """Row 1 opens far under the stops of the given columns."""
    market = quotes(2, names, score=np.tile(1 - np.arange(names) / 100, (2, 1)))
    cells = (ROW, list(down))
    prices = {"opens": 80.0, "highs": 81.0, "lows": 79.0, "closes": 80.0}
    return replace(
        market, **{name: edited(getattr(market, name), cells, at) for name, at in prices.items()}
    )


def test_two_holdings_opening_under_their_stops_buy_one_more_than_planned() -> None:
    """Nine held and none due, so one buy is planned; the gaps leave three slots, two are used.

    A closed weekday lies between the list and its trade day.
    """
    held = [str(1000 + k) for k in (0, *range(12, 20))]
    market = replace(gapped(POOL, [12, 13]), days=[DAYS[1], DAYS[3]])
    ledger = Ledger(0.1, {stock: Held(DAYS[1], 0.1, 90.0, 0.1) for stock in held})

    plan = planned(ranked(market.score[0]), held)
    _, trades = step(market, ROW, ledger, DISCOUNTED)

    assert [pick.stock for pick in plan.buys] == ["1001"]
    assert [t.stock for t in trades if t.side == Side.BUY] == ["1001", "1002"]
    assert [(t.stock, t.reason) for t in trades if t.side == Side.SELL] == [
        ("1012", Reason.GAP),
        ("1013", Reason.GAP),
    ]

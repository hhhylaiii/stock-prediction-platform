"""The plan, the fill and the new entries the technical list's endpoint serves."""

from datetime import date
from typing import Any

import pytest
import time_machine
from django.test import Client

from apps.etl.models import DataQualityLog
from apps.market.models import TradingCalendar
from tests.api.conftest import (
    NOV_2,
    OCT_28,
    OCT_29,
    OCT_30,
    add_bars,
    add_stock,
    envelope_of,
    sessions_until,
    taipei,
)
from tests.technical_rows import (
    add_fills,
    add_lists,
    add_model,
    add_signal,
    add_trade,
    keep,
    left,
    sell,
)

pytestmark = pytest.mark.usefixtures("calendar_in_db", "market")

OCT_27, NOV_3, NOV_9 = date(2026, 10, 27), date(2026, 11, 3), date(2026, 11, 9)
STOCKS = [str(9900 + n) for n in range(1, 13)]
HELD = [str(9950 + n) for n in range(1, 11)]


@pytest.fixture(autouse=True)
def before_the_open() -> Any:
    with time_machine.travel(taipei(2026, 11, 2, 8, 30), tick=False):
        yield


@pytest.fixture
def market(calendar_in_db: list[date]) -> None:
    """Twelve candidates and ten more names to hold, all with bars, and a model since the 27th."""
    days = sessions_until(OCT_30)[-5:]
    for stock in (*STOCKS, *HELD):
        add_stock(stock, f"名{stock}")
        add_bars(stock, days, [100.0] * len(days))
    add_model(OCT_27)


def rank(day: date, stocks: list[str]) -> None:
    for order, stock in enumerate(stocks, start=1):
        add_signal(day, stock, order)


def hold(*stocks: str) -> None:
    for stock in stocks:
        add_trade(OCT_27, OCT_28, stock)


def day_of(client: Client, **query: str) -> dict[str, Any]:
    response = client.get("/api/technical/signals", query)
    assert response.status_code == 200
    data: dict[str, Any] = envelope_of(response)["data"]
    return data


def marks(data: dict[str, Any]) -> list[str]:
    return [row["plan"] for row in data["candidates"]]


def new(data: dict[str, Any]) -> list[str]:
    return [row["stock_id"] for row in data["candidates"] if row["is_new"]]


def codes(rows: list[dict[str, Any]]) -> list[str]:
    return [row["stock_id"] for row in rows]


def test_the_plan_names_the_buys_the_backups_and_the_sales(client: Client) -> None:
    hold(*HELD[:8], STOCKS[0], STOCKS[3])
    due = [sell(STOCKS[0], "cap"), sell(STOCKS[3], "stop", OCT_29)]
    add_lists(OCT_30, NOV_2, [*(keep(stock, NOV_9) for stock in HELD[:8]), *due])
    rank(OCT_30, STOCKS)

    data = day_of(client)

    book = data["plan"]["books"]["discounted"]
    assert (data["plan"]["opened"], data["plan"]["filled"]) == (False, None)
    assert (book["kept"], book["room"], book["no_buy"]) == (8, 2, None)
    assert book["buys"] == [
        {"stock_id": STOCKS[0], "name": "名9901", "buy_order": 1, "same_day": True},
        {"stock_id": STOCKS[1], "name": "名9902", "buy_order": 2, "same_day": False},
    ]
    assert [(row["stock_id"], row["after"]) for row in book["backups"]] == [
        (stock, turn) for turn, stock in enumerate(STOCKS[2:10], start=1)
    ]
    assert book["backups"][1]["same_day"] is True
    assert book["sells"] == [
        {"stock_id": STOCKS[0], "name": "名9901", "reason": "cap", "sell_due_since": None},
        {"stock_id": STOCKS[3], "name": "名9904", "reason": "stop", "sell_due_since": "2026-10-29"},
    ]
    assert marks(data) == ["buy", "buy", *["backup"] * 8]


def test_a_full_book_plans_no_buy_and_marks_the_cards(client: Client) -> None:
    hold(STOCKS[1], *HELD[:9])
    add_lists(OCT_30, NOV_2, [keep(stock, NOV_9) for stock in (STOCKS[1], *HELD[:9])])
    rank(OCT_30, STOCKS)

    data = day_of(client)

    book = data["plan"]["books"]["discounted"]
    assert (book["kept"], book["room"], book["no_buy"]) == (10, 0, "full")
    assert (book["buys"], book["backups"], book["sells"]) == ([], [], [])
    assert marks(data) == ["skip", "kept", *["skip"] * 8]


def test_a_holding_due_and_not_bought_back_can_be_a_backup(client: Client) -> None:
    """One slot opens and the first name takes it; the sold one, ninth, waits its turn."""
    hold(*HELD[:9], STOCKS[8])
    held = [keep(stock, NOV_9) for stock in HELD[:9]]
    add_lists(OCT_30, NOV_2, [*held, sell(STOCKS[8], "check")])
    rank(OCT_30, STOCKS)
    assert marks(day_of(client))[8] == "backup"


def test_a_sale_from_a_book_that_stays_full_is_marked_as_one(client: Client) -> None:
    hold(*HELD, STOCKS[8])
    add_lists(OCT_30, NOV_2, [*(keep(s, NOV_9) for s in HELD), sell(STOCKS[8], "check")])
    rank(OCT_30, STOCKS)
    assert marks(day_of(client))[8] == "sell"


def test_each_book_has_its_own_plan(client: Client) -> None:
    hold(*HELD)
    main = [keep(stock, NOV_9) for stock in HELD]
    add_lists(OCT_30, NOV_2, main, [*main[:9], sell(HELD[9], "stop", OCT_30)])
    rank(OCT_30, STOCKS)

    books = day_of(client)["plan"]["books"]

    assert (books["discounted"]["no_buy"], books["discounted"]["sells"]) == ("full", [])
    assert codes(books["full"]["buys"]) == [STOCKS[0]]
    assert codes(books["full"]["sells"]) == [HELD[9]]


def test_a_day_without_scores_still_plans_its_sales(client: Client) -> None:
    hold(HELD[0], HELD[1])
    actions = [sell(HELD[0], "cap"), keep(HELD[1], NOV_9)]
    add_lists(OCT_30, NOV_2, actions, scored=0)

    data = day_of(client)

    book = data["plan"]["books"]["discounted"]
    assert (data["state"], book["no_buy"], book["buys"]) == ("empty", "no_scores", [])
    assert codes(book["sells"]) == [HELD[0]]


def test_an_older_list_shown_for_a_missing_one_has_no_plan(client: Client) -> None:
    add_lists(OCT_28, OCT_29)
    rank(OCT_28, STOCKS[:4])
    add_lists(OCT_29, OCT_30)
    rank(OCT_29, STOCKS[2:6])
    DataQualityLog.objects.create(
        date=OCT_30,
        check_name="research_technical",
        severity="error",
        detail={"reason": "timeout"},
    )

    data = day_of(client)

    assert (data["state"], data["signal_date"], data["plan"]) == ("failed", "2026-10-29", None)
    assert marks(data) == [None] * 4
    assert (data["compared"]["date"], new(data)) == ("2026-10-28", STOCKS[4:6])


def test_a_missing_day_has_neither_plan_nor_comparison(client: Client) -> None:
    add_lists(OCT_30, NOV_2)
    data = day_of(client, date="2026-10-29")
    assert (data["state"], data["plan"], data["compared"]) == ("missing", None, None)


@pytest.mark.parametrize(("minute", "opened"), [(59, False), (60, True)])
def test_the_open_passes_at_nine(client: Client, minute: int, opened: bool) -> None:
    add_lists(OCT_30, NOV_2)
    with time_machine.travel(taipei(2026, 11, 2, 8 + minute // 60, minute % 60), tick=False):
        assert day_of(client)["plan"]["opened"] is opened


def test_a_trade_day_closed_after_the_list_has_not_opened(client: Client) -> None:
    add_lists(OCT_30, NOV_2)
    TradingCalendar.objects.filter(date=NOV_2).update(is_trading_day=False)
    with time_machine.travel(taipei(2026, 11, 2, 10), tick=False):
        data = day_of(client)
    assert (data["trade_date"], data["plan"]["opened"]) == ("2026-11-03", False)


def test_a_booked_day_tells_what_the_main_book_did(client: Client) -> None:
    """A stock only the full-cost book traded stays out; an intraday stop is told apart."""
    add_lists(OCT_29, OCT_30, [keep(HELD[0], NOV_9), keep(HELD[1], NOV_9), sell(HELD[2], "cap")])
    add_fills(OCT_29, OCT_30, 1.0, 1.0)
    add_trade(OCT_27, OCT_28, HELD[0], **left(OCT_30, "gap"))
    add_trade(OCT_27, OCT_28, HELD[1], **left(OCT_30, "stop"))
    add_trade(OCT_27, OCT_28, HELD[2], **left(OCT_30, "stop", waited=1))
    add_trade(OCT_29, OCT_30, STOCKS[10])
    add_trade(OCT_29, OCT_30, STOCKS[1], spent_discounted=None)
    add_trade(OCT_27, OCT_28, STOCKS[2], **left(OCT_29))

    filled = day_of(client, date="2026-10-29")["plan"]["filled"]

    assert (filled["trade_date"], filled["buys"]) == (
        "2026-10-30",
        [{"stock_id": STOCKS[10], "name": "名9911"}],
    )
    assert [(r["stock_id"], r["reason"], r["waited"]) for r in filled["sells"]] == [
        (HELD[0], "gap", 0),
        (HELD[1], "stop", 0),
        (HELD[2], "stop", 1),
    ]


def test_the_first_list_has_nothing_to_compare_with(client: Client) -> None:
    add_lists(OCT_30, NOV_2)
    rank(OCT_30, STOCKS)
    data = day_of(client)
    assert data["compared"] is None
    assert [row["is_new"] for row in data["candidates"]] == [None] * 10


def test_a_list_after_only_a_day_without_scores_has_nothing_to_compare_with(client: Client) -> None:
    add_lists(OCT_29, OCT_30, scored=0)
    add_lists(OCT_30, NOV_2)
    rank(OCT_30, STOCKS)
    data = day_of(client)
    assert data["compared"] is None
    assert [row["is_new"] for row in data["candidates"]] == [None] * 10


def test_new_means_outside_the_first_eight_of_the_list_before(client: Client) -> None:
    """The weekend between the two days changes nothing; ninth before is new, ninth now is not."""
    add_lists(OCT_30, NOV_2)
    rank(OCT_30, STOCKS)
    add_lists(NOV_2, NOV_3)
    rank(NOV_2, [STOCKS[8], STOCKS[11], *STOCKS[:6], STOCKS[10], STOCKS[7]])

    with time_machine.travel(taipei(2026, 11, 3, 8, 30), tick=False):
        data = day_of(client)

    assert data["compared"] == {"date": "2026-10-30", "previous": "2026-10-30"}
    assert new(data) == [STOCKS[8], STOCKS[11]]


def test_a_day_without_scores_is_skipped_in_the_comparison(client: Client) -> None:
    add_lists(OCT_28, OCT_29)
    rank(OCT_28, STOCKS[:8])
    add_lists(OCT_29, OCT_30, scored=0)
    add_lists(OCT_30, NOV_2)
    rank(OCT_30, STOCKS[1:9])

    data = day_of(client)

    assert data["compared"] == {"date": "2026-10-28", "previous": "2026-10-29"}
    assert new(data) == [STOCKS[8]]


def test_a_past_day_is_compared_with_its_own_day_before(client: Client) -> None:
    for day, trade, first in ((OCT_28, OCT_29, 0), (OCT_29, OCT_30, 1), (OCT_30, NOV_2, 2)):
        add_lists(day, trade)
        rank(day, STOCKS[first : first + 8])

    data = day_of(client, date="2026-10-29")

    assert data["compared"]["date"] == "2026-10-28"
    assert new(data) == [STOCKS[8]]

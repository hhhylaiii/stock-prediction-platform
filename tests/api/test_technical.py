from datetime import date
from typing import Any

import pytest
import time_machine
from django.test import Client
from pytest_django import DjangoAssertNumQueries

from apps.api.technical import SHOWN
from apps.market.models import TradingCalendar
from apps.research.technical.position import CAP
from tests.api.conftest import (
    NOV_2,
    OCT_28,
    OCT_29,
    OCT_30,
    SESSIONS,
    add_bars,
    add_stock,
    envelope_of,
    sessions_until,
    taipei,
)
from tests.technical_rows import add_lists, add_model, add_signal, add_trade, keep, left, sell

pytestmark = pytest.mark.usefixtures("calendar_in_db", "market")

NOV_3, NOV_4, NOV_9 = date(2026, 11, 3), date(2026, 11, 4), date(2026, 11, 9)
OCT_26, OCT_27 = date(2026, 10, 26), date(2026, 10, 27)
STOCKS = {"9901": "甲一", "9902": "乙二", "9903": "丙三", "9904": "丁四"}
RANKS = ("rank_pct", "tech_pct", "platform_pct", "platform_pct_universe")


@pytest.fixture(autouse=True)
def at_nine() -> Any:
    with time_machine.travel(taipei(2026, 11, 2, 9, 30), tick=False):
        yield


@pytest.fixture
def market(calendar_in_db: list[date]) -> None:
    """Four stocks that closed at 100 every day but 110 on the last, and a model since the 26th."""
    days = sessions_until(OCT_30)
    for stock, name in STOCKS.items():
        add_stock(stock, name)
        add_bars(stock, days, [100.0] * (len(days) - 1) + [110.0])
    add_model(OCT_26)


def day_of(client: Client, **query: str) -> dict[str, Any]:
    response = client.get("/api/technical/signals", query)
    assert response.status_code == 200
    data: dict[str, Any] = envelope_of(response)["data"]
    return data


def stock_of(client: Client, stock: str) -> dict[str, Any]:
    response = client.get(f"/api/stocks/{stock}/technical")
    assert response.status_code == 200
    data: dict[str, Any] = envelope_of(response)["data"]
    return data


def test_a_candidate_carries_its_scores_levels_and_bars(client: Client) -> None:
    add_lists(OCT_30, NOV_2)
    add_signal(
        OCT_30,
        "9901",
        1,
        entry_ref=110.0,
        stop=103.77,
        target_ref=122.46,
        support=101.24,
        support_date=OCT_28,
        resistance=118.0,
        resistance_date=OCT_27,
        tags=["breakout"],
    )

    [row] = day_of(client)["candidates"]

    bars = row.pop("bars")
    assert row == {
        "stock_id": "9901",
        "name": "甲一",
        "rank_pct": 0.95,
        "tech_pct": 0.9,
        "platform_pct": 0.8,
        "platform_pct_universe": 0.97,
        "buy_order": 1,
        "listed": True,
        "held": False,
        "is_new": None,
        "plan": "buy",
        "tags": ["breakout"],
        "entry_ref": 110.0,
        "stop": 103.5,
        "target_ref": 122.5,
        "stop_pct": pytest.approx(103.77 / 110 - 1, abs=1e-4),
        "target_pct": pytest.approx(122.46 / 110 - 1, abs=1e-4),
        "support": 101.0,
        "support_date": "2026-10-28",
        "resistance": 118.0,
        "resistance_date": "2026-10-27",
        "base_date": "2026-10-30",
        "base_factor": 1.0,
        "latest_factor": 1.0,
    }
    assert len(bars) == 30
    assert bars[-1] == {
        "date": "2026-10-30",
        "open": 109.0,
        "high": 112.0,
        "low": 108.0,
        "close": 110.0,
    }


def test_the_sum_of_the_percentiles_is_never_served(client: Client) -> None:
    add_lists(OCT_30, NOV_2, [keep("9901", NOV_9)])
    add_signal(OCT_30, "9901", 1, pct_sum=1.7345)
    add_trade(OCT_28, OCT_29, "9901")

    for path in ("/api/technical/signals", "/api/stocks/9901/technical"):
        text = client.get(path).content.decode()
        assert "pct_sum" not in text
        assert "1.7345" not in text


def test_only_the_first_ten_are_shown_in_their_order(client: Client) -> None:
    add_lists(OCT_30, NOV_2)
    for n in range(12, 0, -1):
        add_signal(OCT_30, f"98{n:02d}", n)
    add_signal(OCT_30, "9801x", None, rank_pct=None, platform_pct=None, pct_sum=None)

    rows = day_of(client)["candidates"]

    assert [row["buy_order"] for row in rows] == list(range(1, SHOWN + 1))
    assert rows[0]["name"] is None
    assert rows[0]["entry_ref"] is None


def test_a_holding_joins_its_trade_its_action_and_its_day(client: Client) -> None:
    add_lists(OCT_30, NOV_2, [keep("9901", NOV_4)], full=[keep("9902", NOV_4)])
    add_trade(OCT_27, OCT_28, "9901", entry_price=100.0, stop=94.27, target_ref=111.46)
    add_trade(OCT_28, OCT_29, "9902", spent_discounted=None)

    data = day_of(client)

    [row] = data["holdings"]
    assert len(row.pop("bars")) == 30
    assert row == {
        "stock_id": "9901",
        "name": "甲一",
        "in_full": False,
        "next_action": "keep",
        "reason": None,
        "next_check_date": "2026-11-04",
        "next_check_kind": "check",
        "check_deferred": False,
        "sell_due_since": None,
        "signal_date": "2026-10-27",
        "entry_date": "2026-10-28",
        "entry_price": 100.0,
        "stop": 94.2,
        "target_ref": 111.5,
        "last_price": 110.0,
        "last_price_date": "2026-10-30",
        "return_pct": 0.1,
        "days_held": 2,
        "last_exit_date": SESSIONS[SESSIONS.index(OCT_28) + CAP].isoformat(),
        "base_date": "2026-10-28",
        "base_factor": 1.0,
        "latest_factor": 1.0,
        "rank_pct": None,
        "tags": [],
        "support": None,
        "resistance": None,
    }
    assert data["full_only"] == [{"stock_id": "9902", "name": "乙二"}]


def test_a_holding_still_in_the_pool_brings_its_score_and_is_marked_in_the_candidates(
    client: Client,
) -> None:
    add_lists(OCT_30, NOV_2, [keep("9901", NOV_4), keep("9902", NOV_4)])
    add_trade(OCT_27, OCT_28, "9901")
    add_trade(OCT_27, OCT_28, "9902")
    add_signal(OCT_30, "9901", 1, support=95.0, support_date=OCT_27, tags=["volume"])
    add_signal(OCT_30, "9902", 300, rank_pct=0.4)
    add_signal(OCT_30, "9903", 2)

    data = day_of(client)

    assert [(row["stock_id"], row["held"]) for row in data["candidates"]] == [
        ("9901", True),
        ("9903", False),
    ]
    assert [row["rank_pct"] for row in data["holdings"]] == [0.95, 0.4]
    assert (data["holdings"][0]["support"], data["holdings"][0]["tags"]) == (95.0, ["volume"])
    assert [row["in_full"] for row in data["holdings"]] == [True, True]


def test_every_action_goes_out_as_the_list_wrote_it(client: Client) -> None:
    actions = [
        sell("9901", "check"),
        sell("9902", "cap"),
        sell("9903", "stop", since=OCT_29),
        sell("9904", "delisted"),
    ]
    add_lists(OCT_30, NOV_2, actions)
    for stock in STOCKS:
        add_trade(OCT_27, OCT_28, stock)

    rows = day_of(client)["holdings"]

    for row, action in zip(rows, actions, strict=True):
        assert {name: row[name] for name in action} == action


@pytest.mark.parametrize("deferred", [True, False])
def test_a_check_two_days_out_is_deferred_only_when_the_list_says_so(
    client: Client, deferred: bool
) -> None:
    add_lists(OCT_30, NOV_2, [keep("9901", NOV_3, check_deferred=deferred)])
    add_trade(OCT_27, OCT_28, "9901")

    [row] = day_of(client)["holdings"]

    assert (row["next_check_date"], row["check_deferred"]) == ("2026-11-03", deferred)


def test_a_past_day_does_not_tell_a_later_exit(client: Client) -> None:
    add_lists(OCT_28, OCT_29, [keep("9901", NOV_4)])
    add_lists(OCT_29, OCT_30, [sell("9901", "check")])
    add_lists(OCT_30, NOV_2)
    add_trade(OCT_27, OCT_28, "9901", **left(OCT_30, exit_price=103.0, net_discounted=0.0312))

    response = client.get("/api/technical/signals", {"date": "2026-10-28"})

    [row] = envelope_of(response)["data"]["holdings"]
    assert (row["next_action"], row["last_price"], row["days_held"]) == ("keep", 100.0, 0)
    for later in ('"exit_date"', "0.0312", "103.0", '"2026-10-30"', "110.0"):
        assert later not in response.content.decode().split('"holdings"')[1]
    assert day_of(client)["holdings"] == []


def test_a_stock_bought_again_shows_the_open_trade(client: Client) -> None:
    add_lists(OCT_30, NOV_2, [keep("9901", NOV_4)])
    add_trade(OCT_26, OCT_27, "9901", **left(OCT_30))
    add_trade(OCT_29, OCT_30, "9901", entry_price=105.0)

    assert day_of(client)["holdings"][0]["entry_price"] == 105.0


def test_the_two_books_may_hold_one_stock_from_two_days(client: Client) -> None:
    add_lists(OCT_30, NOV_2, [keep("9901", NOV_4)], full=[keep("9901", NOV_4)])
    add_trade(OCT_26, OCT_27, "9901", entry_price=98.0, spent_full=None)
    add_trade(OCT_28, OCT_29, "9901", entry_price=99.0, spent_discounted=None)

    data = day_of(client)

    assert [(row["entry_price"], row["in_full"]) for row in data["holdings"]] == [(98.0, True)]
    assert data["full_only"] == []
    assert stock_of(client, "9901")["position"]["entry_price"] == 98.0


def test_levels_move_to_the_latest_day_after_an_ex_date_and_keep_their_return(
    client: Client,
) -> None:
    days = sessions_until(OCT_30)
    add_stock("9905", "戊五")
    add_bars("9905", days, [200.0] * (len(days) - 1) + [90.0], [0.5] * (len(days) - 1) + [1.0])
    add_lists(OCT_30, NOV_2, [keep("9905", NOV_4)])
    add_trade(OCT_27, OCT_28, "9905", entry_price=200.0, stop=188.3, target_ref=223.1)

    [row] = day_of(client)["holdings"]

    assert (row["entry_price"], row["stop"], row["target_ref"]) == (100.0, 94.1, 112.0)
    assert (row["last_price"], row["return_pct"]) == (90.0, -0.1)
    assert (row["base_date"], row["base_factor"], row["latest_factor"]) == ("2026-10-28", 0.5, 1.0)


def test_an_ex_date_after_the_list_moves_the_list_s_levels_too(client: Client) -> None:
    add_stock("9905", "戊五")
    add_bars("9905", [OCT_28, OCT_29, OCT_30], [100.0, 100.0, 80.0], [0.8, 0.8, 1.0])
    add_lists(OCT_29, OCT_30)
    add_signal(OCT_29, "9905", 1, entry_ref=100.0, stop=94.0, target_ref=112.0)

    [row] = day_of(client, date="2026-10-29")["candidates"]

    assert (row["entry_ref"], row["stop"], row["target_ref"]) == (80.0, 75.2, 89.6)
    assert (row["stop_pct"], row["target_pct"]) == (-0.06, 0.12)
    assert [bar["close"] for bar in row["bars"]] == [80.0, 80.0]


def test_a_halted_holding_keeps_its_last_close(client: Client) -> None:
    add_stock("9905", "戊五")
    add_bars("9905", [OCT_28, OCT_29], [100.0, 95.0])
    add_lists(OCT_30, NOV_2, [keep("9905", NOV_4)])
    add_trade(OCT_27, OCT_28, "9905")

    [row] = day_of(client)["holdings"]

    assert (row["last_price"], row["return_pct"], row["days_held"]) == (95.0, -0.05, 2)
    assert row["last_price_date"] == "2026-10-29"


def test_the_list_names_the_first_check_of_a_stock_bought_on_its_trade_day(
    client: Client,
) -> None:
    add_lists(OCT_30, NOV_2)

    assert day_of(client)["first_check_date"] == "2026-11-09"


@pytest.mark.parametrize(
    ("closed", "trade", "first", "checks"),
    [
        ([], "2026-11-02", "2026-11-09", ["2026-11-04", "2026-11-05", "2026-11-03"]),
        ([2], "2026-11-03", "2026-11-10", ["2026-11-05", "2026-11-06", "2026-11-04"]),
        ([2, 3], "2026-11-04", "2026-11-11", ["2026-11-06", "2026-11-09", "2026-11-05"]),
        ([2, 5], "2026-11-03", "2026-11-11", ["2026-11-06", "2026-11-09", "2026-11-04"]),
    ],
)
def test_a_trade_day_closed_after_the_list_moves_it_and_every_check(
    client: Client, closed: list[int], trade: str, first: str, checks: list[str]
) -> None:
    held = [
        keep("9901", NOV_4),
        keep("9902", date(2026, 11, 5), next_check_kind="cap"),
        keep("9904", NOV_3, check_deferred=True),
        sell("9903", "check"),
    ]
    add_lists(OCT_30, NOV_2, held)
    days = sessions_until(OCT_30)
    add_trade(OCT_27, OCT_28, "9901")
    add_trade(days[-18], days[-17], "9902")
    add_trade(days[-6], days[-5], "9904")
    add_trade(days[-6], days[-5], "9903")
    TradingCalendar.objects.filter(date__in=[date(2026, 11, day) for day in closed]).update(
        is_trading_day=False
    )

    shown = day_of(client, date="2026-10-30")
    alone = stock_of(client, "9901")

    assert (shown["trade_date"], shown["first_check_date"]) == (trade, first)
    assert [row["next_check_date"] for row in shown["holdings"]] == [*checks, None]
    assert (alone["trade_date"], alone["position"]["next_check_date"]) == (trade, checks[0])


def test_a_check_day_closed_after_the_list_is_left_as_written(client: Client) -> None:
    add_lists(OCT_30, NOV_2, [keep("9901", NOV_3)])
    add_trade(OCT_27, OCT_28, "9901")
    TradingCalendar.objects.filter(date=NOV_3).update(is_trading_day=False)

    shown = day_of(client)

    assert shown["trade_date"] == "2026-11-02"
    assert shown["holdings"][0]["next_check_date"] == "2026-11-03"


def test_a_cap_past_the_calendar_is_left_out(client: Client) -> None:
    add_bars("9901", [date(2026, 11, day) for day in (2, 3, 4, 5, 6)], [100.0] * 5)
    add_lists(date(2026, 11, 6), NOV_9, [keep("9901", date(2026, 11, 12))])
    add_trade(NOV_4, date(2026, 11, 5), "9901")

    with time_machine.travel(taipei(2026, 11, 9, 9), tick=False):
        [row] = day_of(client)["holdings"]

    assert row["last_exit_date"] is None


def test_an_empty_day_still_lists_what_is_held(client: Client) -> None:
    add_lists(OCT_30, NOV_2, [keep("9901", NOV_3, check_deferred=True)], pool=0, scored=0)
    add_trade(OCT_27, OCT_28, "9901")

    data = day_of(client)

    assert (data["state"], data["candidates"]) == ("empty", [])
    assert [row["stock_id"] for row in data["holdings"]] == ["9901"]


def test_a_failed_morning_carries_the_last_written_list(client: Client) -> None:
    add_lists(OCT_29, OCT_30, [keep("9901", NOV_4)])
    add_trade(OCT_27, OCT_28, "9901")
    add_signal(OCT_29, "9902", 1)

    data = day_of(client)

    assert (data["state"], data["signal_date"]) == ("stale", "2026-10-29")
    assert [row["stock_id"] for row in data["candidates"]] == ["9902"]
    assert data["holdings"][0]["last_price"] == 100.0


def test_the_day_reads_the_same_number_of_times_for_one_stock_or_all(
    client: Client, django_assert_num_queries: DjangoAssertNumQueries
) -> None:
    add_lists(OCT_30, NOV_2, [keep(stock, NOV_4) for stock in STOCKS])
    for order, stock in enumerate(STOCKS, start=1):
        add_trade(OCT_27, OCT_28, stock)
        add_signal(OCT_30, stock, order)
    day_of(client)

    with django_assert_num_queries(13):
        day_of(client)


def test_a_stock_outside_the_list_shows_its_signal_unlisted(client: Client) -> None:
    add_lists(OCT_30, NOV_2)
    add_signal(OCT_30, "9901", 11, support=95.0, support_date=OCT_27)

    data = stock_of(client, "9901")

    assert (data["state"], data["signal_date"], data["in_pool"]) == ("ok", "2026-10-30", True)
    assert data["signal"]["listed"] is False
    assert (data["signal"]["buy_order"], data["signal"]["support"]) == (11, 95.0)
    assert (data["position"], data["trades"]) == (None, [])
    assert "bars" not in data["signal"]


def test_a_held_stock_out_of_the_pool_has_a_position_and_no_signal(client: Client) -> None:
    add_lists(OCT_30, NOV_2, [sell("9901", "stop", since=OCT_30)], full=[])
    add_trade(OCT_27, OCT_28, "9901")

    data = stock_of(client, "9901")

    assert (data["in_pool"], data["signal"]) == (False, None)
    position = data["position"]
    assert (position["in_full"], position["reason"]) == (False, "stop")
    assert (position["sell_due_since"], position["base_date"]) == ("2026-10-30", "2026-10-28")
    assert "bars" not in position


def test_past_trades_come_newest_first_with_their_own_days_prices(client: Client) -> None:
    add_lists(OCT_30, NOV_2)
    add_trade(OCT_26, OCT_27, "9901", **left(OCT_28, "delisted", exit_price=None))
    add_trade(
        OCT_27,
        OCT_28,
        "9901",
        spent_full=None,
        **left(OCT_30, "stop", waited=1, exit_price=93.77, net_full=None),
    )
    add_trade(OCT_29, OCT_30, "9901")

    trades = stock_of(client, "9901")["trades"]

    assert trades == [
        {
            "signal_date": "2026-10-27",
            "entry_date": "2026-10-28",
            "entry_price": 100.0,
            "exit_date": "2026-10-30",
            "exit_price": 93.8,
            "exit_reason": "stop",
            "waited": 1,
            "net_discounted": 0.025,
            "net_full": None,
        },
        {
            "signal_date": "2026-10-26",
            "entry_date": "2026-10-27",
            "entry_price": 100.0,
            "exit_date": "2026-10-28",
            "exit_price": None,
            "exit_reason": "delisted",
            "waited": 0,
            "net_discounted": 0.025,
            "net_full": 0.02,
        },
    ]


def test_an_unknown_stock_is_404_and_one_without_rows_is_plain(client: Client) -> None:
    assert client.get("/api/stocks/0000/technical").status_code == 404

    data = stock_of(client, "9901")

    assert (data["signal"], data["position"], data["trades"]) == (None, None, [])


@pytest.mark.parametrize("path", ["/api/technical/signals", "/api/stocks/9901/technical"])
def test_the_pages_only_read(client: Client, path: str) -> None:
    assert client.post(path).status_code == 405

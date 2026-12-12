from datetime import date, timedelta
from typing import Any

import pytest
from django.db import connection
from django.test import Client
from django.test.utils import CaptureQueriesContext
from pytest_django import DjangoAssertNumQueries

from tests.api.conftest import SESSIONS, add_bars, add_stock, envelope_of

pytestmark = pytest.mark.django_db

DAYS = SESSIONS[-10:]
URL = "/api/stocks/2330/bars"


def weekdays(start: date, count: int) -> list[date]:
    days: list[date] = []
    day = start
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return days


def bars_of(client: Client, **params: Any) -> dict[str, Any]:
    response = client.get(URL, params)
    assert response.status_code == 200
    return envelope_of(response)


def test_bars_are_raw_prices_newest_first_with_their_factor(client: Client) -> None:
    add_stock()
    add_bars("2330", DAYS[-3:], [100.0, 100.0, 90.0], factors=[0.9, 0.9, 1.0])

    body = bars_of(client)

    assert [bar["date"] for bar in body["data"]] == [day.isoformat() for day in DAYS[:-4:-1]]
    assert body["data"][-1] == {
        "date": DAYS[-3].isoformat(),
        "open": 99.0,
        "high": 102.0,
        "low": 98.0,
        "close": 100.0,
        "volume": 1_000_000,
        "turnover": 100_000_000,
        "adj_factor": 0.9,
    }
    assert body["meta"] == {
        "before": None,
        "limit": 500,
        "first_date": DAYS[-3].isoformat(),
        "adjusted_to": DAYS[-1].isoformat(),
        "anchor_factor": 1.0,
        "next_before": None,
    }


def test_pages_walk_back_to_the_first_bar_without_gaps_or_repeats(client: Client) -> None:
    add_stock()
    add_bars("2330", DAYS, [10.0 + n for n in range(10)])

    seen, before, pages = [], None, 0
    while True:
        body = bars_of(client, limit=3, **({"before": before} if before else {}))
        seen += [bar["date"] for bar in body["data"]]
        pages += 1
        before = body["meta"]["next_before"]
        if before is None:
            break
        assert before == body["data"][-1]["date"]

    assert pages == 4
    assert seen == [day.isoformat() for day in reversed(DAYS)]


def test_a_page_that_ends_on_the_first_bar_has_no_next_page(client: Client) -> None:
    add_stock()
    add_bars("2330", DAYS[-4:], [10.0] * 4)

    body = bars_of(client, limit=4)

    assert len(body["data"]) == 4
    assert body["meta"]["next_before"] is None


def test_before_is_exclusive(client: Client) -> None:
    add_stock()
    add_bars("2330", DAYS[-4:], [10.0] * 4)

    body = bars_of(client, before=DAYS[-2].isoformat())

    assert [bar["date"] for bar in body["data"]] == [DAYS[-3].isoformat(), DAYS[-4].isoformat()]
    assert body["meta"]["before"] == DAYS[-2].isoformat()


def test_untraded_days_are_left_out_but_still_anchor_the_adjustment(client: Client) -> None:
    add_stock()
    add_bars("2330", DAYS[-6:], [None, 10.0, None, 11.0, 12.0, None], factors=[0.8] * 5 + [0.5])

    body = bars_of(client)

    traded = [DAYS[-5], DAYS[-3], DAYS[-2]]
    assert [bar["date"] for bar in body["data"]] == [day.isoformat() for day in reversed(traded)]
    assert body["meta"]["first_date"] == DAYS[-5].isoformat()
    assert body["meta"]["adjusted_to"] == DAYS[-1].isoformat()
    assert body["meta"]["anchor_factor"] == 0.5


def test_a_bar_missing_some_prices_keeps_them_empty(client: Client) -> None:
    add_stock()
    (row,) = add_bars("2330", DAYS[-1:], [10.0])
    row.open = row.high = None
    row.save()

    (bar,) = bars_of(client)["data"]

    assert (bar["open"], bar["high"], bar["low"], bar["close"]) == (None, None, 8.0, 10.0)


def test_a_delisted_stock_serves_bars_up_to_its_last_trade(client: Client) -> None:
    add_stock(delist_date=DAYS[-3])
    add_bars("2330", DAYS[:-4], [5.0] * 6)

    body = bars_of(client)

    assert body["data"][0]["date"] == DAYS[-5].isoformat()
    assert body["meta"]["adjusted_to"] == DAYS[-5].isoformat()
    assert len(body["data"]) == 6


def test_a_stock_without_bars_has_an_empty_page(client: Client) -> None:
    add_stock()
    add_bars("2330", DAYS[-2:], [None, None])

    body = bars_of(client)

    assert body["data"] == []
    assert body["meta"]["first_date"] is None
    assert body["meta"]["anchor_factor"] is None
    assert body["meta"]["next_before"] is None


def test_the_default_page_is_500_bars_and_1000_is_the_most(client: Client) -> None:
    add_stock()
    days = weekdays(date(2022, 1, 3), 1001)
    add_bars("2330", days, [10.0] * len(days))

    default = bars_of(client)
    widest = bars_of(client, limit=1000)

    assert len(default["data"]) == 500
    assert default["meta"]["next_before"] == days[-500].isoformat()
    assert len(widest["data"]) == 1000
    assert widest["meta"]["next_before"] == days[1].isoformat()


@pytest.mark.parametrize("limit", ["0", "1001", "abc", "-1"])
def test_limit_outside_one_to_1000_is_invalid(client: Client, limit: str) -> None:
    add_stock()

    response = client.get(URL, {"limit": limit})

    assert response.status_code == 400
    assert set(envelope_of(response)["error"]["fields"]) == {"limit"}


def test_a_before_that_is_not_a_date_is_invalid(client: Client) -> None:
    add_stock()

    response = client.get(URL, {"before": "2026-13-01"})

    assert response.status_code == 400
    assert set(envelope_of(response)["error"]["fields"]) == {"before"}


def test_unknown_stock_bars_is_not_found(client: Client) -> None:
    response = client.get("/api/stocks/9999/bars")

    assert response.status_code == 404
    assert envelope_of(response)["error"] == {"code": "not_found", "message": "找不到股票 9999。"}


def test_bars_are_read_only(client: Client) -> None:
    add_stock()

    response = client.post(URL)

    assert response.status_code == 405


def test_bars_query_count_and_page_bound(
    client: Client, django_assert_max_num_queries: DjangoAssertNumQueries
) -> None:
    add_stock()
    add_bars("2330", DAYS, [1.0] * 10)

    with django_assert_max_num_queries(4), CaptureQueriesContext(connection) as queries:
        client.get(URL, {"limit": "3", "before": DAYS[-1].isoformat()})

    paged = [query["sql"] for query in queries if "LIMIT 4" in query["sql"]]
    assert len(paged) == 1
    assert f"< '{DAYS[-1].isoformat()}'::date" in paged[0]

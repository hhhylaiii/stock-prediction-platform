import json
from datetime import date
from typing import Any

import pytest
from django.test import Client
from pytest_django import DjangoAssertNumQueries

from apps.api.technical_performance import BACKTEST
from tests.api.conftest import NOV_2, OCT_28, OCT_29, OCT_30, envelope_of
from tests.holding_books import add_closes
from tests.technical_rows import add_fills, add_lists, add_model, add_trade, left

pytestmark = pytest.mark.django_db
OCT_27 = date(2026, 10, 27)


def live(client: Client) -> dict[str, Any]:
    response = client.get("/api/technical/performance")
    assert response.status_code == 200
    data: dict[str, Any] = envelope_of(response)["data"]["live"]
    return data


@pytest.fixture
def two_fills(db: None) -> None:
    add_model(OCT_28)
    for signal, trade in ((OCT_28, OCT_29), (OCT_29, OCT_30), (OCT_30, NOV_2)):
        add_lists(signal, trade)
    add_fills(OCT_28, OCT_29, main=0.98, full=0.97, traded=0.5)
    add_fills(OCT_29, OCT_30, main=1.05, full=1.03, traded=0.2)


def test_nothing_live_yet_is_empty_not_zero(client: Client, db: None) -> None:
    data = live(client)

    assert (data["start"], data["signal_days"], data["target_days"]) == (None, 0, 60)
    assert data["index"] == {"points": [], "return": None, "max_drawdown": None}
    for book in data["books"].values():
        assert book["points"] == []
        assert (book["return"], book["win_rate"], book["avg_net"]) == (None, None, None)
        assert (book["closed"], book["open"], book["stops"]) == (0, 0, 0)


def test_each_book_starts_at_one_on_the_first_signal_day(client: Client, two_fills: None) -> None:
    data = live(client)

    assert (data["start"], data["last_signal"], data["signal_days"]) == (
        "2026-10-28",
        "2026-10-30",
        3,
    )
    main, full = data["books"]["discounted"], data["books"]["full"]
    assert main["points"] == [
        {"date": "2026-10-28", "value": 1.0},
        {"date": "2026-10-29", "value": 0.98},
        {"date": "2026-10-30", "value": 1.05},
    ]
    assert (main["return"], main["max_drawdown"]) == (0.05, -0.02)
    assert [point["value"] for point in full["points"]] == [1.0, 0.97, 1.03]


def test_the_turnover_is_a_245_day_year_over_the_day_before_s_value(
    client: Client, two_fills: None
) -> None:
    books = live(client)["books"]

    assert books["discounted"]["turnover"] == pytest.approx(
        (0.5 / 1.0 + 0.2 / 0.98) / 2 / 2 * 245, abs=1e-6
    )
    assert books["full"]["turnover"] == pytest.approx(
        (0.5 / 1.0 + 0.2 / 0.97) / 2 / 2 * 245, abs=1e-6
    )


def test_a_list_without_a_fill_has_a_start_but_no_return(client: Client, db: None) -> None:
    add_model(OCT_28)
    add_lists(OCT_28, OCT_29)

    book = live(client)["books"]["discounted"]

    assert book["points"] == [{"date": "2026-10-28", "value": 1.0}]
    assert (book["return"], book["max_drawdown"], book["turnover"]) == (None, None, None)


def test_the_index_starts_with_the_books_and_blanks_a_missing_close(
    client: Client, two_fills: None
) -> None:
    add_closes({OCT_27: 10.0, OCT_28: 20000.0, OCT_30: 19000.0})

    index = live(client)["index"]

    assert [point["value"] for point in index["points"]] == [1.0, None, 0.95]
    assert (index["return"], index["max_drawdown"]) == (-0.05, -0.05)


def test_the_index_has_no_return_until_the_last_day_s_close_is_in(
    client: Client, two_fills: None
) -> None:
    add_closes({OCT_28: 20000.0, OCT_29: 20200.0})

    index = live(client)["index"]

    assert [point["value"] for point in index["points"]] == [1.0, 1.01, None]
    assert (index["return"], index["max_drawdown"]) == (None, None)


def test_without_the_first_close_the_whole_index_is_blank(client: Client, two_fills: None) -> None:
    add_closes({OCT_29: 20000.0, OCT_30: 19000.0})

    index = live(client)["index"]

    assert [point["value"] for point in index["points"]] == [None, None, None]
    assert index["return"] is None


def test_the_win_rate_counts_what_each_book_has_left(client: Client, two_fills: None) -> None:
    add_trade(OCT_28, OCT_29, "9901", **left(OCT_30, net_discounted=0.04, net_full=-0.01))
    add_trade(OCT_28, OCT_29, "9902", **left(OCT_30, "stop", net_discounted=-0.06, net_full=-0.07))
    add_trade(
        OCT_28,
        OCT_29,
        "9903",
        spent_full=None,
        **left(OCT_30, "gap", net_discounted=-0.1, net_full=None),
    )
    add_trade(OCT_29, OCT_30, "9904")
    add_trade(OCT_29, OCT_30, "9905", spent_discounted=None)

    books = live(client)["books"]

    def counted(name: str) -> tuple[object, ...]:
        return tuple(books[name][key] for key in ("closed", "open", "win_rate", "stops"))

    assert counted("discounted") == (3, 1, 0.333333, 2)
    assert counted("full") == (2, 2, 0.0, 1)
    assert (books["discounted"]["avg_net"], books["full"]["avg_net"]) == (-0.04, -0.04)


def test_the_backtest_is_the_kept_file_apart_from_the_live_record(
    client: Client, two_fills: None
) -> None:
    data = envelope_of(client.get("/api/technical/performance"))["data"]

    assert set(data) == {"live", "backtest"}
    assert data["backtest"] == json.loads(BACKTEST.read_text(encoding="utf-8"))


def test_the_queries_do_not_grow_with_the_days(
    client: Client, two_fills: None, django_assert_num_queries: DjangoAssertNumQueries
) -> None:
    with django_assert_num_queries(5):
        live(client)

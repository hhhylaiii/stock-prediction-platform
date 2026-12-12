from datetime import date
from decimal import Decimal
from typing import Any

import pytest
from django.test import Client
from pytest_django import DjangoAssertNumQueries

from apps.market.models import (
    DailyChip,
    DailyValuation,
    DispositionEvent,
    DividendEvent,
    FinancialStatement,
    MonthlyRevenue,
    WeeklyHolding,
)
from tests.api.conftest import add_stock, envelope_of

pytestmark = pytest.mark.usefixtures("calendar_in_db")

OCT_1, OCT_2, OCT_5, OCT_30 = (
    date(2026, 10, 1),
    date(2026, 10, 2),
    date(2026, 10, 5),
    date(2026, 10, 30),
)
WINDOW = {"start": "2026-10-01", "end": "2026-10-31"}


@pytest.fixture
def calendar_start() -> date:
    """Start the stored calendar in 2022 so a window can pass 1,000 sessions."""
    return date(2022, 1, 1)


def get(client: Client, kind: str, params: dict[str, str] | None = None) -> Any:
    return client.get(f"/api/stocks/2330/{kind}", params if params is not None else WINDOW)


def body(client: Client, kind: str, params: dict[str, str] | None = None) -> dict[str, Any]:
    response = get(client, kind, params)
    assert response.status_code == 200, response.content
    return envelope_of(response)


def test_chips_keep_shares_and_leave_missing_values_null(client: Client) -> None:
    add_stock()
    DailyChip.objects.create(
        stock_id="2330", date=OCT_1, fi_net=-1_234_000, margin_balance=5_000, fi_holding_pct=72.5
    )
    DailyValuation.objects.create(stock_id="2330", date=OCT_2, pe=21.5, pb=None)
    DailyChip.objects.create(stock_id="2317", date=OCT_1, fi_net=1)

    rows = body(client, "chips")["data"]

    assert [row["date"] for row in rows] == ["2026-10-01", "2026-10-02"]
    assert rows[0]["fi_net"] == -1_234_000
    assert rows[0]["margin_balance"] == 5_000
    assert rows[0]["it_net"] is None
    assert rows[0]["pe"] is None
    assert rows[1]["fi_net"] is None
    assert (rows[1]["pe"], rows[1]["pb"]) == (21.5, None)


def test_chips_outside_the_window_are_left_out(client: Client) -> None:
    add_stock()
    DailyChip.objects.create(stock_id="2330", date=date(2026, 9, 30), fi_net=1)
    DailyChip.objects.create(stock_id="2330", date=OCT_1, fi_net=2)
    DailyChip.objects.create(stock_id="2330", date=date(2026, 11, 2), fi_net=3)

    rows = body(client, "chips")["data"]

    assert [row["fi_net"] for row in rows] == [2]


def test_holders_sum_the_levels_above_400_and_keep_the_top_level(client: Client) -> None:
    add_stock()
    publish = date(2026, 10, 3)
    for level, holders, pct in ((1, 900, 5.0), (11, 50, 3.0), (12, 10, 2.0), (15, 4, 80.0)):
        WeeklyHolding.objects.create(
            stock_id="2330",
            data_date=OCT_2,
            level=level,
            holders=holders,
            shares=1,
            pct=pct,
            publish_date=publish,
        )
    for level in (16, 17):
        WeeklyHolding.objects.create(
            stock_id="2330",
            data_date=OCT_2,
            level=level,
            holders=999,
            shares=1,
            pct=100.0 if level == 17 else 0.0,
            publish_date=publish,
        )

    (week,) = body(client, "holders")["data"]

    assert week == {
        "data_date": "2026-10-02",
        "publish_date": "2026-10-03",
        "above_400_pct": 82.0,
        "above_1000_pct": 80.0,
        "holders": 964,
    }


def test_a_week_without_big_holders_has_null_shares_not_zero(client: Client) -> None:
    add_stock()
    WeeklyHolding.objects.create(
        stock_id="2330",
        data_date=OCT_2,
        level=1,
        holders=10,
        shares=1,
        pct=100.0,
        publish_date=date(2026, 10, 3),
    )

    (week,) = body(client, "holders")["data"]

    assert (week["above_400_pct"], week["above_1000_pct"]) == (None, None)


def test_events_sit_on_their_announcement_and_ex_dates(client: Client) -> None:
    add_stock()
    DividendEvent.objects.create(
        stock_id="2330",
        ex_date=OCT_5,
        cash_dividend=Decimal("4.5"),
        stock_dividend=Decimal("0"),
        announce_date=date(2026, 9, 1),
    )
    MonthlyRevenue.objects.create(
        stock_id="2330", period="2026-09", revenue=1, announce_date=date(2026, 10, 9)
    )
    MonthlyRevenue.objects.create(
        stock_id="2330", period="2026-10", revenue=1, announce_date=date(2026, 11, 10)
    )
    for fin_type in ("consolidated", "individual"):
        FinancialStatement.objects.create(
            stock_id="2330", period="2026-Q3", fin_type=fin_type, announce_date=OCT_30
        )
    DispositionEvent.objects.create(
        stock_id="2330", start_date=OCT_2, type="attention", end_date=OCT_2
    )
    DispositionEvent.objects.create(
        stock_id="2330", start_date=OCT_2, type="disposition", end_date=date(2026, 10, 16)
    )
    DispositionEvent.objects.create(stock_id="2330", start_date=OCT_2, type="full_delivery")

    events = body(client, "events")["data"]

    assert events == [
        {"date": "2026-10-02", "kind": "attention", "end_date": "2026-10-02"},
        {"date": "2026-10-02", "kind": "disposition", "end_date": "2026-10-16"},
        {
            "date": "2026-10-05",
            "kind": "ex_dividend",
            "cash_dividend": 4.5,
            "stock_dividend": 0.0,
            "announce_date": "2026-09-01",
        },
        {"date": "2026-10-09", "kind": "revenue", "period": "2026-09"},
        {"date": "2026-10-30", "kind": "statement", "period": "2026-Q3"},
    ]


def test_a_delisted_stock_serves_what_it_had(client: Client) -> None:
    add_stock(delist_date=date(2026, 10, 15))
    DailyChip.objects.create(stock_id="2330", date=OCT_1, fi_net=7)
    DispositionEvent.objects.create(
        stock_id="2330", start_date=OCT_2, type="attention", end_date=OCT_2
    )

    assert [row["fi_net"] for row in body(client, "chips")["data"]] == [7]
    assert [event["kind"] for event in body(client, "events")["data"]] == ["attention"]
    assert body(client, "holders")["data"] == []


@pytest.mark.parametrize("kind", ["chips", "holders", "events"])
def test_a_window_of_exactly_1000_sessions_is_served_and_one_more_is_refused(
    client: Client, kind: str, calendar_in_db: list[date]
) -> None:
    add_stock()
    last = calendar_in_db[-1]
    widest = {"start": calendar_in_db[-1000].isoformat(), "end": last.isoformat()}
    wider = {"start": calendar_in_db[-1001].isoformat(), "end": last.isoformat()}

    assert get(client, kind, widest).status_code == 200
    response = get(client, kind, wider)

    assert response.status_code == 400
    assert set(envelope_of(response)["error"]["fields"]) == {"start"}


@pytest.mark.parametrize(
    ("params", "fields"),
    [
        ({}, {"start", "end"}),
        ({"start": "2026-10-01"}, {"end"}),
        ({"start": "2026-10-31", "end": "2026-10-01"}, {"end"}),
        ({"start": "2026-13-01", "end": "2026-10-01"}, {"start"}),
    ],
)
def test_a_bad_window_is_invalid(client: Client, params: dict[str, str], fields: set[str]) -> None:
    add_stock()

    response = get(client, "chips", params)

    assert response.status_code == 400
    assert set(envelope_of(response)["error"]["fields"]) == fields


@pytest.mark.parametrize("kind", ["chips", "holders", "events"])
def test_an_unknown_stock_is_not_found_and_writes_are_refused(client: Client, kind: str) -> None:
    assert client.get(f"/api/stocks/9999/{kind}", WINDOW).status_code == 404
    add_stock()
    assert client.post(f"/api/stocks/2330/{kind}").status_code == 405


@pytest.mark.parametrize(("kind", "most"), [("chips", 5), ("holders", 4), ("events", 7)])
def test_query_counts_stay_flat(
    client: Client, kind: str, most: int, django_assert_max_num_queries: DjangoAssertNumQueries
) -> None:
    add_stock()
    for day in (OCT_1, OCT_2, OCT_5):
        DailyChip.objects.create(stock_id="2330", date=day, fi_net=1)
        DispositionEvent.objects.create(stock_id="2330", start_date=day, type="attention")

    with django_assert_max_num_queries(most):
        get(client, kind)

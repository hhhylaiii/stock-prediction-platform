from datetime import date
from decimal import Decimal

import pytest
from django.test import Client

from apps.market.models import IndexDaily
from tests.api.conftest import envelope_of

pytestmark = pytest.mark.usefixtures("calendar_in_db")

WINDOW = {"start": "2026-10-01", "end": "2026-10-31"}


@pytest.fixture
def calendar_start() -> date:
    """Start the stored calendar in 2022 so a window can pass 1,000 sessions."""
    return date(2022, 1, 1)


def test_closes_come_in_date_order_inside_the_window(client: Client) -> None:
    for index_id, day, close in (
        ("TAIEX", date(2026, 10, 2), "23001.5"),
        ("TAIEX", date(2026, 10, 1), "22950.25"),
        ("TAIEX", date(2026, 9, 30), "1"),
        ("TAIEX", date(2026, 11, 2), "2"),
        ("TPEX", date(2026, 10, 1), "260.1"),
    ):
        IndexDaily.objects.create(index_id=index_id, date=day, close=Decimal(close))

    response = client.get("/api/indices/TAIEX/closes", WINDOW)

    assert response.status_code == 200
    body = envelope_of(response)
    assert body["data"] == [
        {"date": "2026-10-01", "close": 22950.25},
        {"date": "2026-10-02", "close": 23001.5},
    ]
    assert body["meta"]["name"] == "加權指數"
    tpex = envelope_of(client.get("/api/indices/TPEX/closes", WINDOW))["data"]
    assert tpex == [{"date": "2026-10-01", "close": 260.1}]


@pytest.mark.parametrize("index_id", ["SOX", "USDTWD", "NOPE"])
def test_only_the_taiwan_indices_can_be_compared(client: Client, index_id: str) -> None:
    assert client.get(f"/api/indices/{index_id}/closes", WINDOW).status_code == 404


def test_a_window_of_more_than_1000_sessions_is_refused(
    client: Client, calendar_in_db: list[date]
) -> None:
    last = calendar_in_db[-1].isoformat()
    widest = {"start": calendar_in_db[-1000].isoformat(), "end": last}
    wider = {"start": calendar_in_db[-1001].isoformat(), "end": last}

    assert client.get("/api/indices/TAIEX/closes", widest).status_code == 200
    response = client.get("/api/indices/TAIEX/closes", wider)

    assert response.status_code == 400
    assert set(envelope_of(response)["error"]["fields"]) == {"start"}


def test_a_bad_window_is_invalid_and_writes_are_refused(client: Client) -> None:
    response = client.get("/api/indices/TAIEX/closes", {"start": "2026-10-31", "end": "2026-10-01"})

    assert response.status_code == 400
    assert set(envelope_of(response)["error"]["fields"]) == {"end"}
    assert client.post("/api/indices/TAIEX/closes").status_code == 405

from datetime import timedelta
from typing import Any

import pytest
import time_machine
from django.test import Client

from apps.api import technical_state
from apps.etl.models import DataQualityLog
from apps.research import markers
from apps.research import tasks as research_tasks
from apps.research.price_gate import MOSTLY_MISSING, PRICE_JOBS
from apps.research.technical import tasks
from tests.api.conftest import NOV_2, OCT_28, OCT_29, OCT_30, envelope_of, taipei
from tests.technical_rows import add_lists, add_model

pytestmark = pytest.mark.usefixtures("calendar_in_db")

MORNING = taipei(2026, 11, 2, 7)
AFTER = taipei(2026, 11, 2, 9, 30)
LIST, WHOLE = technical_state.LIST_CHECK, technical_state.MORNING_CHECK
INFO, WARNING = DataQualityLog.Severity.INFO, DataQualityLog.Severity.WARNING


def note(check: str, severity: str, **detail: object) -> None:
    DataQualityLog.objects.create(date=OCT_30, check_name=check, severity=severity, detail=detail)


def signals(client: Client, **query: str) -> dict[str, Any]:
    response = client.get("/api/technical/signals", query)
    assert response.status_code == 200
    data: dict[str, Any] = envelope_of(response)["data"]
    return data


def told(data: dict[str, Any]) -> tuple[object, ...]:
    return tuple(data[name] for name in ("state", "reason", "failed_on", "signal_date"))


@pytest.fixture
def live(db: None) -> None:
    """A model in use since the 28th, whose last list is the 29th's."""
    add_model(OCT_28)
    add_lists(OCT_29, OCT_30)


def test_the_codes_are_the_research_layer_s_own() -> None:
    known = {code for _, code in tasks.CODES}

    assert technical_state.LIST_CHECK == tasks.LIST_CHECK
    assert technical_state.STARTED == markers.STARTED
    assert technical_state.MORNING_CHECK == research_tasks.MORNING_CHECK
    assert known - {tasks.REFUSED} <= technical_state.FAILURES
    assert {tasks.CONCURRENT, tasks.LATE, tasks.NOT_QUEUED} <= technical_state.FAILURES
    jobs = [f"{source}.{dataset}" for source, dataset in PRICE_JOBS]
    assert [*jobs, MOSTLY_MISSING] == list(technical_state.WAITED_FOR)


@time_machine.travel(AFTER, tick=False)
def test_no_model_has_not_started(client: Client) -> None:
    data = signals(client)

    assert told(data) == ("not_started", None, None, None)
    assert (data["expected_date"], data["starts_on"]) == ("2026-10-30", None)
    assert (data["candidates"], data["holdings"], data["full_only"]) == ([], [], [])


@time_machine.travel(AFTER, tick=False)
def test_a_model_from_a_later_day_has_not_started_and_names_the_day(client: Client) -> None:
    add_model(NOV_2)

    data = signals(client)

    assert told(data) == ("not_started", None, None, None)
    assert data["starts_on"] == "2026-11-02"


@time_machine.travel(AFTER, tick=False)
def test_a_day_without_a_list_is_missing_and_shows_no_other(client: Client, live: None) -> None:
    data = signals(client, date="2026-10-28")

    assert told(data) == ("missing", None, None, None)
    assert data["model"] is None


@time_machine.travel(AFTER, tick=False)
def test_an_asked_day_with_a_list_is_that_day_s_whatever_ran_since(
    client: Client, live: None
) -> None:
    note(LIST, WARNING, reason="timeout", failed="2026-10-30")

    assert told(signals(client, date="2026-10-29")) == ("ok", None, None, "2026-10-29")


@time_machine.travel(AFTER, tick=False)
def test_the_expected_list_is_ok_even_beside_a_failed_row(client: Client, live: None) -> None:
    add_lists(OCT_30, NOV_2, backfilled=True)
    note(LIST, WARNING, reason="timeout", failed="2026-10-30")

    data = signals(client)

    assert told(data) == ("ok", None, None, "2026-10-30")
    assert data["trade_date"] == "2026-11-02"
    assert data["backfilled"] is True
    assert (data["pool_count"], data["scored_count"]) == (500, 480)
    assert data["rule_version"] == "prereg-2026-12-22"
    assert data["model"] == {"trained_to": "2026-09-15", "first_signal": "2026-10-28"}


@time_machine.travel(AFTER, tick=False)
@pytest.mark.parametrize("pool", [0, 570])
def test_a_day_without_scores_is_empty_and_tells_the_pool(
    client: Client, live: None, pool: int
) -> None:
    add_lists(OCT_30, NOV_2, pool=pool, scored=0)

    data = signals(client)

    assert told(data) == ("empty", None, None, "2026-10-30")
    assert data["pool_count"] == pool


@pytest.mark.parametrize("extra", [{}, {"alerted": True}])
@pytest.mark.parametrize(
    ("minutes", "state", "reason"),
    [(-1, "running", "started"), (1, "failed", "interrupted")],
)
def test_a_started_run_is_interrupted_once_its_time_is_over(
    client: Client, live: None, minutes: int, state: str, reason: str, extra: dict[str, object]
) -> None:
    note(LIST, WARNING, reason="started", ends_by=MORNING.isoformat(), **extra)

    with time_machine.travel(MORNING + timedelta(minutes=minutes), tick=False):
        assert told(signals(client)) == (state, reason, None, "2026-10-29")


@time_machine.travel(MORNING, tick=False)
@pytest.mark.parametrize("ends", [None, "soon", "2026-13-40T00:00:00+08:00", "2026-11-02T08:00:00"])
def test_an_end_that_cannot_be_read_counts_as_over(
    client: Client, live: None, ends: object
) -> None:
    note(LIST, WARNING, reason="started", ends_by=ends)

    assert told(signals(client))[:2] == ("failed", "interrupted")


@time_machine.travel(MORNING, tick=False)
@pytest.mark.parametrize("code", sorted(technical_state.FAILURES))
def test_each_failure_keeps_its_code_and_the_day_it_stuck_on(
    client: Client, live: None, code: str
) -> None:
    note(LIST, WARNING, reason=code, failed="2026-10-28", error="secret path /srv/x")

    response = client.get("/api/technical/signals")

    assert told(envelope_of(response)["data"]) == ("failed", code, "2026-10-28", "2026-10-29")
    assert "secret path" not in response.content.decode()


@time_machine.travel(MORNING, tick=False)
def test_an_unknown_code_is_an_error_and_a_broken_day_is_left_out(
    client: Client, live: None
) -> None:
    note(LIST, WARNING, reason="brand_new", failed="2026-02-31")

    assert told(signals(client)) == ("failed", "error", None, "2026-10-29")


@time_machine.travel(MORNING, tick=False)
def test_a_finished_run_without_its_list_is_stale_with_a_reason(client: Client, live: None) -> None:
    note(LIST, INFO, listed=["2026-10-30"])
    note(WHOLE, WARNING, failed="predict")

    assert told(signals(client)) == ("stale", "list_missing", None, "2026-10-29")


@time_machine.travel(MORNING, tick=False)
@pytest.mark.parametrize(
    ("detail", "step"),
    [({"failed": "predict", "error": "secret"}, "predict"), ({"reason": "started"}, None)],
)
def test_a_morning_that_stopped_is_a_failure_of_its_own(
    client: Client, live: None, detail: dict[str, object], step: str | None
) -> None:
    note(WHOLE, WARNING, **detail)

    data = signals(client)

    assert told(data) == ("failed", "morning", None, "2026-10-29")
    assert data["failed_step"] == step


@time_machine.travel(MORNING, tick=False)
def test_a_morning_only_short_of_the_us_close_is_still_running(client: Client, live: None) -> None:
    note(WHOLE, WARNING, us_close={"missing": ["SOX"]})

    assert told(signals(client))[:2] == ("running", None)


@pytest.mark.parametrize(
    ("minutes", "state"),
    [(-1, "running"), (0, "stale")],
)
def test_without_any_row_the_list_is_stale_from_the_latest_end(
    client: Client, live: None, minutes: int, state: str
) -> None:
    with time_machine.travel(taipei(2026, 11, 2, 8, 55) + timedelta(minutes=minutes), tick=False):
        assert told(signals(client)) == (state, None, None, "2026-10-29")


@pytest.mark.parametrize("now", [taipei(2026, 10, 31, 12), taipei(2026, 11, 1, 12), AFTER])
def test_the_expected_day_is_the_last_session_before_today(
    client: Client, live: None, now: Any
) -> None:
    with time_machine.travel(now, tick=False):
        assert signals(client)["expected_date"] == "2026-10-30"


@time_machine.travel(taipei(2026, 10, 30, 20), tick=False)
def test_the_evening_still_expects_the_morning_s_list(client: Client, live: None) -> None:
    data = signals(client)

    assert (data["expected_date"], data["state"]) == ("2026-10-29", "ok")


@time_machine.travel(AFTER, tick=False)
def test_a_date_that_is_none_is_refused(client: Client, live: None) -> None:
    assert client.get("/api/technical/signals", {"date": "nope"}).status_code == 400


@time_machine.travel(taipei(2026, 12, 23, 9), tick=False)
def test_a_calendar_that_ended_is_an_error_not_a_state(client: Client, live: None) -> None:
    response = client.get("/api/technical/signals")

    assert response.status_code == 503
    assert envelope_of(response)["success"] is False


@time_machine.travel(MORNING, tick=False)
def test_a_day_waiting_for_prices_names_only_the_known_ones(client: Client, live: None) -> None:
    said = ["tpex.dividend_event", "secret path /srv/x", 7, "tpex.daily_price"]
    note(LIST, WARNING, reason="prices_incomplete", failed="2026-10-28", missing=said)

    data = signals(client)

    assert told(data) == ("failed", "prices_incomplete", "2026-10-28", "2026-10-29")
    assert data["missing"] == ["tpex.daily_price", "tpex.dividend_event"]


@time_machine.travel(MORNING, tick=False)
@pytest.mark.parametrize("said", [None, "tpex.daily_price", {"tpex.daily_price": 1}])
def test_a_missing_that_is_no_list_names_nothing(client: Client, live: None, said: object) -> None:
    note(LIST, WARNING, reason="prices_incomplete", failed="2026-10-28", missing=said)

    assert signals(client)["missing"] == []


@time_machine.travel(MORNING, tick=False)
@pytest.mark.parametrize("reason", [None, 7, ["late"], {"late": 1}])
def test_a_reason_that_is_no_text_is_an_unknown_failure(
    client: Client, live: None, reason: object
) -> None:
    note(LIST, WARNING, reason=reason)

    assert told(signals(client))[:2] == ("failed", "error")

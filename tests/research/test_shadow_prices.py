from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from typing import Any

import pytest

from apps.etl.models import DataQualityLog, EtlRun
from apps.etl.quality import MISSING
from apps.research import shadow
from apps.research.candidate_scores import Scored
from apps.research.models import BookPhase, HoldingBookAction, HoldingBookDay
from apps.research.price_gate import MOSTLY_MISSING, PRICE_JOBS
from apps.research.shadow import record_books
from tests.research.test_shadow import (
    CANDIDATE_BOOKS,
    at,
    clock,
    days,
    market,
    mornings,
    scored_against_c0,
    written,
)

pytestmark = pytest.mark.django_db
FIXTURES = (clock, days, market)
CLOCKED = {"recorded_at", "backfilled"}


def lost(day: date, source: str, dataset: str) -> Callable[[], None]:
    """Fails one job's run of the day; the returned call lands it."""
    runs = EtlRun.objects.filter(source=source, dataset=dataset, start_date=day)
    assert runs.update(status="failed") == 1

    def land() -> None:
        runs.update(status="success")

    return land


def thin(day: date, table: str) -> Callable[[], None]:
    """The quality check of a day that found most of a table's stocks missing."""
    row = DataQualityLog.objects.create(
        date=day, check_name=MISSING, severity="error", detail={"table": table}
    )

    def land() -> None:
        row.delete()

    return land


def content(book: str) -> list[dict[str, Any]]:
    """The book's rows without what only tells when they were written."""
    keys = ("signal_date", "phase")
    found = [
        *HoldingBookDay.objects.filter(book=book).order_by(*keys).values(),
        *HoldingBookAction.objects.filter(book=book).order_by(*keys, "stock_id").values(),
    ]
    return [{k: v for k, v in row.items() if k not in CLOCKED} for row in found]


def cleared() -> None:
    HoldingBookAction.objects.all().delete()
    HoldingBookDay.objects.all().delete()


def signals(book: str, phase: str) -> list[date]:
    rows = HoldingBookDay.objects.filter(book=book, phase=phase)
    return sorted(rows.values_list("signal_date", flat=True))


@pytest.mark.parametrize(
    ("lose", "missing"),
    [
        *((lambda day, job=job: lost(day, *job), [".".join(job)]) for job in PRICE_JOBS),
        (lambda day: thin(day, "daily_price"), [MOSTLY_MISSING]),
    ],
)
def test_a_missed_fill_waits_for_its_own_prices_then_goes_on_as_if_never_missed(
    market: list[date],
    clock: dict[str, datetime],
    lose: Callable[[date], Callable[[], None]],
    missing: list[str],
) -> None:
    mornings(market[:7], clock)
    on_time = content("T")
    cleared()
    mornings(market[:2], clock)
    before = written("T")
    land = lose(market[3])

    stopped = mornings(market[4:6], clock)

    assert [outcome.severity for outcome in stopped] == ["warning", "warning"]
    for outcome in stopped:
        assert outcome.detail["books"]["T"]["waiting"] == market[2].isoformat()
        assert outcome.detail["notes"] == [
            {
                "book": "T",
                "role": "main",
                "signal_date": market[2].isoformat(),
                "prices_incomplete": {"trade_date": market[3].isoformat(), "missing": missing},
            }
        ]
    assert signals("T", BookPhase.FILL) == market[:2]
    assert signals("T", BookPhase.LIST) == market[:3]
    assert [row for row in written("T") if row in before] == before

    land()
    resumed = mornings(market[6:7], clock)[0]

    assert resumed.severity == "info"
    assert content("T") == on_time


def test_a_missed_fill_does_not_wait_for_data_the_book_never_reads(
    market: list[date], clock: dict[str, datetime]
) -> None:
    mornings(market[:2], clock)
    thin(market[3], "daily_chip")

    outcome = mornings(market[4:5], clock)[0]

    assert outcome.severity == "info"
    assert signals("T", BookPhase.FILL) == market[:4]


def test_a_fill_on_its_own_morning_never_asks_for_the_prices_again(
    market: list[date], clock: dict[str, datetime], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate of the morning answers for its session, so an unmissed book reads as before."""
    mornings(market[:6], clock)
    plain = written("T")
    cleared()
    EtlRun.objects.all().delete()
    monkeypatch.setattr(shadow, "missing_prices", lambda day: pytest.fail(f"asked for {day}"))

    outcomes = mornings(market[:6], clock)

    assert {outcome.severity for outcome in outcomes} == {"info"}
    assert written("T") == plain


def test_a_candidate_book_waits_on_the_same_day_as_c0(
    market: list[date], clock: dict[str, datetime], monkeypatch: pytest.MonkeyPatch
) -> None:
    scored_against_c0("C1")
    monkeypatch.setattr(shadow, "score_candidate", lambda *args: Scored())
    lost(market[3], "tpex", "daily_price")
    clock["at"] = at(market[5] + timedelta(days=1), time(6, 30))

    outcome = record_books(market[5], CANDIDATE_BOOKS)

    waits = {"trade_date": market[3].isoformat(), "missing": ["tpex.daily_price"]}
    assert outcome.detail["notes"] == [
        {
            "book": book,
            "role": role,
            "signal_date": market[2].isoformat(),
            "prices_incomplete": waits,
        }
        for book, role in (("T", "main"), ("T-C1", "candidate"))
    ]
    assert signals("T", BookPhase.FILL) == market[:2]
    assert signals("T-C1", BookPhase.FILL) == []

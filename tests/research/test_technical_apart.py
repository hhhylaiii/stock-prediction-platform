from collections.abc import Callable
from typing import Any

import pytest
from celery.exceptions import SoftTimeLimitExceeded

from apps.etl.models import DataQualityLog, EtlRun
from apps.market.calendar import TradingDays
from apps.market.models import IndexDaily
from apps.research import shadow, tasks
from apps.research.lock import ResearchBusyError
from apps.research.models import (
    HoldingBookAction,
    HoldingBookDay,
    LabelDaily,
    Prediction,
    TechnicalBookDay,
)
from apps.research.technical import daily
from apps.research.technical import tasks as technical
from tests.research.technical_history import DAYS, STOCKS
from tests.research.test_technical_daily import FIRST, Severity, at, frozen, marker, scheduled, sent

pytestmark = pytest.mark.django_db
FIXTURES = (at, frozen, scheduled, sent)
ROWS = range(FIRST, FIRST + 4)
BROKEN = FIRST + 1


@pytest.fixture
def platform(frozen: TradingDays, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The H70/N30 book from the technical list's first day; the days a retrain is asked for."""
    book = shadow.Spec(shadow.RULE, DAYS[FIRST])
    monkeypatch.setattr(shadow, "BOOKS", {"H70N30-C0": book})
    LabelDaily.objects.bulk_create(
        LabelDaily(stock_id=stock, date=DAYS[row], horizon=5, untradable_t1=False)
        for row in ROWS
        for stock in STOCKS
    )
    IndexDaily.objects.bulk_create(
        IndexDaily(index_id="TAIEX_TR", date=DAYS[row], close=100 + row) for row in ROWS
    )
    asked: list[str] = []
    monkeypatch.setattr(tasks, "_retrain_after", lambda day: asked.append(day.isoformat()))
    monkeypatch.setattr(tasks, "unfollowed", lambda: [])
    monkeypatch.setattr(technical.technical_fit, "apply_async", lambda *args, **kwargs: None)
    return asked


def kept() -> list[list[Any]]:
    return [
        [*Prediction.objects.order_by("run_id", "date", "stock_id", "horizon").values()],
        [*HoldingBookDay.objects.order_by("signal_date", "phase").values()],
        [*HoldingBookAction.objects.order_by("signal_date", "phase", "stock_id").values()],
    ]


def shadow_alone(at: Callable[..., None]) -> list[list[Any]]:
    """What the mornings store when no technical task follows them; the book is then cleared."""
    for row in ROWS:
        at(row)
        tasks.STEPS["shadow"](DAYS[row])
    rows = kept()
    for model in (HoldingBookAction, HoldingBookDay):
        model.objects.all().delete()
    DataQualityLog.objects.all().delete()
    return rows


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (RuntimeError("broken"), "error"),
        (SoftTimeLimitExceeded(), "timeout"),
        (ResearchBusyError("held"), "lock_busy"),
        (None, None),
    ],
    ids=["raises", "times out", "lock is busy", "no prediction"],
)
def test_the_predictions_and_the_h70_book_are_the_same_whatever_the_list_does(
    error: Exception | None,
    reason: str | None,
    platform: list[str],
    at: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if error is None:
        Prediction.objects.filter(date=DAYS[BROKEN]).delete()
    alone = shadow_alone(at)
    written = daily.write_list

    def broken(*args: Any) -> bool:
        done = written(*args)
        if error is not None and args[2].signal == DAYS[BROKEN]:
            raise error
        return done

    monkeypatch.setattr(daily, "write_list", broken)
    for row in ROWS:
        at(row)
        day = DAYS[row].isoformat()
        done = tasks.step.apply(args=([], "shadow", tasks.MORNING_CHECK, day)).get()
        tasks.finish(done, tasks.MORNING_CHECK, day, {})
        assert marker(row, tasks.MORNING_CHECK).severity == Severity.INFO

    assert kept() == alone
    assert len(alone[1]) == 2 * len(ROWS) - 1
    assert platform == [DAYS[row].isoformat() for row in ROWS]
    if error is None:
        lists = TechnicalBookDay.objects.filter(signal_date=DAYS[BROKEN], phase="list")
        assert {row.status for row in lists} == {"no_prediction"}
    else:
        assert marker(BROKEN).detail["reason"] == reason
        assert not TechnicalBookDay.objects.filter(signal_date__gte=DAYS[BROKEN]).exists()


def test_a_waiting_h70_book_holds_back_neither_the_morning_nor_the_retrain(
    platform: list[str], at: Callable[..., None]
) -> None:
    """The second morning is missed and its session never lands; the third finishes all the same."""
    at(FIRST)
    tasks.STEPS["shadow"](DAYS[FIRST])
    predictions = kept()[0]
    EtlRun.objects.filter(dataset="daily_price").update(end_date=DAYS[FIRST])
    at(FIRST + 2)
    day = DAYS[FIRST + 2].isoformat()

    done = tasks.step.apply(args=([], "shadow", tasks.MORNING_CHECK, day)).get()
    tasks.finish(done, tasks.MORNING_CHECK, day, {})

    shadowed = marker(FIRST + 2, shadow.SHADOW_CHECK)
    assert shadowed.severity == Severity.WARNING
    assert shadowed.detail["books"]["H70N30-C0"]["waiting"] == DAYS[FIRST].isoformat()
    assert marker(FIRST + 2, tasks.MORNING_CHECK).severity == Severity.INFO
    assert kept()[0] == predictions
    assert platform == [day]

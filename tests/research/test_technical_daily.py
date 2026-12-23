from collections.abc import Callable
from datetime import date, datetime, time
from io import StringIO
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from celery.exceptions import SoftTimeLimitExceeded
from django.core.management import call_command
from django.core.management.base import CommandError
from django.db.models import F, QuerySet
from django.test import override_settings

from apps.etl.models import DataQualityLog, EtlRun
from apps.etl.quality import MISSING
from apps.market.calendar import TradingDays
from apps.market.models import DailyPrice
from apps.research import markers, tasks
from apps.research.models import (
    TechnicalBookDay,
    TechnicalModel,
    TechnicalSignal,
    TechnicalTrade,
)
from apps.research.technical import daily, training
from apps.research.technical import tasks as technical
from apps.research.technical.model import ModelError
from apps.research.technical.store import model_on
from tests.research.technical_history import DAYS, STOCKS, predict, save_history
from tests.research.test_tasks import Severity, holds_lock, sent

pytestmark = pytest.mark.django_db
FIXTURES = (sent,)
TAIPEI = ZoneInfo("Asia/Taipei")
FROZEN, FIRST = 880, 881
Sent = list[tuple[date, str, str]]


@pytest.fixture(autouse=True)
def scheduled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: Any) -> None:
    settings.MODEL_DIR = tmp_path
    settings.RESEARCH_SCHEDULE_ENABLED = True
    monkeypatch.setattr(training, "HISTORY_START", DAYS[0])
    monkeypatch.setattr(technical, "free_percent", lambda: 80.0)


@pytest.fixture
def at(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Sets the clock to a time of day on the session that follows the given row."""

    def _set(row: int, hour: time = time(6, 5), day: date | None = None) -> None:
        moment = datetime.combine(day or DAYS[row + 1], hour, tzinfo=TAIPEI)
        monkeypatch.setattr("django.utils.timezone.localtime", lambda value=None: value or moment)
        monkeypatch.setattr("django.utils.timezone.now", lambda: moment)

    return _set


@pytest.fixture
def frozen() -> TradingDays:
    """A year and a half of days, a model fit on them and ten days of platform scores."""
    calendar = save_history()
    rng = np.random.default_rng(9)
    for row in range(FROZEN, len(DAYS)):
        predict(DAYS[row], dict(zip(STOCKS, rng.random(len(STOCKS)).tolist(), strict=True)))
    training.fit_through(DAYS[FROZEN], calendar)
    return calendar


def run(row: int) -> Any:
    return technical.technical.apply(args=(DAYS[row].isoformat(),)).get()


def fit(row: int) -> Any:
    return technical.technical_fit.apply(args=(DAYS[row].isoformat(),)).get()


def marker(row: int, check: str = technical.LIST_CHECK) -> DataQualityLog:
    return DataQualityLog.objects.get(date=DAYS[row], check_name=check)


def table(found: QuerySet[Any]) -> list[dict[str, Any]]:
    left = {"id", "recorded_at", "backfilled"}
    return [{key: row[key] for key in row if key not in left} for row in found.values()]


def stored() -> list[list[dict[str, Any]]]:
    return [
        table(TechnicalBookDay.objects.order_by("book", "signal_date", "phase")),
        table(TechnicalSignal.objects.order_by("date", "stock_id")),
        table(TechnicalTrade.objects.order_by("signal_date", "stock_id")),
    ]


def test_each_morning_lists_the_day_and_fills_the_one_before(
    frozen: TradingDays, at: Callable[..., None], sent: Sent
) -> None:
    for row in range(FIRST, FIRST + 7):
        at(row)
        assert run(row) == "done"

    days = TechnicalBookDay.objects.filter(book="tech-full")
    lists, fills = days.filter(phase="list"), days.filter(phase="fill")
    assert [d.signal_date for d in lists.order_by("signal_date")] == DAYS[FIRST : FIRST + 7]
    assert [d.trade_date for d in fills.order_by("signal_date")] == DAYS[FIRST + 1 : FIRST + 7]
    assert {d.backfilled for d in days} == {False}
    assert TechnicalTrade.objects.exclude(exit_date=None).exists()
    detail = marker(FIRST + 1).detail
    assert marker(FIRST + 1).severity == Severity.INFO
    assert (detail["listed"], detail["filled"], detail["backfilled"]) == (
        [DAYS[FIRST + 1].isoformat()],
        [DAYS[FIRST].isoformat()],
        False,
    )
    assert detail["notes"][0]["scored"] == detail["notes"][0]["pool"] > 0
    assert detail["free_percent"] == {"before": 80.0, "after": 80.0}
    assert detail["seconds"] >= 0 < detail["peak_mb"]
    assert "reason" not in detail
    assert sent == []

    before = stored()
    assert run(FIRST + 6) == "done"
    assert stored() == before


def test_missed_days_are_caught_up_as_the_mornings_would_have_written_them(
    frozen: TradingDays, at: Callable[..., None]
) -> None:
    for row in range(FIRST, FIRST + 6):
        at(row)
        run(row)
    whole = stored()
    for model in (TechnicalTrade, TechnicalBookDay, TechnicalSignal):
        model.objects.all().delete()
    DataQualityLog.objects.all().delete()

    at(FIRST)
    run(FIRST)
    at(FIRST + 5)
    assert run(FIRST + 5) == "done"

    assert stored() == whole
    late = TechnicalBookDay.objects.filter(phase="list", backfilled=True, book="tech-full")
    assert [d.signal_date for d in late.order_by("signal_date")] == DAYS[FIRST + 1 : FIRST + 5]
    fills = TechnicalBookDay.objects.filter(phase="fill", backfilled=True, book="tech-full")
    assert [d.trade_date for d in fills.order_by("signal_date")] == DAYS[FIRST + 1 : FIRST + 5]
    assert marker(FIRST + 3).detail["backfilled"] is True
    assert marker(FIRST + 3).severity == Severity.INFO
    assert marker(FIRST + 3).detail["seconds"] >= 0
    last = marker(FIRST + 5).detail
    assert last["backfilled"] is False
    assert last["listed"] == [day.isoformat() for day in DAYS[FIRST + 1 : FIRST + 6]]


def test_nothing_happens_before_the_first_model_s_first_day(at: Callable[..., None]) -> None:
    calendar = save_history()
    at(FIRST)
    assert run(FIRST) == "not started"
    training.fit_through(DAYS[FROZEN], calendar)
    assert run(FROZEN) == "not started"
    with override_settings(RESEARCH_SCHEDULE_ENABLED=False):
        assert run(FIRST) == fit(FIRST) == "disabled"
    assert not DataQualityLog.objects.exists()


@pytest.mark.parametrize(
    ("error", "code"),
    [(SoftTimeLimitExceeded(), "timeout"), (RuntimeError("no such row"), "error")],
)
def test_a_day_stopped_half_way_leaves_no_row_and_is_caught_up_the_next_morning(
    error: Exception,
    code: str,
    frozen: TradingDays,
    at: Callable[..., None],
    sent: Sent,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    at(FIRST)
    run(FIRST)
    before = stored()
    written = daily.write_list

    def broken(*args: Any) -> bool:
        written(*args)
        raise error

    monkeypatch.setattr(daily, "write_list", broken)
    at(FIRST + 1)
    assert run(FIRST + 1) == code

    assert stored() == before
    row = marker(FIRST + 1)
    assert row.severity == Severity.WARNING
    assert (row.detail["reason"], row.detail["failed"]) == (code, DAYS[FIRST + 1].isoformat())
    assert "missing" not in row.detail
    assert row.detail["listed"] == []
    assert sent == [(DAYS[FIRST + 1], technical.LIST_CHECK, Severity.WARNING)]
    assert not holds_lock()

    monkeypatch.setattr(daily, "write_list", written)
    at(FIRST + 2)
    assert run(FIRST + 2) == "done"
    assert marker(FIRST + 1).severity == Severity.INFO
    assert marker(FIRST + 1).detail["backfilled"] is True
    assert TechnicalBookDay.objects.get(
        signal_date=DAYS[FIRST + 1], phase="list", book="tech-full"
    ).backfilled


def test_the_days_done_before_a_stuck_one_are_kept(
    frozen: TradingDays, at: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    scored = daily.day_signals

    def broken(signal: date, *args: Any) -> Any:
        if signal == DAYS[FIRST + 2]:
            raise ValueError("stuck")
        return scored(signal, *args)

    monkeypatch.setattr(daily, "day_signals", broken)
    at(FIRST + 3)

    assert run(FIRST + 3) == "error"

    listed = TechnicalBookDay.objects.filter(phase="list", book="tech-full")
    assert {row.signal_date for row in listed} == {DAYS[FIRST], DAYS[FIRST + 1]}
    detail = marker(FIRST + 3).detail
    assert detail["failed"] == DAYS[FIRST + 2].isoformat()
    assert detail["listed"] == [DAYS[FIRST].isoformat(), DAYS[FIRST + 1].isoformat()]


def gone(row: int, source: str, dataset: str) -> Callable[[], None]:
    """Takes one run's day away; the returned call lands it again."""
    EtlRun.objects.filter(source=source, dataset=dataset).update(end_date=DAYS[row - 1])
    later = EtlRun.objects.create(
        source=source,
        dataset=dataset,
        start_date=DAYS[row + 1],
        end_date=DAYS[-1],
        status="success",
    )

    def again() -> None:
        EtlRun.objects.filter(pk=later.pk).update(start_date=DAYS[row])

    return again


def checked(row: int, table: str) -> Callable[[], None]:
    """The quality check of a day that found most of a table's stocks missing."""
    markers.record(DAYS[row], MISSING, Severity.ERROR, {"table": table}, alert=False)
    return lambda: markers.record(DAYS[row], MISSING, Severity.INFO, {"table": table})


@pytest.mark.parametrize(
    ("lose", "missing"),
    [
        (lambda row: gone(row, "tpex", "daily_price"), ["tpex.daily_price"]),
        (lambda row: gone(row, "twse", "daily_price"), ["twse.daily_price"]),
        (lambda row: gone(row, "tpex", "dividend_event"), ["tpex.dividend_event"]),
        (lambda row: gone(row, "twse", "dividend_event"), ["twse.dividend_event"]),
        (lambda row: checked(row, "daily_price"), ["missing_values.daily_price"]),
    ],
)
def test_a_missed_day_waits_until_its_own_prices_are_complete(
    lose: Callable[[int], Callable[[], None]],
    missing: list[str],
    frozen: TradingDays,
    at: Callable[..., None],
) -> None:
    """One market's bars can be missing on a day the later morning's gate never looks at."""
    at(FIRST)
    run(FIRST)
    before = stored()
    land_again = lose(FIRST + 1)
    at(FIRST + 2)

    assert run(FIRST + 2) == "prices_incomplete"

    assert stored() == before
    detail = marker(FIRST + 2).detail
    assert (detail["failed"], detail["missing"]) == (DAYS[FIRST + 1].isoformat(), missing)
    land_again()
    assert run(FIRST + 2) == "done"
    assert stored() != before


def test_a_missed_day_does_not_wait_for_data_the_books_never_read(
    frozen: TradingDays, at: Callable[..., None]
) -> None:
    at(FIRST)
    run(FIRST)
    checked(FIRST + 1, "daily_chip")
    at(FIRST + 2)
    assert run(FIRST + 2) == "done"


def test_a_day_run_again_after_a_rewrite_keeps_every_row_as_first_recorded(
    frozen: TradingDays, at: Callable[..., None]
) -> None:
    for row in range(FIRST, FIRST + 4):
        at(row)
        run(row)

    def whole() -> list[list[dict[str, Any]]]:
        models = (TechnicalBookDay, TechnicalSignal, TechnicalTrade)
        return [[*model.objects.order_by("pk").values()] for model in models]

    before = whole()
    DailyPrice.objects.filter(date__lte=DAYS[FIRST + 2]).update(adj_factor=F("adj_factor") * 0.9)
    at(FIRST + 3, time(7, 30))
    assert run(FIRST + 3) == "done"
    assert list(daily.advance(DAYS[FIRST + 3], frozen)) == []
    DataQualityLog.objects.all().delete()
    assert run(FIRST + 3) == "done"

    assert whole() == before


@pytest.mark.parametrize("stopped", ["started", "timeout", None])
def test_a_run_stopped_after_its_day_was_written_is_turned_to_done(
    stopped: str | None, frozen: TradingDays, at: Callable[..., None], sent: Sent
) -> None:
    """None is a day caught up by a run that was killed before the day had any row."""
    for row in (FIRST, FIRST + 1):
        at(row)
        run(row)
    whole = marker(FIRST + 1).detail
    left = {"reason": stopped}
    DataQualityLog.objects.filter(date=DAYS[FIRST + 1]).delete()
    if stopped is not None:
        markers.record(DAYS[FIRST + 1], technical.LIST_CHECK, Severity.WARNING, left, alert=False)

    at(FIRST + 2)
    run(FIRST + 2)

    settled = marker(FIRST + 1)
    assert settled.severity == Severity.INFO
    keys = ("listed", "filled", "backfilled", "notes")
    assert {key: settled.detail[key] for key in keys} == {key: whole[key] for key in keys}
    alert = (DAYS[FIRST + 1], technical.LIST_CHECK, Severity.WARNING)
    assert sent == ([alert] if stopped == "started" else [])


def test_a_missing_or_changed_model_file_stops_the_list(
    frozen: TradingDays, at: Callable[..., None], tmp_path: Path
) -> None:
    path = tmp_path / TechnicalModel.objects.get().path
    data = path.read_bytes()
    at(FIRST)

    path.write_bytes(data + b"\n")
    assert run(FIRST) == marker(FIRST).detail["reason"] == "model_changed"
    path.unlink()
    assert run(FIRST) == marker(FIRST).detail["reason"] == "model_missing"
    path.write_bytes(data)
    assert run(FIRST) == "done"


def test_the_list_never_starts_beside_another_run_or_too_late(
    frozen: TradingDays, at: Callable[..., None], monkeypatch: pytest.MonkeyPatch, sent: Sent
) -> None:
    at(FIRST, time(8, 45))
    assert run(FIRST) == marker(FIRST).detail["reason"] == "late"
    monkeypatch.setattr(technical, "worker_processes", lambda task: 2)
    assert run(FIRST) == marker(FIRST).detail["reason"] == "concurrent"
    monkeypatch.setattr(technical, "worker_processes", lambda task: 1)
    assert run(FIRST) == "late"
    assert marker(FIRST).detail["reason"] == "concurrent"
    assert [severity for *_, severity in sent] == [Severity.WARNING] * 2
    assert not TechnicalBookDay.objects.exists()


def test_a_busy_lock_gives_way_at_once(
    frozen: TradingDays, at: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    def busy(job: str) -> Any:
        raise technical.ResearchBusyError("held")

    monkeypatch.setattr(technical, "research_lock", busy)
    at(FIRST)
    assert run(FIRST) == marker(FIRST).detail["reason"] == "lock_busy"
    assert marker(FIRST).detail["failed"] == DAYS[FIRST].isoformat()


def test_a_killed_run_stays_started_until_the_next_one_alerts_and_replaces_it(
    frozen: TradingDays, at: Callable[..., None], monkeypatch: pytest.MonkeyPatch, sent: Sent
) -> None:
    def killed(run: technical.Run, calendar: TradingDays) -> str:
        return "killed"

    rest = technical._list
    monkeypatch.setattr(technical, "_list", killed)
    at(FIRST)
    run(FIRST)
    row = marker(FIRST)
    assert (row.severity, row.detail["reason"]) == (Severity.WARNING, "started")
    began, ends = (datetime.fromisoformat(row.detail[key]) for key in ("started_at", "ends_by"))
    assert (ends - began).total_seconds() == 600
    assert sent == []

    at(FIRST + 1)
    run(FIRST + 1)
    alert = (DAYS[FIRST], technical.LIST_CHECK, Severity.WARNING)
    assert sent == [alert]
    assert marker(FIRST).detail["reason"] == "started"

    monkeypatch.setattr(technical, "_list", rest)
    assert run(FIRST + 1) == "done"
    assert sent == [alert, (DAYS[FIRST + 1], *alert[1:])]
    assert marker(FIRST).severity == marker(FIRST + 1).severity == Severity.INFO


def test_a_run_killed_before_the_cutoff_is_late_after_it(
    frozen: TradingDays, at: Callable[..., None], monkeypatch: pytest.MonkeyPatch, sent: Sent
) -> None:
    monkeypatch.setattr(technical, "_list", lambda run, calendar: "killed")
    at(FIRST)
    run(FIRST)
    at(FIRST, time(8, 45))
    assert run(FIRST) == marker(FIRST).detail["reason"] == "late"
    assert len(sent) == 2


@pytest.fixture
def queued(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What a finished morning puts in the queue, in order; nothing of it runs."""
    names: list[str] = []
    for name, task in (
        ("list", technical.technical),
        ("fit", technical.technical_fit),
        ("shadow", tasks.shadow_train),
    ):
        monkeypatch.setattr(task, "apply_async", lambda *a, name=name, **k: names.append(name))
    monkeypatch.setattr(tasks.retrain, "delay", lambda day: names.append("retrain"))
    monkeypatch.setattr(tasks, "unfollowed", lambda: ["C1"])
    return names


def month_start() -> int:
    """The row of the first session of a month after the model was frozen."""
    return next(k for k in range(FIRST, len(DAYS)) if DAYS[k].month != DAYS[k - 1].month)


def finish(row: int) -> None:
    tasks.finish([], tasks.MORNING_CHECK, DAYS[row].isoformat(), {})


def test_the_list_is_queued_first_then_the_fit_then_the_retrain(
    frozen: TradingDays, at: Callable[..., None], queued: list[str], sent: Sent
) -> None:
    start = month_start()
    at(start)
    finish(start)
    assert queued == ["list", "fit", "retrain", "shadow"]
    queued.clear()
    tasks.finish([], tasks.EVENING_CHECK, DAYS[start].isoformat(), {})
    assert queued == []
    at(start - 1)
    finish(start - 1)
    assert "fit" not in queued
    assert "list" in queued


@pytest.mark.parametrize("failing", ["technical", "technical_fit"])
def test_a_queue_that_refuses_a_technical_task_never_holds_the_retrain(
    failing: str,
    frozen: TradingDays,
    at: Callable[..., None],
    queued: list[str],
    sent: Sent,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise OSError("broker down")

    monkeypatch.setattr(getattr(technical, failing), "apply_async", refuse)
    start = month_start()
    at(start)
    finish(start)

    assert queued[-2:] == ["retrain", "shadow"]
    check = {"technical": technical.LIST_CHECK, "technical_fit": technical.FIT_CHECK}[failing]
    assert marker(start, check).detail["reason"] == "not_queued"
    assert (DAYS[start], check, Severity.WARNING) in sent


def test_a_failed_weekend_list_is_made_up_without_the_platform_s_steps(
    frozen: TradingDays, at: Callable[..., None], monkeypatch: pytest.MonkeyPatch, sent: Sent
) -> None:
    friday = next(k for k in range(FIRST, len(DAYS)) if DAYS[k].weekday() == 4)
    started: list[Any] = []
    monkeypatch.setattr(tasks, "_start", lambda *args: started.append(args))
    monkeypatch.setattr(tasks, "_flag_missed", lambda calendar, day: None)
    queue = technical.technical.apply_async
    calls: list[Any] = []

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return queue(*args, **kwargs)

    monkeypatch.setattr(technical.technical, "apply_async", counted)
    monkeypatch.setattr(tasks, "_retrain_after", lambda day: None)
    monkeypatch.setattr(tasks, "unfollowed", lambda: [])
    written = daily.write_list

    def broken(*args: Any) -> bool:
        raise RuntimeError("saturday")

    def morning(day: date) -> str:
        at(friday, time(6, 0), day)
        return str(tasks.morning.apply().get())

    saturday, sunday = (date.fromordinal(DAYS[friday].toordinal() + n) for n in (1, 2))
    monkeypatch.setattr(daily, "write_list", broken)
    at(friday, time(6, 5), saturday)
    finish(friday)
    assert marker(friday).detail["reason"] == "error"

    monkeypatch.setattr(daily, "write_list", written)
    assert morning(sunday) == "done"
    assert marker(friday).severity == Severity.INFO
    days = TechnicalBookDay.objects.filter(signal_date=DAYS[friday])
    assert [day.backfilled for day in days] == [False, False]
    rows = stored()
    assert morning(DAYS[friday + 1]) == "done"
    assert stored() == rows
    assert (len(calls), started) == (2, [])


def test_the_month_s_fit_scores_from_the_next_session_and_never_the_day_s_own_list(
    frozen: TradingDays, at: Callable[..., None], sent: Sent
) -> None:
    """The day's list is caught up after the fit here, and still uses the model of its day."""
    start = month_start()
    at(start)
    assert fit(start) == "done"

    old, new = TechnicalModel.objects.order_by("as_of")
    assert (new.as_of, new.first_signal) == (DAYS[start], DAYS[start + 1])
    assert new.rows > old.rows
    detail = marker(start, technical.FIT_CHECK).detail
    assert (detail["run_id"], detail["rows"]) == (new.run_id, new.rows)
    at(start + 1)
    run(start + 1)
    used = TechnicalBookDay.objects.filter(phase="list", book="tech-full")
    assert used.get(signal_date=DAYS[start]).technical_run == old
    assert used.get(signal_date=DAYS[start + 1]).technical_run == new
    assert fit(start + 1) == "done"
    assert TechnicalModel.objects.count() == 2
    assert sent == []


@pytest.mark.parametrize(
    ("error", "code", "again"),
    [
        (SoftTimeLimitExceeded(), "timeout", True),
        (ModelError("odd rows"), "error", True),
        (technical.SwapRefusedError("fewer rows"), "refused", False),
    ],
)
def test_a_fit_that_fails_keeps_the_last_model_and_only_a_refusal_ends_the_month(
    error: Exception,
    code: str,
    again: bool,
    frozen: TradingDays,
    at: Callable[..., None],
    queued: list[str],
    sent: Sent,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*args: Any) -> Any:
        raise error

    monkeypatch.setattr(technical, "fit_through", broken)
    start = month_start()
    at(start)

    assert fit(start) == code

    detail = marker(start, technical.FIT_CHECK).detail
    assert (detail["reason"], detail["failed"]) == (code, DAYS[start].isoformat())
    assert sent == [(DAYS[start], technical.FIT_CHECK, Severity.WARNING)]
    at(start + 1)
    kept = model_on(DAYS[start + 1])
    assert kept is not None
    assert kept.as_of == DAYS[FROZEN]
    finish(start + 1)
    assert ("fit" in queued) is again
    assert "retrain" in queued


def test_a_fit_starts_only_in_its_hours_and_a_month_without_one_warns_once(
    frozen: TradingDays, at: Callable[..., None], queued: list[str], sent: Sent
) -> None:
    start = month_start()
    at(start, time(8, 30))
    finish(start)
    assert "fit" not in queued
    assert fit(start) == marker(start, technical.FIT_CHECK).detail["reason"] == "late"
    for row in (start + 5, start + 6):
        at(row)
        finish(row)
    assert "fit" not in queued
    assert marker(start + 5, technical.FIT_CHECK).detail["reason"] == "skipped"
    skipped = DataQualityLog.objects.filter(detail__reason="skipped")
    assert skipped.filter(check_name=technical.FIT_CHECK).count() == 1


def test_a_fit_never_starts_beside_another_run_and_a_killed_one_is_alerted_and_tried_again(
    frozen: TradingDays, at: Callable[..., None], monkeypatch: pytest.MonkeyPatch, sent: Sent
) -> None:
    class Killed(BaseException):
        pass

    def killed(*args: Any) -> Any:
        raise Killed

    start = month_start()
    at(start)
    with monkeypatch.context() as patch:
        patch.setattr(technical, "worker_processes", lambda task: 2)
        assert fit(start) == marker(start, technical.FIT_CHECK).detail["reason"] == "concurrent"
    with monkeypatch.context() as patch:
        patch.setattr(technical, "fit_through", killed)
        with pytest.raises(Killed):
            technical.technical_fit(DAYS[start].isoformat())
    assert marker(start, technical.FIT_CHECK).detail["reason"] == "started"
    assert len(sent) == 1

    at(start + 1)
    assert fit(start + 1) == "done"
    assert sent[1:] == [(DAYS[start], technical.FIT_CHECK, Severity.WARNING)]
    assert TechnicalModel.objects.filter(as_of=DAYS[start + 1]).exists()


def test_a_check_that_breaks_before_the_run_still_leaves_a_warning(
    frozen: TradingDays, at: Callable[..., None], monkeypatch: pytest.MonkeyPatch, sent: Sent
) -> None:
    def broken(session: date) -> bool:
        raise RuntimeError("database gone")

    monkeypatch.setattr(technical, "is_due", broken)
    at(FIRST)
    assert run(FIRST) == marker(FIRST).detail["reason"] == "error"
    assert len(sent) == 1


def test_no_fit_is_queued_before_the_first_one_by_hand(
    at: Callable[..., None], queued: list[str]
) -> None:
    save_history()
    at(FIRST)
    technical.queue_list(DAYS[FIRST])
    technical.queue_fit(DAYS[FIRST])
    assert queued == []
    assert not DataQualityLog.objects.exists()


def test_training_rows_do_not_depend_on_how_many_stocks_are_read_at_a_time() -> None:
    calendar = save_history()

    few, whole = (training.history_rows(DAYS[-1], calendar, chunk) for chunk in (3, 250))

    np.testing.assert_array_equal(few.dates, whole.dates)
    np.testing.assert_array_equal(few.listings, whole.listings)
    np.testing.assert_array_equal(few.features, whole.features)
    np.testing.assert_array_equal(few.target, whole.target)
    assert len(whole.dates) > 5000


def test_the_command_says_what_it_froze_and_refuses_a_closed_day(tmp_path: Path) -> None:
    save_history()
    with pytest.raises(CommandError, match="not the latest session"):
        call_command("technical_fit", date=DAYS[FROZEN].isoformat())
    DailyPrice.objects.filter(date__gt=DAYS[FROZEN]).delete()
    out = StringIO()
    left = tmp_path / "technical" / ".technical-2025-01-01-x.tmp"
    left.parent.mkdir()
    left.write_bytes(b"half")

    call_command("technical_fit", date=DAYS[FROZEN].isoformat(), stdout=out)

    row = TechnicalModel.objects.get()
    assert row.run_id in out.getvalue()
    assert row.first_signal == DAYS[FIRST]
    assert [path.name for path in left.parent.iterdir()] == [Path(row.path).name]
    sunday = next(
        d for d in map(date.fromordinal, range(DAYS[0].toordinal(), 10**6)) if d.weekday() == 6
    )
    with pytest.raises(CommandError, match="not a trading day"):
        call_command("technical_fit", date=sunday.isoformat())

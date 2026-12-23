import logging
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta
from io import StringIO
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from celery.schedules import crontab
from django.conf import settings
from django.db import connection
from django.test import override_settings

from apps.etl.models import DataQualityLog
from apps.etl.quality import CHECKS as QUALITY_CHECKS
from apps.etl.tasks import US_CLOSE_CHECK
from apps.market.calendar import TradingDays
from apps.market.models import TradingCalendar
from apps.research import tasks
from apps.research.feature_coverage import CoverageError
from apps.research.lock import LOCK_ID, ResearchBusyError
from apps.research.monitor import MonitorResult
from apps.research.predict import Predicted, Slot
from config.celery import app

pytestmark = pytest.mark.django_db
TAIPEI = ZoneInfo("Asia/Taipei")
WEDNESDAY = date(2026, 10, 28)
FRIDAY = date(2026, 10, 30)
Severity = DataQualityLog.Severity
FAST = {
    "RESEARCH_SCHEDULE_ENABLED": True,
    "ETL_NOT_READY_COUNTDOWN": 0,
    "ETL_NOT_READY_RETRIES": 2,
    "RESEARCH_US_CLOSE_COUNTDOWN": 0,
    "RESEARCH_US_CLOSE_RETRIES": 2,
    "RESEARCH_LOCK_COUNTDOWN": 0,
    "RESEARCH_LOCK_RETRIES": 2,
    "RESEARCH_RETRAIN_COUNTDOWN": 0,
    "RESEARCH_RETRAIN_RETRIES": 2,
}


@pytest.fixture(autouse=True)
def calendar_rows() -> None:
    first = date(2026, 10, 1)
    days = (first + timedelta(days=n) for n in range(61))
    TradingCalendar.objects.bulk_create(
        TradingCalendar(date=day, is_trading_day=day.weekday() < 5) for day in days
    )


@pytest.fixture(autouse=True)
def fast() -> Iterator[None]:
    with override_settings(**FAST):
        yield


@pytest.fixture(autouse=True)
def retries_run_in_place() -> Iterator[None]:
    """Eager apply re-runs a retried task at once, unless errors propagate first."""
    before = app.conf.CELERY_TASK_EAGER_PROPAGATES
    app.conf.CELERY_TASK_EAGER_PROPAGATES = False
    yield
    app.conf.CELERY_TASK_EAGER_PROPAGATES = before


@pytest.fixture(autouse=True)
def retrains(monkeypatch: pytest.MonkeyPatch) -> list[date]:
    """The monthly retrain a finished morning may queue or warn about, kept out of these tests."""
    days: list[date] = []
    monkeypatch.setattr(tasks, "_retrain_after", days.append)
    return days


@pytest.fixture
def now(monkeypatch: pytest.MonkeyPatch) -> Callable[[date, time], None]:
    def _set(day: date, at: time) -> None:
        moment = datetime.combine(day, at, tzinfo=TAIPEI)
        monkeypatch.setattr("apps.research.tasks.timezone.localtime", lambda: moment)

    return _set


@pytest.fixture
def gate(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Answers of ready_for_research in turn; the last one repeats."""
    answers = [True]

    def ready(day: date, besides: Collection[str] = ()) -> bool:
        return answers.pop(0) if len(answers) > 1 else answers[0]

    monkeypatch.setattr(tasks, "ready_for_research", ready)
    return answers


@pytest.fixture
def ran(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, date, bool]]:
    """Each step's name, day, and whether this session held the research lock while it ran."""
    calls: list[tuple[str, date, bool]] = []

    def fake(name: str) -> Callable[[date], str]:
        def step(day: date) -> str:
            calls.append((name, day, holds_lock()))
            return f"{name} ok"

        return step

    for name in tasks.STEPS:
        monkeypatch.setitem(tasks.STEPS, name, fake(name))
    return calls


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[tuple[date, str, str]]:
    calls: list[tuple[date, str, str]] = []
    monkeypatch.setattr(
        "apps.research.markers.dispatch",
        lambda rows: calls.extend((row.date, row.check_name, row.severity) for row in rows),
    )
    return calls


def holds_lock() -> bool:
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND objid = %s "
            "AND granted AND pid = pg_backend_pid()",
            [LOCK_ID],
        )
        (count,) = cursor.fetchone()
    return bool(count)


def record(day: date, check: str, severity: str = Severity.INFO) -> None:
    DataQualityLog.objects.create(date=day, check_name=check, severity=severity, detail={})


def marker(day: date, check: str) -> DataQualityLog:
    return DataQualityLog.objects.get(date=day, check_name=check)


def ok(name: str) -> dict[str, str]:
    return {"step": name, "result": f"{name} ok"}


def steps(ran: list[tuple[str, date, bool]]) -> list[str]:
    return [name for name, _, _ in ran]


def test_the_scheduled_research_does_nothing_while_switched_off(
    now: Callable[[date, time], None], gate: list[bool], ran: list[tuple[str, date, bool]]
) -> None:
    now(WEDNESDAY, time(23, 0))
    with override_settings(RESEARCH_SCHEDULE_ENABLED=False):
        assert tasks.evening.apply().get() == "disabled"
        now(WEDNESDAY + timedelta(days=1), time(6, 0))
        assert tasks.morning.apply().get() == "disabled"
    assert ran == []
    assert not DataQualityLog.objects.exists()


def test_the_evening_chain_builds_features_then_labels_under_the_lock(
    now: Callable[[date, time], None],
    gate: list[bool],
    ran: list[tuple[str, date, bool]],
    sent: list[tuple[date, str, str]],
) -> None:
    now(WEDNESDAY, time(23, 0))

    tasks.evening.apply().get()

    assert ran == [("recent_features", WEDNESDAY, True), ("labels", WEDNESDAY, True)]
    done = marker(WEDNESDAY, tasks.EVENING_CHECK)
    assert done.severity == Severity.INFO
    assert done.detail == {"steps": [ok("recent_features"), ok("labels")]}
    assert sent == []
    assert not holds_lock()


def test_the_evening_waits_for_the_research_gate_and_runs_once_it_opens(
    now: Callable[[date, time], None], gate: list[bool], ran: list[tuple[str, date, bool]]
) -> None:
    now(WEDNESDAY, time(23, 0))
    gate[:] = [False, False, True]

    tasks.evening.apply().get()

    assert steps(ran) == ["recent_features", "labels"]
    assert marker(WEDNESDAY, tasks.EVENING_CHECK).severity == Severity.INFO


def test_the_evening_gives_up_with_a_warning_when_the_gate_stays_shut(
    now: Callable[[date, time], None],
    gate: list[bool],
    ran: list[tuple[str, date, bool]],
    sent: list[tuple[date, str, str]],
) -> None:
    now(WEDNESDAY, time(23, 0))
    gate[:] = [False]

    assert tasks.evening.apply().get() == "not ready"

    assert ran == []
    done = marker(WEDNESDAY, tasks.EVENING_CHECK)
    assert (done.severity, done.detail) == (Severity.WARNING, {"reason": tasks.GATE_SHUT})
    assert sent == [(WEDNESDAY, tasks.EVENING_CHECK, Severity.WARNING)]


def ticking(now: Callable[[date, time], None], start: datetime) -> Callable[[], None]:
    """Move the clock 30 minutes on each call, as the gate's retries would."""
    moments = [start]

    def tick() -> None:
        moments.append(moments[-1] + timedelta(minutes=30))
        now(moments[-1].date(), moments[-1].time())

    return tick


@pytest.mark.parametrize("opens", [True, False])
def test_the_evening_keeps_its_session_when_the_gate_retries_run_past_midnight(
    now: Callable[[date, time], None],
    ran: list[tuple[str, date, bool]],
    sent: list[tuple[date, str, str]],
    monkeypatch: pytest.MonkeyPatch,
    opens: bool,
) -> None:
    now(WEDNESDAY, time(23, 30))
    tick = ticking(now, datetime.combine(WEDNESDAY, time(23, 30), tzinfo=TAIPEI))
    asked: list[date] = []

    def ready(day: date) -> bool:
        asked.append(day)
        tick()
        return opens and len(asked) == 3

    monkeypatch.setattr(tasks, "ready_for_research", ready)

    tasks.evening.apply().get()

    assert asked == [WEDNESDAY] * 3
    if opens:
        assert ran == [("recent_features", WEDNESDAY, True), ("labels", WEDNESDAY, True)]
        assert marker(WEDNESDAY, tasks.EVENING_CHECK).severity == Severity.INFO
    else:
        assert ran == []
        assert marker(WEDNESDAY, tasks.EVENING_CHECK).detail == {"reason": tasks.GATE_SHUT}
        assert sent == [(WEDNESDAY, tasks.EVENING_CHECK, Severity.WARNING)]
    assert not DataQualityLog.objects.filter(date=WEDNESDAY + timedelta(days=1)).exists()


def test_the_morning_keeps_its_session_when_a_late_wake_waits_past_midnight(
    now: Callable[[date, time], None],
    gate: list[bool],
    ran: list[tuple[str, date, bool]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thursday = WEDNESDAY + timedelta(days=1)
    record(WEDNESDAY, tasks.EVENING_CHECK)
    now(thursday, time(23, 40))
    tick = ticking(now, datetime.combine(thursday, time(23, 40), tzinfo=TAIPEI))
    looked: list[date] = []

    def landed(day: date) -> bool:
        looked.append(day)
        tick()
        return False

    monkeypatch.setattr(tasks, "_us_close_landed", landed)

    tasks.morning.apply().get()

    assert looked == [WEDNESDAY] * (FAST["RESEARCH_US_CLOSE_RETRIES"] + 1)
    assert {day for _, day, _ in ran} == {WEDNESDAY}
    assert marker(WEDNESDAY, tasks.MORNING_CHECK).detail["us_close"] == tasks.US_CLOSE_MISSING


def retried(task: Any, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The keyword arguments of each retry the task asks for."""
    calls: list[dict[str, Any]] = []
    original = task.retry

    def retry(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(task, "retry", retry)
    return calls


def test_each_wait_retries_on_its_own_countdown_and_count(
    now: Callable[[date, time], None],
    gate: list[bool],
    ran: list[tuple[str, date, bool]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits = {
        "ETL_NOT_READY_COUNTDOWN": 11,
        "RESEARCH_US_CLOSE_COUNTDOWN": 22,
        "RESEARCH_LOCK_COUNTDOWN": 33,
    }
    evening, morning, step = (
        retried(task, monkeypatch) for task in (tasks.evening, tasks.morning, tasks.step)
    )
    with override_settings(**waits):
        now(WEDNESDAY, time(23, 0))
        gate[:] = [False]
        tasks.evening.apply().get()
        gate[:] = [True]
        record(WEDNESDAY, tasks.EVENING_CHECK)
        now(WEDNESDAY + timedelta(days=1), time(6, 0))
        monkeypatch.setattr(tasks, "research_lock", busy_lock(2))
        tasks.morning.apply().get()

    day = (WEDNESDAY.isoformat(),)
    assert [(call["countdown"], call["args"]) for call in evening] == [(11, day)] * 2
    assert [(call["countdown"], call["args"]) for call in morning] == [(22, day)] * 2
    assert [call["countdown"] for call in step] == [33] * 2


@pytest.mark.parametrize(
    ("day", "at", "result"),
    [(date(2026, 10, 31), time(23, 0), "closed"), (WEDNESDAY, time(0, 30), "early")],
)
def test_the_evening_skips_closed_days_and_runs_fired_before_its_slot(
    now: Callable[[date, time], None],
    gate: list[bool],
    ran: list[tuple[str, date, bool]],
    day: date,
    at: time,
    result: str,
) -> None:
    now(day, at)

    assert tasks.evening.apply().get() == result
    assert ran == []


def test_the_evening_does_not_redo_a_day_it_finished(
    now: Callable[[date, time], None], gate: list[bool], ran: list[tuple[str, date, bool]]
) -> None:
    now(WEDNESDAY, time(23, 0))
    record(WEDNESDAY, tasks.EVENING_CHECK)

    assert tasks.evening.apply().get() == "done"
    assert ran == []


def test_the_morning_chain_rebuilds_features_then_predicts_then_monitors(
    now: Callable[[date, time], None],
    gate: list[bool],
    ran: list[tuple[str, date, bool]],
    sent: list[tuple[date, str, str]],
) -> None:
    record(WEDNESDAY, tasks.EVENING_CHECK)
    record(WEDNESDAY, US_CLOSE_CHECK)
    now(WEDNESDAY + timedelta(days=1), time(6, 0))

    tasks.morning.apply().get()

    assert ran == [
        ("features", WEDNESDAY, True),
        ("coverage", WEDNESDAY, True),
        ("predict", WEDNESDAY, True),
        ("monitor", WEDNESDAY, True),
        ("shadow", WEDNESDAY, True),
    ]
    done = marker(WEDNESDAY, tasks.MORNING_CHECK)
    assert done.severity == Severity.INFO
    assert done.detail["steps"] == [
        ok("features"),
        ok("coverage"),
        ok("predict"),
        ok("monitor"),
        ok("shadow"),
    ]
    assert sent == []


def test_the_morning_makes_up_the_evening_around_its_own_steps(
    now: Callable[[date, time], None], gate: list[bool], ran: list[tuple[str, date, bool]]
) -> None:
    record(WEDNESDAY, tasks.EVENING_CHECK, Severity.WARNING)
    record(WEDNESDAY, US_CLOSE_CHECK)
    now(WEDNESDAY + timedelta(days=1), time(6, 0))

    tasks.morning.apply().get()

    assert steps(ran) == [
        "labels",
        "features",
        "coverage",
        "predict",
        "monitor",
        "recent_features",
        "shadow",
    ]


def test_the_morning_after_friday_runs_on_saturday_and_not_again_until_tuesday(
    now: Callable[[date, time], None], gate: list[bool], ran: list[tuple[str, date, bool]]
) -> None:
    record(FRIDAY, tasks.EVENING_CHECK)
    record(FRIDAY, US_CLOSE_CHECK)
    for offset in (1, 2, 3):
        now(FRIDAY + timedelta(days=offset), time(6, 0))
        tasks.morning.apply().get()

    assert {day for _, day, _ in ran} == {FRIDAY}
    assert steps(ran) == ["features", "coverage", "predict", "monitor", "shadow"]


def test_a_failed_morning_is_redone_the_next_morning_of_the_same_session(
    now: Callable[[date, time], None], gate: list[bool], ran: list[tuple[str, date, bool]]
) -> None:
    record(FRIDAY, tasks.EVENING_CHECK)
    record(FRIDAY, US_CLOSE_CHECK)
    record(FRIDAY, tasks.MORNING_CHECK, Severity.WARNING)
    now(FRIDAY + timedelta(days=2), time(6, 0))

    tasks.morning.apply().get()

    assert steps(ran) == ["features", "coverage", "predict", "monitor", "shadow"]
    assert marker(FRIDAY, tasks.MORNING_CHECK).severity == Severity.INFO


def test_the_morning_waits_for_the_us_close_and_then_runs_without_it_with_a_warning(
    now: Callable[[date, time], None],
    gate: list[bool],
    ran: list[tuple[str, date, bool]],
    sent: list[tuple[date, str, str]],
) -> None:
    record(WEDNESDAY, tasks.EVENING_CHECK)
    now(WEDNESDAY + timedelta(days=1), time(6, 0))

    tasks.morning.apply().get()

    assert steps(ran) == ["features", "coverage", "predict", "monitor", "shadow"]
    done = marker(WEDNESDAY, tasks.MORNING_CHECK)
    assert done.severity == Severity.WARNING
    assert done.detail["us_close"] == tasks.US_CLOSE_MISSING
    assert sent == [(WEDNESDAY, tasks.MORNING_CHECK, Severity.WARNING)]


def test_the_morning_picks_up_a_us_close_written_while_it_waited(
    now: Callable[[date, time], None],
    gate: list[bool],
    ran: list[tuple[str, date, bool]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record(WEDNESDAY, tasks.EVENING_CHECK)
    now(WEDNESDAY + timedelta(days=1), time(6, 0))
    waits: list[date] = []
    landed = tasks._us_close_landed

    def lands_on_second_look(day: date) -> bool:
        waits.append(day)
        if len(waits) == 2:
            record(day, US_CLOSE_CHECK)
        return landed(day)

    monkeypatch.setattr(tasks, "_us_close_landed", lands_on_second_look)

    tasks.morning.apply().get()

    assert waits == [WEDNESDAY, WEDNESDAY]
    assert marker(WEDNESDAY, tasks.MORNING_CHECK).severity == Severity.INFO


def test_the_morning_does_not_predict_a_day_whose_research_gate_is_shut(
    now: Callable[[date, time], None],
    gate: list[bool],
    ran: list[tuple[str, date, bool]],
    sent: list[tuple[date, str, str]],
) -> None:
    record(WEDNESDAY, US_CLOSE_CHECK)
    gate[:] = [False]
    now(WEDNESDAY + timedelta(days=1), time(6, 0))

    assert tasks.morning.apply().get() == "gate shut"

    assert ran == []
    done = marker(WEDNESDAY, tasks.MORNING_CHECK)
    assert (done.severity, done.detail) == (Severity.WARNING, {"reason": tasks.GATE_SHUT})
    assert sent == [(WEDNESDAY, tasks.MORNING_CHECK, Severity.WARNING)]


def test_a_failed_step_stops_the_chain_and_records_what_was_done(
    now: Callable[[date, time], None],
    gate: list[bool],
    ran: list[tuple[str, date, bool]],
    sent: list[tuple[date, str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record(WEDNESDAY, tasks.EVENING_CHECK)
    record(WEDNESDAY, US_CLOSE_CHECK)
    now(WEDNESDAY + timedelta(days=1), time(6, 0))

    def fails(day: date) -> str:
        raise RuntimeError("no serving run for rank 20")

    monkeypatch.setitem(tasks.STEPS, "predict", fails)

    tasks.morning.apply()

    assert steps(ran) == ["features", "coverage"]
    done = marker(WEDNESDAY, tasks.MORNING_CHECK)
    assert done.severity == Severity.WARNING
    assert done.detail == {
        "failed": "predict",
        "error": "RuntimeError: no serving run for rank 20",
        "steps": [ok("features"), ok("coverage")],
    }
    assert sent == [(WEDNESDAY, tasks.MORNING_CHECK, Severity.WARNING)]
    assert not holds_lock()


def busy_lock(times: int, only: str = "") -> Callable[[str], Any]:
    """A research lock held elsewhere for the first tries of the steps whose name starts so."""
    tries = {"left": times}
    real = tasks.research_lock

    @contextmanager
    def lock(holder: str) -> Iterator[None]:
        if holder.startswith(only) and tries["left"] > 0:
            tries["left"] -= 1
            raise ResearchBusyError(f"the research lock is held by 'promote {holder}'")
        with real(holder):
            yield

    return lock


def test_a_step_that_finds_the_lock_busy_retries_until_it_is_free(
    now: Callable[[date, time], None],
    gate: list[bool],
    ran: list[tuple[str, date, bool]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record(WEDNESDAY, tasks.EVENING_CHECK)
    record(WEDNESDAY, US_CLOSE_CHECK)
    now(WEDNESDAY + timedelta(days=1), time(6, 0))
    monkeypatch.setattr(tasks, "research_lock", busy_lock(2))

    tasks.morning.apply().get()

    assert steps(ran) == ["features", "coverage", "predict", "monitor", "shadow"]
    assert marker(WEDNESDAY, tasks.MORNING_CHECK).severity == Severity.INFO


def test_a_busy_lock_skips_the_shadow_books_at_once_and_the_morning_still_finishes(
    now: Callable[[date, time], None],
    gate: list[bool],
    ran: list[tuple[str, date, bool]],
    monkeypatch: pytest.MonkeyPatch,
    sent: list[tuple[date, str, str]],
) -> None:
    record(WEDNESDAY, tasks.EVENING_CHECK)
    record(WEDNESDAY, US_CLOSE_CHECK)
    now(WEDNESDAY + timedelta(days=1), time(6, 0))
    monkeypatch.setattr(tasks, "research_lock", busy_lock(1, only="shadow"))

    tasks.morning.apply().get()

    assert steps(ran) == ["features", "coverage", "predict", "monitor"]
    done = marker(WEDNESDAY, tasks.MORNING_CHECK)
    assert done.severity == Severity.INFO
    skipped = done.detail["steps"][-1]
    assert skipped["step"] == "shadow"
    assert skipped["result"].startswith("skipped, the research lock is busy; failed, see")
    shadow = marker(WEDNESDAY, tasks.SHADOW_CHECK)
    assert shadow.severity == Severity.WARNING
    assert shadow.detail["error"].startswith("ResearchBusyError: the research lock is held by")
    assert (WEDNESDAY, tasks.SHADOW_CHECK, Severity.WARNING) in sent


def test_a_later_step_that_waits_for_the_lock_keeps_the_steps_done_before_it(
    now: Callable[[date, time], None],
    gate: list[bool],
    ran: list[tuple[str, date, bool]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record(WEDNESDAY, tasks.EVENING_CHECK)
    record(WEDNESDAY, US_CLOSE_CHECK)
    now(WEDNESDAY + timedelta(days=1), time(6, 0))
    monkeypatch.setattr(tasks, "research_lock", busy_lock(1, only="predict"))

    tasks.morning.apply().get()

    assert steps(ran) == ["features", "coverage", "predict", "monitor", "shadow"]
    done = marker(WEDNESDAY, tasks.MORNING_CHECK)
    assert done.detail["steps"] == [
        ok("features"),
        ok("coverage"),
        ok("predict"),
        ok("monitor"),
        ok("shadow"),
    ]


def test_a_step_that_never_gets_the_lock_fails_the_chain(
    now: Callable[[date, time], None],
    gate: list[bool],
    ran: list[tuple[str, date, bool]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    record(WEDNESDAY, tasks.EVENING_CHECK)
    record(WEDNESDAY, US_CLOSE_CHECK)
    now(WEDNESDAY + timedelta(days=1), time(6, 0))
    monkeypatch.setattr(tasks, "research_lock", busy_lock(3))

    with caplog.at_level(logging.ERROR, logger="apps.research.tasks"):
        tasks.morning.apply()

    assert ran == []
    done = marker(WEDNESDAY, tasks.MORNING_CHECK)
    assert done.detail["failed"] == "features"
    assert done.detail["error"].startswith("ResearchBusyError: the research lock is held by")
    assert "research features" in caplog.text


@pytest.mark.parametrize("at", [time(5, 59), time(3, 0)])
def test_the_morning_skips_a_run_fired_before_its_slot(
    now: Callable[[date, time], None],
    gate: list[bool],
    ran: list[tuple[str, date, bool]],
    at: time,
) -> None:
    now(WEDNESDAY + timedelta(days=1), at)

    assert tasks.morning.apply().get() == "early"
    assert ran == []


def test_a_marker_is_replaced_by_a_rerun_and_never_raised_to_error(
    now: Callable[[date, time], None], gate: list[bool], ran: list[tuple[str, date, bool]]
) -> None:
    record(WEDNESDAY, tasks.EVENING_CHECK, Severity.WARNING)
    now(WEDNESDAY, time(23, 0))

    tasks.evening.apply().get()

    rows = DataQualityLog.objects.filter(date=WEDNESDAY, check_name=tasks.EVENING_CHECK)
    assert [row.severity for row in rows] == [Severity.INFO]
    assert not DataQualityLog.objects.filter(severity=Severity.ERROR).exists()


def test_the_beat_schedule_fires_both_chains_at_their_configured_times() -> None:
    schedule = settings.CELERY_BEAT_SCHEDULE
    assert schedule["research-evening"] == {
        "task": "research.evening",
        "schedule": crontab(hour=23, minute=0),
    }
    assert schedule["research-morning"] == {
        "task": "research.morning",
        "schedule": crontab(hour=6, minute=0),
    }


def test_the_real_steps_run_the_research_commands_and_functions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called: list[tuple[str, Any]] = []

    def command(name: str, stdout: StringIO, **options: Any) -> None:
        called.append((name, options))
        stdout.write(f"{name}: 7 rows\n")

    def predicted(day: date, directory: Path) -> Predicted:
        called.append(("predict", (day, directory)))
        return Predicted(written={"r1": 3}, missing=[Slot("quantile", 20)])

    def monitored(day: date, calendar: TradingDays) -> MonitorResult:
        called.append(("monitor", (day, calendar.is_trading_day(day))))
        return MonitorResult(scored=4, logs=(), degraded=("r2",))

    def covered(day: date, calendar: TradingDays, directory: Path) -> DataQualityLog:
        called.append(("coverage", (day, calendar.is_trading_day(day), directory)))
        return coverage(day, Severity.WARNING, collapsed=False)

    monkeypatch.setattr(tasks, "call_command", command)
    monkeypatch.setattr(tasks, "predict", predicted)
    monkeypatch.setattr(tasks, "run_monitor", monitored)
    monkeypatch.setattr(tasks, "run_coverage", covered)

    assert tasks.STEPS["features"](WEDNESDAY) == "build_features: 7 rows"
    assert tasks.STEPS["recent_features"](WEDNESDAY) == "build_features: 7 rows"
    assert tasks.STEPS["labels"](WEDNESDAY) == "build_labels: 7 rows"
    assert tasks.STEPS["coverage"](WEDNESDAY) == "1 of 1 features judged, flagged tech_ret_5d"
    assert tasks.STEPS["predict"](WEDNESDAY) == "r1: 3 rows; no serving run for quantile 20 日"
    assert tasks.STEPS["monitor"](WEDNESDAY) == "4 model_monitor rows, degraded r2"
    assert called == [
        ("build_features", {"date": WEDNESDAY}),
        ("build_features", {"end": WEDNESDAY, "recent": 60}),
        ("build_labels", {"end": WEDNESDAY, "recent": 81}),
        ("coverage", (WEDNESDAY, True, settings.FEATURE_PARQUET_DIR)),
        ("predict", (WEDNESDAY, settings.FEATURE_PARQUET_DIR)),
        ("monitor", (WEDNESDAY, True)),
    ]


def coverage(day: date, severity: str, collapsed: bool) -> DataQualityLog:
    """A stored coverage row flagging one feature, as run_coverage leaves it."""
    entry = {"feature": "tech_ret_5d", "collapsed": collapsed}
    detail = {"features": 1, "judged": 1, "flagged": [entry]}
    return DataQualityLog.objects.create(
        date=day, check_name=tasks.COVERAGE_CHECK, severity=severity, detail=detail
    )


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        (RuntimeError("cannot read /srv/features/year=2023"), "RuntimeError"),
        (
            CoverageError("the feature partition of 2023 is missing"),
            "the feature partition of 2023 is missing",
        ),
    ],
)
def test_a_coverage_check_that_cannot_run_warns_and_the_chain_goes_on(
    now: Callable[[date, time], None],
    gate: list[bool],
    ran: list[tuple[str, date, bool]],
    sent: list[tuple[date, str, str]],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    shown: str,
) -> None:
    record(WEDNESDAY, tasks.EVENING_CHECK)
    record(WEDNESDAY, US_CLOSE_CHECK)
    now(WEDNESDAY + timedelta(days=1), time(6, 0))

    def fails(day: date, calendar: TradingDays, directory: Path) -> DataQualityLog:
        raise error

    monkeypatch.setattr(tasks, "run_coverage", fails)
    monkeypatch.setitem(tasks.STEPS, "coverage", tasks._coverage)

    tasks.morning.apply().get()

    assert steps(ran) == ["features", "predict", "monitor", "shadow"]
    failed = marker(WEDNESDAY, tasks.COVERAGE_CHECK)
    assert (failed.severity, failed.detail) == (Severity.WARNING, {"error": shown})
    done = marker(WEDNESDAY, tasks.MORNING_CHECK)
    assert done.severity == Severity.INFO
    assert done.detail["steps"][1] == {
        "step": "coverage",
        "result": "coverage check failed, see monitor_feature_coverage",
    }
    assert sent == [(WEDNESDAY, tasks.COVERAGE_CHECK, Severity.WARNING)]


def test_a_recheck_that_cannot_run_keeps_the_features_the_day_had_flagged(
    sent: list[tuple[date, str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    earlier = coverage(WEDNESDAY, Severity.WARNING, collapsed=False)

    def fails(day: date, calendar: TradingDays, directory: Path) -> DataQualityLog:
        raise RuntimeError("cannot read /srv/features/year=2023")

    monkeypatch.setattr(tasks, "run_coverage", fails)

    result = tasks.STEPS["coverage"](WEDNESDAY)

    assert result == "coverage check failed, see monitor_feature_coverage"
    failed = marker(WEDNESDAY, tasks.COVERAGE_CHECK)
    assert failed.severity == Severity.WARNING
    assert failed.detail == {"error": "RuntimeError", "flagged": earlier.detail["flagged"]}
    assert sent == [(WEDNESDAY, tasks.COVERAGE_CHECK, Severity.WARNING)]


@pytest.mark.parametrize(("severity", "added"), [(Severity.WARNING, []), (Severity.INFO, ["info"])])
def test_a_recheck_that_cannot_run_keeps_the_day_s_previous_results(
    sent: list[tuple[date, str, str]],
    monkeypatch: pytest.MonkeyPatch,
    severity: str,
    added: list[str],
) -> None:
    shut = {
        "severity": "error",
        "flagged": ["tech_ret_5d"],
        "collapsed": ["tech_ret_5d"],
        "replaced_at": "2026-11-15T06:05:00+08:00",
    }
    entry = {"feature": "tech_ret_5d", "collapsed": False}
    flagged = [entry] if severity == Severity.WARNING else []
    detail = {"features": 1, "judged": 1, "flagged": flagged, "previous": [shut]}
    DataQualityLog.objects.create(
        date=WEDNESDAY, check_name=tasks.COVERAGE_CHECK, severity=severity, detail=detail
    )

    def fails(day: date, calendar: TradingDays, directory: Path) -> DataQualityLog:
        raise RuntimeError("cannot read /srv/features/year=2023")

    monkeypatch.setattr(tasks, "run_coverage", fails)

    tasks.STEPS["coverage"](WEDNESDAY)

    failed = marker(WEDNESDAY, tasks.COVERAGE_CHECK)
    assert (failed.severity, failed.detail["error"]) == (Severity.WARNING, "RuntimeError")
    assert failed.detail["previous"][0] == shut
    assert [entry["severity"] for entry in failed.detail["previous"][1:]] == added


def test_a_recheck_that_cannot_run_leaves_the_day_s_error_standing(
    sent: list[tuple[date, str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    coverage(WEDNESDAY, Severity.ERROR, collapsed=True)

    def fails(day: date, calendar: TradingDays, directory: Path) -> DataQualityLog:
        raise RuntimeError("cannot read /srv/features/year=2023")

    monkeypatch.setattr(tasks, "run_coverage", fails)

    result = tasks.STEPS["coverage"](WEDNESDAY)

    assert result == "coverage check failed (RuntimeError); the day's earlier error stands"
    assert marker(WEDNESDAY, tasks.COVERAGE_CHECK).severity == Severity.ERROR
    assert sent == []


def friday_shut_by(
    now: Callable[[date, time], None], monkeypatch: pytest.MonkeyPatch, *errors: str
) -> None:
    """Friday's ETL and checks done, its morning failed on these errors; now Sunday 06:00."""
    for check in (tasks.EVENING_CHECK, US_CLOSE_CHECK, *QUALITY_CHECKS):
        record(FRIDAY, check)
    record(FRIDAY, tasks.MORNING_CHECK, Severity.WARNING)
    for check in errors:
        if check == tasks.COVERAGE_CHECK:
            coverage(FRIDAY, Severity.ERROR, collapsed=True)
        else:
            DataQualityLog.objects.filter(date=FRIDAY, check_name=check).update(
                severity=Severity.ERROR
            )
    now(FRIDAY + timedelta(days=2), time(6, 0))
    monkeypatch.setattr("apps.etl.tasks.etl_complete", lambda day: True)


def rechecked(severity: str, collapsed: bool) -> Callable[..., DataQualityLog]:
    """A run_coverage that rewrites the day's row with this result."""

    def run(day: date, calendar: TradingDays, directory: Path) -> DataQualityLog:
        DataQualityLog.objects.filter(date=day, check_name=tasks.COVERAGE_CHECK).delete()
        return coverage(day, severity, collapsed)

    return run


REOPENED = {"step": "gate", "result": tasks.COVERAGE_SHUT}


def test_a_day_shut_only_by_a_coverage_error_runs_its_morning_chain_again(
    now: Callable[[date, time], None],
    ran: list[tuple[str, date, bool]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    friday_shut_by(now, monkeypatch, tasks.COVERAGE_CHECK)
    monkeypatch.setattr(tasks, "run_coverage", rechecked(Severity.WARNING, collapsed=False))
    monkeypatch.setitem(tasks.STEPS, "coverage", tasks._coverage)

    assert tasks.morning.apply().get() == "started"

    assert steps(ran) == ["features", "predict", "monitor", "shadow"]
    done = marker(FRIDAY, tasks.MORNING_CHECK)
    assert done.severity == Severity.INFO
    assert done.detail["steps"][0] == REOPENED
    assert [entry["step"] for entry in done.detail["steps"][1:3]] == ["features", "coverage"]
    assert marker(FRIDAY, tasks.COVERAGE_CHECK).severity == Severity.WARNING


@pytest.mark.parametrize(
    ("severity", "collapsed", "stopped_by"),
    [(Severity.ERROR, True, "PredictionGateError"), (Severity.INFO, False, "RunError")],
)
def test_the_predict_step_s_own_gate_decides_after_the_coverage_check_runs_again(
    now: Callable[[date, time], None],
    ran: list[tuple[str, date, bool]],
    monkeypatch: pytest.MonkeyPatch,
    severity: str,
    collapsed: bool,
    stopped_by: str,
) -> None:
    friday_shut_by(now, monkeypatch, tasks.COVERAGE_CHECK)
    monkeypatch.setattr(tasks, "run_coverage", rechecked(severity, collapsed))
    monkeypatch.setitem(tasks.STEPS, "coverage", tasks._coverage)
    monkeypatch.setitem(tasks.STEPS, "predict", tasks._predict)

    tasks.morning.apply()

    assert steps(ran) == ["features"]
    done = marker(FRIDAY, tasks.MORNING_CHECK)
    assert (done.severity, done.detail["failed"]) == (Severity.WARNING, "predict")
    assert done.detail["error"].startswith(f"{stopped_by}: ")
    assert done.detail["steps"][0] == REOPENED


@pytest.mark.parametrize("other", [QUALITY_CHECKS[0], "monitor_other"])
def test_a_day_with_another_error_beside_the_coverage_one_stays_shut(
    now: Callable[[date, time], None],
    ran: list[tuple[str, date, bool]],
    monkeypatch: pytest.MonkeyPatch,
    other: str,
) -> None:
    friday_shut_by(now, monkeypatch, tasks.COVERAGE_CHECK)
    if other in QUALITY_CHECKS:
        DataQualityLog.objects.filter(date=FRIDAY, check_name=other).update(severity=Severity.ERROR)
    else:
        record(FRIDAY, other, Severity.ERROR)

    assert tasks.morning.apply().get() == "gate shut"

    assert steps(ran) == []
    assert marker(FRIDAY, tasks.MORNING_CHECK).detail == {"reason": tasks.GATE_SHUT}
    assert marker(FRIDAY, tasks.COVERAGE_CHECK).severity == Severity.ERROR


def test_a_coverage_error_does_not_open_a_day_whose_etl_is_incomplete(
    now: Callable[[date, time], None],
    ran: list[tuple[str, date, bool]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    friday_shut_by(now, monkeypatch, tasks.COVERAGE_CHECK)
    monkeypatch.setattr("apps.etl.tasks.etl_complete", lambda day: False)

    assert tasks.morning.apply().get() == "gate shut"

    assert steps(ran) == []


@pytest.mark.parametrize("earlier", [None, Severity.INFO, Severity.WARNING])
def test_an_open_gate_adds_no_gate_entry_to_the_morning(
    now: Callable[[date, time], None],
    ran: list[tuple[str, date, bool]],
    monkeypatch: pytest.MonkeyPatch,
    earlier: str | None,
) -> None:
    friday_shut_by(now, monkeypatch)
    if earlier is not None:
        coverage(FRIDAY, earlier, collapsed=False)

    tasks.morning.apply().get()

    done = marker(FRIDAY, tasks.MORNING_CHECK)
    assert done.severity == Severity.INFO
    assert [entry["step"] for entry in done.detail["steps"]] == [
        "features",
        "coverage",
        "predict",
        "monitor",
        "shadow",
    ]


@pytest.mark.parametrize(
    ("severity", "collapsed", "stopped_by"),
    [(Severity.ERROR, True, "PredictionGateError"), (Severity.WARNING, False, "RunError")],
)
def test_only_a_collapsed_feature_shuts_the_gate_the_predict_step_reads(
    now: Callable[[date, time], None],
    ran: list[tuple[str, date, bool]],
    monkeypatch: pytest.MonkeyPatch,
    severity: str,
    collapsed: bool,
    stopped_by: str,
) -> None:
    for check in (tasks.EVENING_CHECK, US_CLOSE_CHECK, *QUALITY_CHECKS):
        record(WEDNESDAY, check)
    now(WEDNESDAY + timedelta(days=1), time(6, 0))
    monkeypatch.setattr("apps.etl.tasks.etl_complete", lambda day: True)
    monkeypatch.setattr(
        tasks, "run_coverage", lambda day, calendar, directory: coverage(day, severity, collapsed)
    )
    monkeypatch.setitem(tasks.STEPS, "coverage", tasks._coverage)
    monkeypatch.setitem(tasks.STEPS, "predict", tasks._predict)

    tasks.morning.apply()

    assert steps(ran) == ["features"]
    done = marker(WEDNESDAY, tasks.MORNING_CHECK)
    assert done.detail["failed"] == "predict"
    assert done.detail["error"].startswith(f"{stopped_by}: ")
    assert done.detail["steps"][1]["step"] == "coverage"
    assert marker(WEDNESDAY, tasks.COVERAGE_CHECK).severity == severity


LAST_COVERED = date(2026, 11, 30)
UNCOVERED = date(2026, 12, 1)
OUTSIDE = {"reason": tasks.OUTSIDE_CALENDAR, "calendar_end": LAST_COVERED.isoformat()}


@pytest.mark.parametrize("args", [(), (UNCOVERED.isoformat(),)])
def test_the_evening_of_a_day_past_the_calendar_warns_and_starts_nothing(
    now: Callable[[date, time], None],
    gate: list[bool],
    ran: list[tuple[str, date, bool]],
    sent: list[tuple[date, str, str]],
    args: tuple[str, ...],
) -> None:
    now(UNCOVERED, time(23, 0))

    assert tasks.evening.apply(args=args).get() == "outside calendar"

    row = marker(UNCOVERED, tasks.EVENING_CHECK)
    assert row.severity == Severity.WARNING
    assert row.detail == OUTSIDE
    assert sent == [(UNCOVERED, tasks.EVENING_CHECK, Severity.WARNING)]
    assert ran == []


def test_the_morning_whose_yesterday_is_past_the_calendar_warns_and_starts_nothing(
    now: Callable[[date, time], None],
    gate: list[bool],
    ran: list[tuple[str, date, bool]],
    sent: list[tuple[date, str, str]],
) -> None:
    now(UNCOVERED + timedelta(days=1), time(6, 0))

    assert tasks.morning.apply().get() == "outside calendar"

    row = marker(UNCOVERED, tasks.MORNING_CHECK)
    assert row.severity == Severity.WARNING
    assert row.detail == OUTSIDE
    assert sent == [(UNCOVERED, tasks.MORNING_CHECK, Severity.WARNING)]
    assert ran == []


def test_the_morning_after_the_calendar_s_last_day_still_runs_that_session(
    now: Callable[[date, time], None], gate: list[bool], ran: list[tuple[str, date, bool]]
) -> None:
    record(LAST_COVERED, tasks.EVENING_CHECK)
    record(LAST_COVERED, US_CLOSE_CHECK)
    now(UNCOVERED, time(6, 0))

    assert tasks.morning.apply().get() == "started"

    assert {day for _, day, _ in ran} == {LAST_COVERED}
    assert steps(ran) == ["features", "coverage", "predict", "monitor", "shadow"]


def test_a_switched_off_or_early_run_past_the_calendar_writes_nothing(
    now: Callable[[date, time], None], ran: list[tuple[str, date, bool]]
) -> None:
    now(UNCOVERED + timedelta(days=1), time(0, 30))
    assert tasks.evening.apply().get() == "early"
    assert tasks.morning.apply().get() == "early"
    now(UNCOVERED + timedelta(days=1), time(23, 0))
    with override_settings(RESEARCH_SCHEDULE_ENABLED=False):
        assert tasks.evening.apply().get() == "disabled"
        assert tasks.morning.apply().get() == "disabled"

    assert ran == []
    assert not DataQualityLog.objects.exists()

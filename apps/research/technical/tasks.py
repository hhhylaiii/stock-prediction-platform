"""Celery tasks of the technical list and its model, queued once a morning's own chain is done."""

from __future__ import annotations

import logging
from datetime import date, datetime, time, timedelta
from time import monotonic
from typing import Any

from celery import Task, shared_task
from celery.exceptions import SoftTimeLimitExceeded
from django.conf import settings
from django.utils import timezone

from apps.etl.models import DataQualityLog
from apps.market.calendar import TradingDays
from apps.research.lock import ResearchBusyError, research_lock
from apps.research.markers import (
    RETRAIN_WINDOW,
    STARTED,
    alert_dead,
    month,
    record,
    worker_processes,
)
from apps.research.models import TechnicalModel
from apps.research.price_gate import IncompletePricesError
from apps.research.resources import free_percent, peak_rss_mb
from apps.research.technical.daily import (
    StuckError,
    Written,
    advance,
    first_signal_day,
    is_due,
    written_besides,
)
from apps.research.technical.store import (
    ChangedModelError,
    MissingModelError,
    SwapRefusedError,
)
from apps.research.technical.training import fit_through

logger = logging.getLogger(__name__)
LIST_CHECK = "research_technical"
FIT_CHECK = "research_technical_fit"
Severity = DataQualityLog.Severity
CONCURRENT = "concurrent"
LATE = "late"
NOT_QUEUED = "not_queued"
REFUSED = "refused"
SKIPPED = "skipped"
PRICES_INCOMPLETE = "prices_incomplete"
CODES: tuple[tuple[type[BaseException], str], ...] = (
    (SoftTimeLimitExceeded, "timeout"),
    (ResearchBusyError, "lock_busy"),
    (MissingModelError, "model_missing"),
    (ChangedModelError, "model_changed"),
    (SwapRefusedError, REFUSED),
    (IncompletePricesError, PRICES_INCOMPLETE),
)
Detail = dict[str, Any]


def _code(error: BaseException) -> str:
    return next((code for kind, code in CODES if isinstance(error, kind)), "error")


class Run:
    """One task's row for its session: started, then how it ended, with its time and memory."""

    def __init__(self, check: str, session: date, hard_seconds: int) -> None:
        self.check, self.session, self.hard = check, session, hard_seconds
        self.began, self.free = monotonic(), free_percent()

    def start(self) -> None:
        """Say that the run has begun, without an alert; only a dead worker leaves it so."""
        now = timezone.localtime()
        ends = now + timedelta(seconds=self.hard)
        detail = {"reason": STARTED, "started_at": now.isoformat(), "ends_by": ends.isoformat()}
        record(self.session, self.check, Severity.WARNING, detail, alert=False)

    def _used(self) -> Detail:
        return {
            "seconds": round(monotonic() - self.began, 1),
            "free_percent": {"before": self.free, "after": free_percent()},
            "peak_mb": round(peak_rss_mb(), 1),
        }

    def finish(self, detail: Detail) -> str:
        record(self.session, self.check, Severity.INFO, {**detail, **self._used()})
        return "done"

    def fail(self, error: BaseException, detail: Detail | None = None) -> str:
        code = _code(error)
        logger.error("%s %s failed: %s", self.check, self.session, error)
        said = {"reason": code, "error": f"{type(error).__name__}: {error}", **(detail or {})}
        record(self.session, self.check, Severity.WARNING, {**said, **self._used()})
        return code


def _refuse(check: str, session: date, code: str, error: str) -> str:
    detail = {"reason": code, "failed": session.isoformat(), "error": error}
    record(session, check, Severity.WARNING, detail)
    return code


def _too_late(session: date, calendar: TradingDays) -> bool:
    """Whether the trade day's cutoff has passed; over a weekend that is the next session's."""
    cutoff = time.fromisoformat(settings.RESEARCH_TECHNICAL_BEFORE)
    trade = calendar.shift(session, 1)
    return timezone.localtime() >= timezone.make_aware(datetime.combine(trade, cutoff))


def _days(written: list[Written], backfilled: bool) -> Detail:
    return {
        "listed": [day.signal.isoformat() for day in written],
        "filled": [day.filled.isoformat() for day in written if day.filled is not None],
        "backfilled": backfilled,
        "notes": [
            {"signal_date": day.signal.isoformat(), "pool": day.pool, "scored": day.scored}
            for day in written
        ],
    }


def _settle() -> None:
    """Say done for each written day without such a row: its run was stopped before it could."""
    done = DataQualityLog.objects.filter(check_name=LIST_CHECK, severity=Severity.INFO)
    for day in written_besides(done.values("date")):
        detail = {**_days([day], day.backfilled), "seconds": None}
        record(day.signal, LIST_CHECK, Severity.INFO, detail)


def _list(run: Run, calendar: TradingDays) -> str:
    """Write the missing days; an earlier day caught up gets its own row turned to done."""
    written: list[Written] = []
    try:
        with research_lock(f"technical {run.session}"):
            began = monotonic()
            for day in advance(run.session, calendar):
                written.append(day)
                if day.signal != run.session:
                    took = {"seconds": round(monotonic() - began, 1)}
                    detail = {**_days([day], day.backfilled), **took}
                    record(day.signal, run.check, Severity.INFO, detail)
                began = monotonic()
        return run.finish(_days(written, bool(written) and written[-1].backfilled))
    except StuckError as stuck:
        cause = stuck.__cause__ or stuck
        detail = {**_days(written, False), "failed": stuck.signal.isoformat()}
        if isinstance(cause, IncompletePricesError):
            detail["missing"] = cause.missing
        return run.fail(cause, detail)
    except Exception as error:
        return run.fail(error, {**_days(written, False), "failed": run.session.isoformat()})


def _listing(session: date, processes: Any) -> str:
    """The list's own checks, then the list; one already written or not due writes no row."""
    first = first_signal_day()
    if first is None or first > session:
        return "not started"
    if processes != 1:
        return _refuse(LIST_CHECK, session, CONCURRENT, f"worker concurrency {processes}, not 1")
    alert_dead(LIST_CHECK)
    _settle()
    calendar = TradingDays.from_db()
    rows = DataQualityLog.objects.filter(date=session, check_name=LIST_CHECK)
    if not is_due(session) and rows.filter(severity=Severity.INFO).exists():
        return "done"
    if is_due(session) and _too_late(session, calendar):
        if rows.exclude(detail__reason=STARTED).exists():
            return LATE
        return _refuse(LIST_CHECK, session, LATE, "the trade day's cutoff had passed")
    run = Run(LIST_CHECK, session, settings.RESEARCH_TECHNICAL_HARD_SECONDS)
    run.start()
    return _list(run, calendar)


@shared_task(
    bind=True,
    name="research.technical",
    soft_time_limit=settings.RESEARCH_TECHNICAL_SOFT_SECONDS,
    time_limit=settings.RESEARCH_TECHNICAL_HARD_SECONDS,
)
def technical(self: Task[Any, Any], day: str) -> str:
    """The session's technical list and the fills before it; a failure warns and is never retried.

    The next morning catches up what is missing. A busy lock gives way at once, since a retry
    would land behind the monthly retrain.
    """
    if not settings.RESEARCH_SCHEDULE_ENABLED:
        return "disabled"
    session = date.fromisoformat(day)
    try:
        return _listing(session, worker_processes(self))
    except Exception as error:
        logger.error("research technical %s failed: %s", day, error)
        return _refuse(LIST_CHECK, session, _code(error), f"{type(error).__name__}: {error}")


def _fit_hours() -> bool:
    now = timezone.localtime().time()
    start = time.fromisoformat(settings.RESEARCH_AT["MORNING"])
    return start <= now < time.fromisoformat(settings.RESEARCH_TECHNICAL_FIT_BEFORE)


def _fit_due(session: date) -> bool:
    """Whether this month still wants a fit: the first freeze is by hand, a refusal is final."""
    models = TechnicalModel.objects
    if not models.exists():
        return False
    if models.filter(as_of__year=session.year, as_of__month=session.month).exists():
        return False
    ended = month(FIT_CHECK, session).filter(detail__reason__in=[REFUSED, SKIPPED])
    return not ended.exists()


@shared_task(
    bind=True,
    name="research.technical_fit",
    soft_time_limit=settings.RESEARCH_TECHNICAL_FIT_SOFT_SECONDS,
    time_limit=settings.RESEARCH_TECHNICAL_FIT_HARD_SECONDS,
)
def technical_fit(self: Task[Any, Any], day: str) -> str:
    """The month's technical model, first used on the next session; else the last one goes on."""
    if not settings.RESEARCH_SCHEDULE_ENABLED:
        return "disabled"
    session = date.fromisoformat(day)
    if not _fit_due(session):
        return "done"
    processes = worker_processes(self)
    if processes != 1:
        return _refuse(FIT_CHECK, session, CONCURRENT, f"worker concurrency {processes}, not 1")
    alert_dead(FIT_CHECK)
    if not _fit_hours():
        return _refuse(FIT_CHECK, session, LATE, "outside the hours a fit may start in")
    run = Run(FIT_CHECK, session, settings.RESEARCH_TECHNICAL_FIT_HARD_SECONDS)
    run.start()
    try:
        with research_lock(f"technical_fit {day}"):
            row = fit_through(session, TradingDays.from_db())
    except Exception as error:
        return run.fail(error, {"failed": day})
    return run.finish(
        {"run_id": row.run_id, "rows": row.rows, "first_signal": row.first_signal.isoformat()}
    )


def _not_queued(check: str, session: date, error: Exception) -> None:
    logger.error("%s %s not queued: %s", check, session, error)
    try:
        _refuse(check, session, NOT_QUEUED, f"{type(error).__name__}: {error}")
    except Exception as failure:
        logger.error("%s %s failed to record: %s", check, session, failure)


def queue_list(session: date) -> None:
    """Queue the session's list when a model may score it and it is missing; never raises."""
    try:
        if is_due(session):
            technical.apply_async(args=(session.isoformat(),))
    except Exception as error:
        _not_queued(LIST_CHECK, session, error)


def queue_fit(session: date) -> None:
    """Queue the monthly fit on one of the month's first sessions; never raises."""
    try:
        if not _fit_due(session):
            return
        opening = TradingDays.from_db().between(session.replace(day=1), session)
        if len(opening) > RETRAIN_WINDOW:
            said = f"no fit finished in the month's first {RETRAIN_WINDOW} sessions"
            _refuse(FIT_CHECK, session, SKIPPED, said)
        elif _fit_hours():
            technical_fit.apply_async(args=(session.isoformat(),))
    except Exception as error:
        _not_queued(FIT_CHECK, session, error)

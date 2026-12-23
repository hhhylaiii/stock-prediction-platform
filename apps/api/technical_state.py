"""Where the technical list stands: written, empty, still running, failed or out of date."""

from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from typing import Any

from django.conf import settings
from django.db.models import Min, QuerySet
from django.utils import timezone
from django.utils.dateparse import parse_date, parse_datetime

from apps.api.sessions import previous_session
from apps.etl.models import DataQualityLog
from apps.market.calendar import OutsideCalendarError, TradingDays
from apps.research.models import BookPhase, BookStatus, TechnicalBookDay, TechnicalModel
from apps.research.technical.models import TechnicalBook

MAIN_BOOK = TechnicalBook.DISCOUNTED
LIST_CHECK = "research_technical"
MORNING_CHECK = "research_morning"
STARTED = "started"
INTERRUPTED = "interrupted"
MORNING = "morning"
LIST_MISSING = "list_missing"
UNKNOWN = "error"
FAILURES = frozenset(
    {
        "timeout",
        "lock_busy",
        "model_missing",
        "model_changed",
        "concurrent",
        "late",
        "not_queued",
        "prices_incomplete",
        UNKNOWN,
    }
)
WAITED_FOR = (
    "twse.daily_price",
    "twse.dividend_event",
    "tpex.daily_price",
    "tpex.dividend_event",
    "missing_values.daily_price",
)
OWN_LIST = ("ok", "empty")


@dataclass(frozen=True)
class Standing:
    """The state of the asked or expected list, and the main book's list to show with it."""

    expected: date
    starts_on: date | None
    state: str
    reason: str | None = None
    failed_on: date | None = None
    failed_step: str | None = None
    missing: tuple[str, ...] = ()
    shown: TechnicalBookDay | None = None

    def fields(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "reason": self.reason,
            "failed_on": self.failed_on,
            "failed_step": self.failed_step,
            "missing": list(self.missing),
            "expected_date": self.expected,
            "starts_on": self.starts_on,
        }


def main_lists() -> QuerySet[TechnicalBookDay]:
    return TechnicalBookDay.objects.filter(book=MAIN_BOOK, phase=BookPhase.LIST)


def _shown(at: Standing, listed: TechnicalBookDay) -> Standing:
    written = listed.status == BookStatus.LISTED
    return replace(at, state="ok" if written else "empty", shown=listed)


def _day(value: Any) -> date | None:
    try:
        return parse_date(value) if isinstance(value, str) else None
    except ValueError:
        return None


def _waited_for(value: Any) -> tuple[str, ...]:
    """The known prices a stuck day still lacks; any other text stays in the log."""
    named = value if isinstance(value, list) else []
    return tuple(name for name in WAITED_FOR if name in named)


def _over(value: Any) -> bool:
    """Whether a run's ends_by has passed; one that cannot be read counts as passed."""
    try:
        ends = parse_datetime(value) if isinstance(value, str) else None
    except ValueError:
        ends = None
    return ends is None or timezone.is_naive(ends) or timezone.now() > ends


def _of_run(at: Standing, severity: str, detail: dict[str, Any]) -> Standing:
    """The state the list's own row tells, for a day whose list is missing."""
    if severity == DataQualityLog.Severity.INFO:
        return replace(at, state="stale", reason=LIST_MISSING)
    reason = detail.get("reason")
    if reason == STARTED and not _over(detail.get("ends_by")):
        return replace(at, state="running", reason=STARTED)
    if reason == STARTED:
        return replace(at, state="failed", reason=INTERRUPTED)
    known = reason if isinstance(reason, str) and reason in FAILURES else UNKNOWN
    return replace(
        at,
        state="failed",
        reason=known,
        failed_on=_day(detail.get("failed")),
        missing=_waited_for(detail.get("missing")),
    )


def _due_by(expected: date, calendar: TradingDays) -> datetime | None:
    """When the expected list is over for sure: the latest start plus the hard time limit.

    None when the trade day lies past the calendar, which today never is.
    """
    try:
        trade = calendar.shift(expected, 1)
    except OutsideCalendarError:
        return None
    latest = time.fromisoformat(settings.RESEARCH_TECHNICAL_BEFORE)
    start = timezone.make_aware(datetime.combine(trade, latest))
    return start + timedelta(seconds=settings.RESEARCH_TECHNICAL_HARD_SECONDS)


def _of_morning(at: Standing, detail: dict[str, Any], calendar: TradingDays) -> Standing:
    """The state without a row of the list's own; a morning only short of the US close went on."""
    if detail.get("failed") or detail.get("reason"):
        step = detail.get("failed")
        return replace(
            at, state="failed", reason=MORNING, failed_step=step if isinstance(step, str) else None
        )
    due = _due_by(at.expected, calendar)
    return replace(at, state="running" if due is None or timezone.now() < due else "stale")


def standing(calendar: TradingDays, asked: date | None = None) -> Standing:
    """The state of the asked day's list, or of the last session's before today.

    The log is read before the lists, so a list committed in between is found, not missed.
    """
    expected = previous_session(calendar)
    logs = DataQualityLog.objects.filter(date=expected, check_name__in=[LIST_CHECK, MORNING_CHECK])
    rows = {row.check_name: row for row in logs.order_by("id")}
    starts_on = TechnicalModel.objects.aggregate(first=Min("first_signal"))["first"]
    at = Standing(expected, starts_on, "missing")
    if asked is not None:
        listed = main_lists().filter(signal_date=asked).select_related("technical_run").first()
        return at if listed is None else _shown(at, listed)
    if starts_on is None or expected < starts_on:
        return replace(at, state="not_started")
    last = main_lists().select_related("technical_run").order_by("-signal_date").first()
    if last is not None and last.signal_date == expected:
        return _shown(at, last)
    at = replace(at, shown=last)
    run = rows.get(LIST_CHECK)
    if run is not None:
        return _of_run(at, run.severity, run.detail)
    morning = rows.get(MORNING_CHECK)
    return _of_morning(at, {} if morning is None else morning.detail, calendar)

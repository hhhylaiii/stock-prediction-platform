"""The technical list and shadow books, brought up to the latest closed session day by day."""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date

from django.db import transaction
from django.db.models import Max, Min
from django.utils import timezone

from apps.etl.adapters.corporate_actions import DIVIDEND_EVENT
from apps.etl.models import DataQualityLog
from apps.etl.quality import MISSING
from apps.etl.runs import covered_days
from apps.market.calendar import TradingDays
from apps.research.columns import BookPhase
from apps.research.models import TechnicalBookDay, TechnicalModel
from apps.research.technical.daybook import (
    BOOKS,
    Ahead,
    Listed,
    stored_ledger,
    write_fill,
    write_list,
)
from apps.research.technical.listing import day_signals, platform_scores
from apps.research.technical.models import TechnicalBook
from apps.research.technical.store import load, model_on

PRICE_JOBS = [
    (source, dataset) for source in ("twse", "tpex") for dataset in ("daily_price", DIVIDEND_EVENT)
]


class StuckError(RuntimeError):
    """A signal day that could not be written; its cause says why and the day kept nothing."""

    def __init__(self, signal: date) -> None:
        super().__init__(f"stuck on {signal}")
        self.signal = signal


@dataclass(frozen=True)
class Written:
    """One signal day's rows: the list, and the fill of the day before unless it was the first."""

    signal: date
    filled: date | None
    backfilled: bool
    pool: int
    scored: int


def first_signal_day() -> date | None:
    """The day the books start on; none before the first model is frozen."""
    first: date | None = TechnicalModel.objects.aggregate(first=Min("first_signal"))["first"]
    return first


def last_listed() -> date | None:
    lists = TechnicalBookDay.objects.filter(phase=BookPhase.LIST)
    last: date | None = lists.aggregate(last=Max("signal_date"))["last"]
    return last


def is_due(session: date) -> bool:
    """Whether a model may score the session and its list is still missing."""
    first, last = first_signal_day(), last_listed()
    return first is not None and first <= session and (last is None or last < session)


def written_on(signal: date) -> Written | None:
    """What a committed day wrote, read back from its rows; None when it has no list."""
    days = TechnicalBookDay.objects.filter(book=TechnicalBook.FULL)
    listed = days.filter(signal_date=signal, phase=BookPhase.LIST).first()
    if listed is None:
        return None
    filled = days.filter(trade_date=signal, phase=BookPhase.FILL).first()
    before = None if filled is None else filled.signal_date
    pool, scored = listed.pool_count or 0, listed.scored_count or 0
    return Written(signal, before, listed.backfilled, pool, scored)


def prices_complete(day: date) -> bool:
    """Whether both markets' prices and dividends landed, with neither market mostly missing."""
    emptied = DataQualityLog.objects.filter(
        date=day,
        check_name=MISSING,
        severity=DataQualityLog.Severity.ERROR,
        detail__table="daily_price",
    )
    landed = all(day in covered_days(source, dataset, [day]) for source, dataset in PRICE_JOBS)
    return landed and not emptied.exists()


def _write_day(signal: date, last: date | None, calendar: TradingDays) -> Written:
    """Fill the last list on this day's prices, then list this day, in one transaction.

    The morning's gate saw only its own session, so a day caught up is checked here.
    """
    if not prices_complete(signal):
        raise ValueError(f"the prices of {signal} are not complete")
    model = model_on(signal)
    if model is None:
        raise ValueError(f"no technical model scores {signal}")
    if last is not None and calendar.shift(signal, -1) != last:
        raise ValueError(f"the last list is of {last}, not of the session before {signal}")
    booster = load(model)
    ahead = Ahead(signal, calendar.shift(signal, 1), calendar)
    now = timezone.now()
    with transaction.atomic():
        if last is None:
            ledgers = {book: stored_ledger(book) for book in BOOKS}
        else:
            ledgers = write_fill(last, signal, calendar, now)
        platform = platform_scores(signal)
        signals = day_signals(signal, calendar, booster, platform)
        late = write_list(Listed(signals, platform.run_id, model), ledgers, ahead, now)
    scored = sum(row.rank_pct is not None for row in signals)
    return Written(signal, last, late, len(signals), scored)


def advance(session: date, calendar: TradingDays) -> Iterator[Written]:
    """Each missing signal day through session in order, committed one by one."""
    start, last = first_signal_day(), last_listed()
    if start is None:
        return
    for signal in calendar.between(start, session):
        if last is not None and signal <= last:
            continue
        try:
            written = _write_day(signal, last, calendar)
        except Exception as error:
            raise StuckError(signal) from error
        last = signal
        yield written

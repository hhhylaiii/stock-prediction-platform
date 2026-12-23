"""When a held position leaves the shadow book (technical prereg section 4)."""

from dataclasses import dataclass
from enum import StrEnum

from apps.research.technical.fills import Bar, Fill, exit_fill, missed_stop

CHECK_EVERY = 5
CAP = 20
KEEP_AT = 0.90
STOP_ATRS = 3.0
TARGET_ATRS = 6.0


class Reason(StrEnum):
    """GAP is a stop the open was already at or under."""

    STOP = "stop"
    GAP = "gap"
    CHECK = "check"
    CAP = "cap"
    DELISTED = "delisted"


@dataclass(frozen=True)
class Outcome:
    """A session's result: a fill, a sale still owed, or neither when the position stays."""

    fill: Fill | None = None
    reason: Reason | None = None

    @property
    def waiting(self) -> bool:
        return self.fill is None and self.reason is not None


def stop_price(entry: float, atr: float) -> float:
    return entry - STOP_ATRS * atr


def target_price(entry: float, atr: float) -> float:
    """A line on the chart; nothing is ever sold at it."""
    return entry + TARGET_ATRS * atr


def until_check(age: int, deferred: bool) -> int:
    """Sessions from a trade day to the next check of a position that old on it."""
    return 1 if deferred else CHECK_EVERY - age % CHECK_EVERY


def open_order(age: int, checking: bool, pct: float) -> Reason | None:
    """Why the open sells, from the sessions held and the percentile of the day before, or None.

    checking marks a day the score is looked at; a missing percentile is NaN and leaves.
    """
    if age >= CAP:
        return Reason.CAP
    if checking and not pct >= KEEP_AT:
        return Reason.CHECK
    return None


def session(bar: Bar, stop: float | None, order: Reason | None) -> Outcome:
    """One session of a position; order is today's reason to sell or the one still owed."""
    fill = exit_fill(bar, stop, leaving=order is not None)
    if fill is not None and fill.stopped:
        return Outcome(fill, Reason.GAP if fill.at_open else Reason.STOP)
    if fill is not None:
        return Outcome(fill, order)
    if order is None and missed_stop(bar, stop):
        return Outcome(reason=Reason.STOP)
    return Outcome(reason=order)

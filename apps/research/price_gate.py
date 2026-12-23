"""Whether a past session's prices all landed; the morning's gate looks at its own session only."""

from datetime import date

from apps.etl.adapters.corporate_actions import DIVIDEND_EVENT
from apps.etl.models import DataQualityLog
from apps.etl.quality import MISSING
from apps.etl.runs import covered_days

DAILY_PRICE = "daily_price"
PRICE_JOBS = [
    (source, dataset) for source in ("twse", "tpex") for dataset in (DAILY_PRICE, DIVIDEND_EVENT)
]
PRICES_INCOMPLETE = "prices_incomplete"
MOSTLY_MISSING = f"{MISSING}.{DAILY_PRICE}"


class IncompletePricesError(RuntimeError):
    """A session whose prices or dividends did not all land; missing names what to fetch."""

    def __init__(self, day: date, missing: list[str]) -> None:
        super().__init__(f"the prices of {day} are not complete: {', '.join(missing)}")
        self.missing = missing


def missing_prices(day: date) -> list[str]:
    """The jobs that never covered the day, then the quality check that found too few prices."""
    missing = [
        f"{source}.{dataset}"
        for source, dataset in PRICE_JOBS
        if day not in covered_days(source, dataset, [day])
    ]
    short = DataQualityLog.objects.filter(
        date=day,
        check_name=MISSING,
        severity=DataQualityLog.Severity.ERROR,
        detail__table=DAILY_PRICE,
    )
    return [*missing, MOSTLY_MISSING] if short.exists() else missing


def require_prices(day: date) -> None:
    missing = missing_prices(day)
    if missing:
        raise IncompletePricesError(day, missing)

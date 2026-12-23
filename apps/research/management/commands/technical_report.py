"""Read-only technical books beside H70/N30 begun the same day (technical prereg section 6)."""

import math
from typing import Any

from django.core.management.base import BaseCommand, CommandError
from django.db import connection, transaction

from apps.market.calendar import CalendarError, TradingDays
from apps.research.shadow import RULE
from apps.research.technical.compare import (
    INDEX,
    ORDER,
    SAMPLE_DAYS,
    Comparison,
    compare,
    gap,
    spans,
    table,
)
from apps.research.technical.costs import DISCOUNTED

TITLES = {
    costs.name: f"{costs.name}: fees {costs.buy_fee:.4%} in, {costs.sell_fee:.4%} out, "
    f"{costs.ticks} tick of slippage{' (main)' if costs is DISCOUNTED else ''}"
    for costs in ORDER
}


def _count(value: float) -> str:
    return "-" if math.isnan(value) else f"{value:.0f}"


class Command(BaseCommand):
    help = (
        "Read-only: the technical books' live record, H70/N30 begun the same day at the same "
        "costs and TAIEX_TR. No options: neither rules nor dates can be chosen."
    )

    def handle(self, *args: Any, **options: Any) -> None:
        try:
            with transaction.atomic():
                with connection.cursor() as cursor:
                    cursor.execute("SET TRANSACTION READ ONLY")
                found = compare(TradingDays.from_db())
        except (ValueError, CalendarError) as error:
            raise CommandError(str(error)) from error
        for count in spans(len(found.days) - 1):
            self._span(found, count)

    def _span(self, found: Comparison, count: int) -> None:
        days = found.days
        self.stdout.write(
            f"{count} trade days, 1.0 at the close of {days[0]}, valued through {days[count]}"
        )
        if count < SAMPLE_DAYS:
            self.stdout.write(
                f"under {SAMPLE_DAYS} trade days: no annual return, yearly turnover or t yet, "
                "and nothing to conclude"
            )
        if found.index is None:
            self.stdout.write(f"{INDEX} has no close on {days[0]}; left out")
        for ledger, title in TITLES.items():
            shown = table(found, ledger, count)
            apart = gap(found, ledger, count)
            t = "-" if count < SAMPLE_DAYS else f"{apart['t']:.2f}"
            self.stdout.write(f"\n{title}")
            whole = dict.fromkeys(["sales", "stops"], _count)
            self.stdout.write(
                shown.to_string(float_format="{:.2f}".format, na_rep="-", formatters=whole)
            )
            self.stdout.write(
                f"daily net return less {RULE.name}: sum {apart['sum']:.2f}%, "
                f"mean {apart['mean']:.4f}%, Newey-West t {t}"
            )
        self.stdout.write("")

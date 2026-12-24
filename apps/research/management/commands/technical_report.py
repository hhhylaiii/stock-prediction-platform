"""Read-only technical books beside H70/N30 begun the same day (technical prereg section 6)."""

import math
from typing import Any

from django.core.management.base import BaseCommand, CommandError
from django.db import connection, transaction

from apps.market.calendar import CalendarError, TradingDays
from apps.research.shadow import RULE
from apps.research.technical.compare import (
    INDEX,
    MAIN_BOOK,
    ORDER,
    SAMPLE_DAYS,
    TECHNICAL,
    Comparison,
    compare,
    gap,
    index_line,
    over_index,
    spans,
    table,
)
from apps.research.technical.costs import DISCOUNTED
from apps.research.technical.signal_ic import SignalIC, signal_ic

TITLES = {
    costs.name: f"{costs.name}: fees {costs.buy_fee:.4%} in, {costs.sell_fee:.4%} out, "
    f"{costs.ticks} tick of slippage{' (main)' if costs is DISCOUNTED else ''}"
    for costs in ORDER
}

TABLE_NOTE = (
    "return, annual, drawdown and win_rate in %, turnover in times a year; return is compounded "
    "from the first close.\nThe lines under each table sum the daily differences: they are not one "
    f"return less the other.\nThe prereg names no method for the difference from {INDEX}: this one "
    "was chosen on 2026-12-23,\nbefore the first list"
)
IC_NOTE = (
    "daily rank IC of the stored scores against the technical model's own target, within the "
    "day's pool:\nbought at the adjusted open of t+1, sold at the first sellable open from t+6 "
    "to t+11, else t+11's close;\nstocks that could not be bought at t+1 are left out. The prereg "
    "asks for this IC but names no return:\nthe target was chosen on 2026-12-23, before the first "
    "list"
)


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
                calendar = TradingDays.from_db()
                found = compare(calendar)
                ic = signal_ic(calendar, found.days)
        except (ValueError, CalendarError) as error:
            raise CommandError(str(error)) from error
        if found.unlisted is not None:
            self.stdout.write(
                f"{MAIN_BOOK} has no list for {found.unlisted}, so nothing is compared after that "
                "close; run again once its book has caught up"
            )
        for count in spans(len(found.days) - 1):
            self._span(found, count)
        self._ic(ic)

    def _ic(self, found: SignalIC) -> None:
        settled = len(found.days)
        self.stdout.write(IC_NOTE)
        if settled < SAMPLE_DAYS:
            self.stdout.write(f"{settled} settled signal days: no mean under {SAMPLE_DAYS}")
            return
        for count in spans(settled):
            self.stdout.write(
                f"{count} settled signal days, {found.days[0]} to {found.days[count - 1]}"
            )
            for name, ic in found.first(count).items():
                mean = "-" if ic.empty else f"{ic.mean():.4f}"
                self.stdout.write(f"  {name}: mean {mean} over {len(ic)} days with an IC")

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
        quiet = [str(day) for day in found.quiet if day in days[:count]]
        if quiet:
            self.stdout.write(
                f"on the signals of {', '.join(quiet)} {RULE.name} trades nothing: {MAIN_BOOK} "
                "recorded no prediction, and later ones stay unused"
            )
        self.stdout.write(TABLE_NOTE)
        indexed = index_line(found, count) is not None
        missing = [day for day in days[: count + 1] if math.isnan(found.index[day])]
        if missing:
            done = "carried over" if indexed else "left out"
            listed = ", ".join(map(str, missing))
            self.stdout.write(f"{INDEX} has no close on {listed}; {done}")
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
            if indexed:
                over = over_index(found, ledger, count)
                self.stdout.write(f"{TECHNICAL}'s daily net return less {INDEX}: sum {over:.2f}%")
        self.stdout.write("")

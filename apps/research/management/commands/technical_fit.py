"""Freeze a technical model by hand, as the first one after a deployment must be."""

from argparse import ArgumentParser
from typing import Any

from django.core.management.base import BaseCommand, CommandError

from apps.etl.management.options import required_date
from apps.market.calendar import CalendarError, TradingDays
from apps.market.models import DailyPrice
from apps.research.lock import ResearchBusyError, research_lock
from apps.research.technical.model import ModelError
from apps.research.technical.training import fit_through


class Command(BaseCommand):
    help = (
        "Fit the technical model on every row settled by --date and freeze it: a file under "
        "MODEL_DIR/technical and one technical_model row, first used on the next session. The "
        "first model starts the shadow books on that session."
    )

    def add_arguments(self, parser: ArgumentParser) -> None:
        parser.add_argument("--date", required=True, help="the latest closed session, YYYY-MM-DD")

    def handle(self, *args: Any, **options: Any) -> None:
        as_of = required_date(options["date"], "--date")
        calendar = TradingDays.from_db()
        try:
            if not calendar.is_trading_day(as_of):
                raise CommandError(f"{as_of} is not a trading day")
            if DailyPrice.objects.filter(date__gt=as_of).exists():
                raise CommandError(f"{as_of} is not the latest session with prices")
            with research_lock(f"technical_fit {as_of}"):
                row = fit_through(as_of, calendar)
        except (ModelError, ResearchBusyError, CalendarError) as error:
            raise CommandError(str(error)) from error
        self.stdout.write(
            f"{row.run_id}: {row.rows} rows {row.train_start}..{row.train_end}, "
            f"sha256 {row.sha256}, first signal {row.first_signal}"
        )

"""Read-only study of the technical short list on saved matrices (technical prereg)."""

from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from django.core.management.base import BaseCommand, CommandError

from apps.etl.management.options import required_date
from apps.research.holdout import SPEC_HOLDOUT_START
from apps.research.technical.levels import support_resistance
from apps.research.technical.pivots import Grid
from apps.research.technical.reconcile import (
    TOLERANCE,
    Prices,
    Study,
    load_study,
    reconcile,
)
from apps.research.technical.study_data import StudyDataError

RECONCILE = "reconcile"


def differing(found: Grid, stored: Prices) -> int:
    """Cells whose level is not the stored one; two gaps agree."""
    return int((~np.isclose(found, stored, rtol=0, atol=0, equal_nan=True)).sum())


class Command(BaseCommand):
    help = (
        "Read-only: replays the study's books on its matrices and compares them with the "
        "technical prereg section 7. Refuses any end in the holdout period."
    )

    def add_arguments(self, parser: ArgumentParser) -> None:
        parser.add_argument("--mode", choices=[RECONCILE], default=RECONCILE)
        parser.add_argument("--data", type=Path, required=True, help="the study's round2 folder")
        parser.add_argument("--end", required=True, help="last day of the matrices")

    def handle(self, *args: Any, **options: Any) -> None:
        end = required_date(options["end"], "--end")
        if end >= SPEC_HOLDOUT_START:
            raise CommandError(
                f"--end must be before the holdout period from {SPEC_HOLDOUT_START}, not {end}"
            )
        try:
            study, picks = load_study(Path(options["data"]), end)
        except StudyDataError as error:
            raise CommandError(str(error)) from error
        self._levels(study)
        table = reconcile(study, picks)
        with pd.option_context("display.width", 250, "display.max_columns", None):
            self.stdout.write(table.round(1).to_string(index=False))
        missed = table.loc[~table["within"], "book"].tolist()
        if missed:
            raise CommandError(f"more than {TOLERANCE} points off the prereg: {missed}")
        self.stdout.write(f"all {len(table)} rows within {TOLERANCE} points of the prereg")

    def _levels(self, study: Study) -> None:
        levels = support_resistance(
            study.highs.astype(np.float64),
            study.lows.astype(np.float64),
            study.closes.astype(np.float64),
        )
        support = differing(levels.support, study.support)
        resistance = differing(levels.resistance, study.resistance)
        self.stdout.write(
            f"levels of {study.closes.size} cells: "
            f"{support} supports and {resistance} resistances differ from the study"
        )

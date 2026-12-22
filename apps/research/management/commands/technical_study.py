"""Read-only study of the technical short list on saved matrices (technical prereg)."""

import json
import subprocess
from argparse import ArgumentParser
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from apps.etl.management.options import required_date
from apps.research.holdout import SPEC_HOLDOUT_START
from apps.research.technical.levels import support_resistance
from apps.research.technical.pivots import Grid
from apps.research.technical.reconcile import TOLERANCE, Prices, Study, load_study, reconcile
from apps.research.technical.rule_inputs import RuleInputs, load_rule_inputs
from apps.research.technical.rule_report import exits, run_books, summary, tag_report
from apps.research.technical.study_data import StudyDataError

RECONCILE, RULES = "reconcile", "rules"
PREREG = "docs/reports/technical/prereg.md"
CODE = ("apps", "config", "pyproject.toml", "uv.lock", PREREG)
DAILY_FILE, TRADES_FILE, EXITS_FILE = "daily.csv", "trades.csv", "exits.csv"
SUMMARY_FILE, TAGS_FILE = "summary.csv", "tags.json"
RESULTS = (DAILY_FILE, TRADES_FILE, EXITS_FILE, SUMMARY_FILE, TAGS_FILE)


def differing(found: Grid, stored: Prices) -> int:
    """Cells whose level is not the stored one; two gaps agree."""
    return int((~np.isclose(found, stored, rtol=0, atol=0, equal_nan=True)).sum())


def _git(*args: str) -> str:
    done = subprocess.run(  # noqa: S603
        ["git", *args],  # noqa: S607
        cwd=settings.BASE_DIR,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def provenance() -> dict[str, str]:
    """The commit that computes and the last commit of the prereg; uncommitted code is refused."""
    try:
        changed = _git("status", "--porcelain", "--", *CODE)
        prereg = _git("log", "-1", "--format=%H", "--", PREREG)
        commit = _git("rev-parse", "HEAD")
    except (OSError, subprocess.CalledProcessError) as error:
        raise CommandError(f"git cannot tell which code this is: {error}") from error
    if not prereg:
        raise CommandError(f"{PREREG} is not merged into this checkout yet")
    if changed:
        raise CommandError(f"commit the code before running the rules:\n{changed}")
    return {"commit": commit, "prereg": prereg}


class Command(BaseCommand):
    help = (
        "Read-only. reconcile replays the study's books and compares them with the technical "
        "prereg section 7; rules runs the preregistered book and writes its results to --out, "
        "which must not hold any yet. Refuses any end in the holdout period."
    )

    def add_arguments(self, parser: ArgumentParser) -> None:
        parser.add_argument("--mode", choices=[RECONCILE, RULES], default=RECONCILE)
        parser.add_argument("--data", type=Path, required=True, help="the study's round2 folder")
        parser.add_argument("--end", required=True, help="last day of the matrices")
        parser.add_argument("--out", type=Path, help="rules: the folder the results go to")

    def handle(self, *args: Any, **options: Any) -> None:
        end = required_date(options["end"], "--end")
        if end >= SPEC_HOLDOUT_START:
            raise CommandError(
                f"--end must be before the holdout period from {SPEC_HOLDOUT_START}, not {end}"
            )
        folder = Path(options["data"])
        try:
            if options["mode"] == RULES:
                self._rules(folder, end, options["out"])
            else:
                self._reconcile(folder, end)
        except StudyDataError as error:
            raise CommandError(str(error)) from error

    def _reconcile(self, folder: Path, end: date) -> None:
        study, picks = load_study(folder, end)
        self._levels(study)
        table = reconcile(study, picks)
        self._table(table)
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

    def _rules(self, folder: Path, end: date, out: str | Path | None) -> None:
        if out is None:
            raise CommandError("--out is required for the rules mode")
        out = Path(out)
        kept = [name for name in RESULTS if (out / name).exists()]
        if kept:
            raise CommandError(f"{out} already holds {', '.join(kept)}; results are never replaced")
        source = provenance()
        self._write(load_rule_inputs(folder, end), out, source)

    def _write(self, inputs: RuleInputs, out: Path, source: dict[str, str]) -> None:
        books = run_books(inputs)
        report = {**source, **tag_report(inputs)}
        out.mkdir(parents=True, exist_ok=True)
        table = summary(books, inputs)
        frames = {
            DAILY_FILE: books.daily,
            TRADES_FILE: books.trades,
            EXITS_FILE: exits(books.trades),
            SUMMARY_FILE: table,
        }
        for name, frame in frames.items():
            frame.to_csv(out / name, index=False, float_format="%.17g")
        (out / TAGS_FILE).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        days = inputs.quotes.days
        self.stdout.write(f"signals {days[0]}..{days[-2]}, valued to {days[-1]}, {source}")
        self._table(table)
        self.stdout.write(f"wrote {', '.join(RESULTS)} to {out}")

    def _table(self, table: pd.DataFrame) -> None:
        with pd.option_context("display.width", 250, "display.max_columns", None):
            self.stdout.write(table.round(1).to_string(index=False))

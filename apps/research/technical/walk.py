"""Yearly walk-forward scores of the technical model, never past 2024 (technical/prereg.md §2.4)."""

from collections.abc import Iterator, Sequence
from datetime import date

import numpy as np
import pandas as pd

from apps.research.metrics.ic import DATE, daily_rank_ic
from apps.research.technical.features import Values
from apps.research.technical.model import ModelError, Rows, fit, score
from apps.research.technical.targets import SETTLE_DAYS, Dates

LAST_DAY = date(2024, 12, 31)


def last_training_day(days: Dates, first_scored: int) -> date:
    """The last signal day whose target is settled by the first scored day."""
    if first_scored < SETTLE_DAYS:
        raise ModelError("no target is settled before the first scored day")
    chosen: date = days[first_scored - SETTLE_DAYS].astype("datetime64[D]").item()
    return chosen


def _refuse_later(days: Dates, dates: Dates, target: Values) -> None:
    """A target on one of the last SETTLE_DAYS days was settled on prices after them."""
    seen = np.append(days, dates)
    if (seen > np.datetime64(LAST_DAY)).any():
        raise ModelError(f"evaluation reads no day after {LAST_DAY}, not {seen.max()}")
    if np.isfinite(target[dates >= days[-SETTLE_DAYS:].min()]).any():
        raise ModelError("a target was settled on prices after the given days")


def yearly_scores(rows: Rows, days: Dates, years: Sequence[int]) -> Iterator[tuple[int, Values]]:
    """Each year with the scores of its rows from a model fit on the settled rows before it."""
    _refuse_later(days, rows.dates, rows.target)
    of_day = days.astype("datetime64[Y]").astype(int) + 1970
    of_row = rows.dates.astype("datetime64[Y]").astype(int) + 1970
    for year in years:
        found = np.flatnonzero(of_day == year)
        if not len(found):
            raise ModelError(f"no trading day in {year}")
        model = fit(rows.training(last_training_day(days, int(found[0]))))
        yield year, score(model, rows.features[of_row == year])


def rank_ic(days: Dates, dates: Dates, scores: Values, target: Values) -> pd.Series:
    """The platform's daily rank IC, on targets settled within the given days up to 2024."""
    _refuse_later(days, dates, target)
    frame = pd.DataFrame({DATE: dates, "score": scores, "target": target})
    return daily_rank_ic(frame, "score", "target")

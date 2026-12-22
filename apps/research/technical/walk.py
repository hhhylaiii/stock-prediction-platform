"""Yearly walk-forward scores of the technical model, never past 2024 (technical/prereg.md §2.4)."""

from collections.abc import Iterator, Sequence
from datetime import date

import numpy as np
import pandas as pd

from apps.research.technical.features import Values
from apps.research.technical.model import ModelError, Rows, fit, score
from apps.research.technical.targets import SETTLE_DAYS, Dates

FIRST_YEAR = 2014
LAST_DAY = date(2024, 12, 31)


def last_training_day(days: Dates, first_scored: int) -> date:
    """The last signal day whose target is settled by the first scored day."""
    if first_scored < SETTLE_DAYS:
        raise ModelError("no target is settled before the first scored day")
    chosen: date = days[first_scored - SETTLE_DAYS].astype("datetime64[D]").item()
    return chosen


def yearly_scores(rows: Rows, days: Dates, years: Sequence[int]) -> Iterator[tuple[int, Values]]:
    """Each year with the scores of its rows from a model fit on the settled rows before it."""
    if len(days) and days[-1] > np.datetime64(LAST_DAY):
        raise ModelError(f"evaluation reads no day after {LAST_DAY}, not {days[-1]}")
    of_day = days.astype("datetime64[Y]").astype(int) + 1970
    of_row = rows.dates.astype("datetime64[Y]").astype(int) + 1970
    for year in years:
        found = np.flatnonzero(of_day == year)
        if not len(found):
            raise ModelError(f"no trading day in {year}")
        model = fit(rows.training(last_training_day(days, int(found[0]))))
        yield year, score(model, rows.features[of_row == year])


def daily_rank_ic(dates: Dates, scores: Values, target: Values) -> pd.Series:
    """Each day's rank correlation of score and target over the rows that have both."""
    known = np.isfinite(scores) & np.isfinite(target)
    frame = pd.DataFrame({"score": scores[known], "target": target[known]})
    keys = dates[known]
    ranked = frame.groupby(keys).rank()
    centred = ranked - ranked.groupby(keys).transform("mean")
    products = pd.DataFrame(
        {
            "both": centred["score"] * centred["target"],
            "score": centred["score"] ** 2,
            "target": centred["target"] ** 2,
        }
    )
    total = products.groupby(keys).sum()
    return total["both"] / np.sqrt(total["score"] * total["target"])

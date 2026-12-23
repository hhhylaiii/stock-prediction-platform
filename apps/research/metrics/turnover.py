"""A book's yearly turnover, one rule for every report and page."""

import numpy as np
import numpy.typing as npt

Values = npt.NDArray[np.float64]


def yearly_turnover(traded: Values, value: Values, year_days: int) -> float:
    """Mean of each day's buys and sells over the day before's value, halved, times a year.

    The first row is the start: its value is the base of the second and its trades do not count.
    """
    daily = traded[1:] / value[:-1] / 2
    return float(daily.mean() * year_days)

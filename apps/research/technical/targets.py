"""The technical model's target (technical/prereg.md §2.2) on day-by-listing grids."""

import numpy as np
import numpy.typing as npt
import pandas as pd

from apps.research.technical.features import Values

Mask = npt.NDArray[np.bool_]

ENTRY_DAYS = 1
EXIT_DAYS = 6
WAIT_DAYS = 5
SETTLE_DAYS = EXIT_DAYS + WAIT_DAYS


def _ahead(values: npt.NDArray[np.generic], days: int) -> npt.NDArray[np.generic]:
    """The rows `days` later, for the signal days whose target can be settled."""
    return values[days : len(values) - SETTLE_DAYS + days]


def forward_returns(open_: Values, close: Values, sellable: Mask) -> Values:
    """Next open to the first sellable open from t+6 to t+11, else that last day's close.

    The grids carry the last close over days without a trade. Unsettled days are NaN.
    """
    result = np.full(open_.shape, np.nan)
    settled = len(open_) - SETTLE_DAYS
    if settled <= 0:
        return result
    price = _ahead(close, SETTLE_DAYS).astype("float64")
    for days in range(SETTLE_DAYS, EXIT_DAYS - 1, -1):
        price = np.where(_ahead(sellable, days), _ahead(open_, days), price)
    result[:settled] = price / _ahead(open_, ENTRY_DAYS) - 1
    return result


def buyable_next(traded: Mask, limit_up_open: Mask) -> Mask:
    """Signal days whose next session trades and does not open at the limit; the last is False."""
    result = np.zeros(traded.shape, dtype=bool)
    result[:-1] = traded[1:] & ~limit_up_open[1:]
    return result


def target_percentiles(returns: Values, pool: Mask, buyable: Mask) -> Values:
    """Each day's percentile of the return among the pool's buyable listings, NaN elsewhere."""
    ranked = pd.DataFrame(np.where(pool & buyable, returns, np.nan)).rank(axis=1, pct=True)
    percentiles: Values = ranked.to_numpy(dtype="float64")
    return percentiles

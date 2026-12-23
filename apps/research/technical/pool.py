"""Candidate pool rows of the technical model from the universe panel (technical/prereg.md §1–2)."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from apps.research.technical.features import (
    FEATURES,
    Bars,
    Values,
    filled_bars,
    score_features,
)
from apps.research.technical.model import Matrix, ModelError, Rows
from apps.research.technical.targets import (
    Dates,
    Mask,
    buyable_next,
    forward_returns,
    target_percentiles,
)

MIN_MEDIAN_TURNOVER = 50_000_000
MIN_CLOSE = 10
LOCK_SLACK = 1.0001
PRICES = ("adj_open", "adj_high", "adj_low", "adj_close")

Levels = Callable[[Values, Values, Values], tuple[Values, Values]]


@dataclass(frozen=True)
class Part:
    """Pool rows of some listings with the return each would have made, NaN when not buyable."""

    dates: Dates
    listings: npt.NDArray[np.str_]
    features: Matrix
    returns: Values


def listing_keys(panel: pd.DataFrame) -> pd.Series:
    """One name per listing; a code used again after a delisting starts a new one."""
    return panel["stock_id"] + "." + panel["segment"].astype(str)


def traded(panel: pd.DataFrame) -> pd.Series:
    return panel["close"].notna() & (panel["open"] > 0)


def pool_mask(panel: pd.DataFrame) -> pd.Series:
    """Rows a signal may pick, from what is known at that day's close."""
    return (
        panel["in_universe"]
        & traded(panel)
        & (panel["turnover_med_20d"] >= MIN_MEDIAN_TURNOVER)
        & (panel["close"] >= MIN_CLOSE)
    )


def _locked(panel: pd.DataFrame) -> pd.Series:
    """One price all day, at the lower limit."""
    limit = panel["limit_down"] * panel["adj_factor"] * LOCK_SLACK
    return (panel["adj_high"] == panel["adj_low"]) & (panel["adj_close"] <= limit)


def _grids(
    panel: pd.DataFrame, days: Dates, **more: pd.Series
) -> tuple[npt.NDArray[np.str_], dict[str, pd.DataFrame]]:
    """Each needed column as a day-by-listing frame on every given day."""
    if not (days[1:] > days[:-1]).all():
        raise ModelError("the days must be in order, each once")
    if not np.isin(panel["date"].to_numpy(dtype="datetime64[D]"), days).all():
        raise ModelError("the panel has a day that is not among the given days")
    bar = traded(panel)
    columns = {
        **{name: panel[name] for name in (*PRICES, "volume")},
        "traded": bar,
        "sellable": bar & ~_locked(panel),
        "limit_up_open": panel["limit_up_open"],
        **more,
    }
    keyed = pd.DataFrame(columns).set_index([pd.DatetimeIndex(panel["date"]), listing_keys(panel)])
    wide = {name: keyed[name].unstack().reindex(pd.DatetimeIndex(days)) for name in columns}
    return np.asarray(wide["traded"].columns, dtype=np.str_), wide


def _flags(frame: pd.DataFrame) -> Mask:
    return np.asarray(frame.eq(True), dtype=bool)


def _bars(wide: dict[str, pd.DataFrame]) -> list[Bars]:
    grids = [wide[name].to_numpy(dtype="float64") for name in (*PRICES, "volume")]
    return [filled_bars(*(grid[:, at] for grid in grids)) for at in range(grids[0].shape[1])]


def _returns(wide: dict[str, pd.DataFrame], opens: Values, closes: Values) -> Values:
    """What each signal day's purchase made; NaN when it could not be bought or is not settled."""
    return np.where(
        buyable_next(_flags(wide["traded"]), _flags(wide["limit_up_open"])),
        forward_returns(opens, closes, _flags(wide["sellable"])),
        np.nan,
    )


def settled_returns(panel: pd.DataFrame, days: Dates) -> pd.DataFrame:
    """The return behind the target of every buyable, settled day, by date and stock."""
    listings, wide = _grids(panel, days)
    bars = _bars(wide)
    opens, closes = (
        np.column_stack([getattr(b, name) for b in bars]) for name in ("open", "close")
    )
    returns = _returns(wide, opens, closes)
    rows, columns = np.nonzero(np.isfinite(returns))
    stocks = np.char.rpartition(listings, ".")[:, 0]
    return pd.DataFrame(
        {
            "date": days[rows].astype(object),
            "stock_id": stocks[columns].astype(object),
            "return": returns[rows, columns],
        }
    )


def pool_part(panel: pd.DataFrame, days: Sequence[np.datetime64] | Dates, levels: Levels) -> Part:
    """The pool rows of the panel's listings; days are every trading day the panel spans.

    `levels` gives support and resistance from high, low and close grids.
    """
    given = np.asarray(days, dtype="datetime64[D]")
    listings, wide = _grids(panel, given, pool=pool_mask(panel))
    bars = _bars(wide)
    opens, highs, lows, closes = (
        np.column_stack([getattr(bar, name) for bar in bars])
        for name in ("open", "high", "low", "close")
    )
    support, resistance = levels(highs, lows, closes)
    pool = _flags(wide["pool"])
    returns = _returns(wide, opens, closes)
    rows, columns = np.nonzero(pool.T)[::-1]
    features = np.empty((len(rows), len(FEATURES)), dtype="float32")
    for at, bar in enumerate(bars):
        chosen = columns == at
        if chosen.any():
            table = score_features(bar, support[:, at], resistance[:, at])
            features[chosen] = table.to_numpy(dtype="float32")[rows[chosen]]
    return Part(given[rows], listings[columns], features, returns[rows, columns])


def pool_rows(parts: Sequence[Part]) -> Rows:
    """Every part's rows in date, then listing order, with each day's target percentile."""
    dates = np.concatenate([part.dates for part in parts])
    listings = np.concatenate([part.listings for part in parts])
    order = np.lexsort((listings, dates))
    features = np.concatenate([part.features for part in parts])
    returns = np.concatenate([part.returns for part in parts])
    return Rows(
        dates=dates[order],
        listings=listings[order],
        features=features[order],
        target=target_percentiles(dates, returns)[order],
    )

"""The preregistered book's inputs, from five of the study's saved matrices."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from apps.research.technical.book import Quotes, combined_score
from apps.research.technical.features import atr14, filled_bars
from apps.research.technical.pivots import Grid, Mask, Rows
from apps.research.technical.setups import peer_masks, tag_masks
from apps.research.technical.study_data import (
    FIRST_YEAR,
    LIMIT_SLACK,
    StudyDataError,
    ending,
    index_levels,
    verified,
)

FLOAT32_PLACES = 7
FILES = (
    "data/m.npz",
    "data/s.npz",
    "data/ml.npy",
    "data/pred_X5_pool.npz",
    "data/delist.parquet",
    "data/index.parquet",
)
Matrix = npt.NDArray[np.float32]


@dataclass(frozen=True)
class RuleInputs:
    """Grids from the first signal day on; peers are the stocks ranked high enough for each tag.

    Platform percentiles are among the whole universe, not the pool.
    """

    quotes: Quotes
    pool: Mask
    tags: dict[str, Mask]
    peers: dict[str, Mask]
    index: pd.Series


def atr_grid(opens: Grid, high: Grid, low: Grid, close: Grid) -> Grid:
    """ATR14 of every stock, on the same filled bars as the technical features."""
    out = np.full(close.shape, np.nan)
    for k in np.flatnonzero(np.isfinite(close).any(axis=0)):
        volume = np.zeros(len(close))
        bars = filled_bars(opens[:, k], high[:, k], low[:, k], close[:, k], volume)
        out[:, k] = atr14(bars)
    return out


def settle_rows(days: pd.DatetimeIndex, stocks: list[str], delisted: pd.DataFrame) -> Rows:
    """The row after the first day on or after each delist_date; len(days) without one."""
    dates = dict(zip(delisted["stock_id"], pd.DatetimeIndex(delisted["delist_date"]), strict=True))
    rows = [
        min(int(days.searchsorted(dates[stock])) + 1, len(days)) if stock in dates else len(days)
        for stock in stocks
    ]
    return np.array(rows, dtype=np.int64)


def pool_scores(path: Path, days: pd.DatetimeIndex, keys: npt.NDArray[np.str_], pool: Mask) -> Grid:
    """The technical scores as a grid, refused unless their rows are the pool's cells in order."""
    rows, names = np.nonzero(pool)
    with np.load(path) as saved:
        same = np.array_equal(saved["day"], days.to_numpy()[rows]) and np.array_equal(
            saved["key"], keys[names]
        )
        if not same:
            raise StudyDataError(f"{path.name} does not list the pool's cells in order")
        grid = np.full(pool.shape, np.nan)
        grid[rows, names] = saved["score"]
    return grid


def _wide(matrix: Matrix) -> Grid:
    return matrix.astype(np.float64)


def load_rule_inputs(folder: Path, end: date) -> RuleInputs:
    """The checked matrices cut to the days from the first signal day through end."""
    matrices, signals, platform_path, technical_path, delist, index = verified(folder, FILES)
    platform = np.round(_wide(np.load(platform_path)), FLOAT32_PLACES)
    with np.load(signals) as saved:
        pool = saved["base"]
    with np.load(matrices) as raw:
        days = ending(pd.DatetimeIndex(raw["days"]), end)
        keys, limit_up_open = raw["keys"], raw["limit_up_open"]
        prices = [_wide(raw[f"adj_{name}"]) for name in ("open", "high", "low", "close")]
        factor, volume = _wide(raw["adj_factor"]), _wide(raw["volume"])
        limit_down = _wide(raw["limit_down"]) * factor * LIMIT_SLACK
    first = int(np.argmax(days.year >= FIRST_YEAR))
    opens, highs, lows, closes = prices
    technical = pool_scores(technical_path, days, keys, pool)
    codes = [key.partition(".")[0] for key in keys]
    quotes = Quotes(
        days=[day.date() for day in days[first:]],
        stocks=keys.tolist(),
        opens=opens[first:],
        highs=highs[first:],
        lows=lows[first:],
        closes=closes[first:],
        factor=factor[first:],
        atr=atr_grid(opens, highs, lows, closes)[first:],
        score=combined_score(platform[first:], technical[first:], pool[first:]),
        limit_up_open=limit_up_open[first:],
        limit_down_open=(opens <= limit_down)[first:],
        limit_down_close=(closes <= limit_down)[first:],
        delisted=settle_rows(days[first:], codes, pd.read_parquet(delist)),
    )
    halted = ~(np.isfinite(closes) & (np.nan_to_num(opens) > 0))
    shown, moved = np.where(halted, np.nan, closes), np.where(halted, 0.0, volume)
    tags = {name: mask[first:] for name, mask in tag_masks(shown, moved, platform).items()}
    levels = pd.Series(index_levels(index, days), index=days).iloc[first:]
    return RuleInputs(quotes, pool[first:], tags, peer_masks(platform[first:]), levels)

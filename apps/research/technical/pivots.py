"""Turning points of day by stock price grids, known once the bars on their right have closed."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view

SIDE = 5
WINDOW = 2 * SIDE + 1
KEPT = 8
SPACING = 3
NEVER = -10_000
Grid = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]
Rows = npt.NDArray[np.int64]


@dataclass(frozen=True)
class Turns:
    """Each stock's latest turning prices and the rows they stand on, newest first."""

    prices: Grid
    rows: Rows


def confirmed_lows(lows: Grid) -> Mask:
    """Rows whose close confirms the low SIDE rows back as the lowest of its window."""
    found = np.zeros(lows.shape, dtype=bool)
    if len(lows) >= WINDOW:
        floor = sliding_window_view(lows, WINDOW, axis=0).min(axis=-1)
        found[WINDOW - 1 :] = lows[SIDE:-SIDE] <= floor
    return found


def recent_lows(lows: Grid) -> Iterator[Turns]:
    """The KEPT latest lows known on each row; one within SPACING of the last is dropped.

    Highs are the lows of the negated grid.
    """
    names = lows.shape[1]
    turns = Turns(np.full((names, KEPT), np.nan), np.full((names, KEPT), NEVER, dtype=np.int64))
    for row, confirmed in enumerate(confirmed_lows(lows)):
        at = row - SIDE
        taken = confirmed & (at - turns.rows[:, 0] >= SPACING)
        if taken.any():
            prices = np.column_stack([lows[at], turns.prices[:, :-1]])
            rows = np.column_stack([np.full(names, at), turns.rows[:, :-1]])
            chosen = taken[:, None]
            turns = Turns(
                np.where(chosen, prices, turns.prices), np.where(chosen, rows, turns.rows)
            )
        yield turns

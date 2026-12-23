import numpy as np

from apps.research.technical.levels import carry, support_resistance
from apps.research.technical.pivots import NEVER, SIDE
from tests.research.test_technical_pivots import column, valley, walk


def test_each_level_names_the_bar_it_turned_on() -> None:
    low, high = valley(30, at=8), 210.0 - valley(30, at=15)
    levels = support_resistance(high, low, np.full((30, 1), 100.0))
    assert levels.support_row[:, 0].tolist() == [NEVER] * (8 + SIDE) + [8] * (22 - SIDE)
    assert levels.resistance_row[:, 0].tolist() == [NEVER] * (15 + SIDE) + [15] * (15 - SIDE)


def test_a_level_reached_twice_names_the_later_bar() -> None:
    low = column(*(95.0 + abs(k % 12 - 6) for k in range(30)))
    levels = support_resistance(low + 50, low, np.full(low.shape, 100.0))
    assert (levels.support[-1, 0], levels.support_row[-1, 0]) == (95.0, 18)


def test_the_named_bar_holds_the_price_of_the_level() -> None:
    high, low, close = walk()
    levels = support_resistance(high, low, close)
    known = np.isfinite(levels.support)
    assert known.any()
    np.testing.assert_array_equal(known, levels.support_row != NEVER)
    lows = np.where(np.isnan(low), carry(close), low)
    rows, stocks = np.nonzero(known)
    turned = levels.support_row[rows, stocks]
    np.testing.assert_array_equal(lows[turned, stocks], levels.support[rows, stocks])
    assert (rows - turned >= SIDE).all()

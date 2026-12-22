import numpy as np
import pytest

from apps.research.technical.levels import LOOKBACK, Levels, support_resistance
from apps.research.technical.pivots import KEPT, SIDE, SPACING, Grid, confirmed_lows, recent_lows

NAN = np.nan


def column(*values: float) -> Grid:
    return np.array(values, dtype=np.float64)[:, None]


def valley(length: int, at: int, depth: float = 5.0) -> Grid:
    """Prices rising away from one low on both sides."""
    return column(*(100.0 - depth + abs(k - at) for k in range(length)))


def walk(days: int = 400, names: int = 6, seed: int = 1) -> tuple[Grid, Grid, Grid]:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (days, names)), axis=0))
    spread = close * rng.uniform(0.002, 0.02, (days, names))
    high, low = close + spread, close - spread
    halted = rng.random((days, names)) < 0.03
    halted[:, 0] |= np.arange(days) < 50
    return tuple(np.where(halted, NAN, grid) for grid in (high, low, close))  # type: ignore[return-value]


def test_a_low_is_known_only_after_five_bars_on_its_right() -> None:
    found = confirmed_lows(valley(20, at=8))
    assert np.flatnonzero(found[:, 0]).tolist() == [8 + SIDE]


def test_a_lower_bar_on_the_right_cancels_the_low() -> None:
    lows = valley(20, at=8)
    lows[13] = 90.0
    assert not confirmed_lows(lows)[8 + SIDE, 0]


def test_fewer_bars_than_a_window_confirm_nothing() -> None:
    assert not confirmed_lows(valley(2 * SIDE, at=5)).any()


def test_equal_lows_count_and_close_ones_are_dropped() -> None:
    kept = list(recent_lows(np.full((60, 1), 50.0)))[-1]
    rows = kept.rows[0]
    assert len(rows) == KEPT
    assert np.diff(rows).tolist() == [-SPACING] * (KEPT - 1)


def test_equal_lows_of_a_long_halt_are_spaced_from_the_last_kept_one() -> None:
    before = 80.0
    lows = column(*[90.0, 88.0, 86.0, 84.0, 82.0], *[before] * 16, *[85.0 + k for k in range(8)])
    kept = list(recent_lows(lows))[-1]
    assert kept.rows[0][:6].tolist() == [20, 17, 14, 11, 8, 5]
    close = np.where(np.arange(len(lows))[:, None] < 6, lows, NAN)
    close[21:] = lows[21:]
    levels = support_resistance(close + 1, close, close)
    assert levels.support[-1, 0] == before


def test_only_the_latest_turns_are_kept() -> None:
    days = 12 * (KEPT + 2)
    lows = column(*(100.0 + k // 12 + abs(k % 12 - 6) for k in range(days)))
    kept = list(recent_lows(lows))[-1]
    assert kept.prices[0].tolist() == [109.0 - k for k in range(KEPT)]


def test_support_and_resistance_are_the_nearest_turns_around_the_close() -> None:
    low = valley(30, at=8)
    high = 210.0 - valley(30, at=15)
    close = np.full((30, 1), 100.0)
    levels = support_resistance(high, low, close)
    assert np.isnan(levels.support[8 + SIDE - 1, 0])
    assert levels.support[8 + SIDE, 0] == 95.0
    assert np.isnan(levels.resistance[15 + SIDE - 1, 0])
    assert levels.resistance[15 + SIDE, 0] == 115.0


@pytest.mark.parametrize(("close", "support"), [(95.0, 95.0), (94.99, NAN)])
def test_a_low_equal_to_the_close_is_support(close: float, support: float) -> None:
    low = valley(20, at=8)
    levels = support_resistance(low + 50, low, np.full((20, 1), close))
    np.testing.assert_equal(levels.support[-1, 0], support)


@pytest.mark.parametrize(("close", "resistance"), [(114.99, 115.0), (115.0, NAN)])
def test_a_high_equal_to_the_close_is_not_resistance(close: float, resistance: float) -> None:
    high = 210.0 - valley(20, at=8)
    levels = support_resistance(high, high - 50, np.full((20, 1), close))
    np.testing.assert_equal(levels.resistance[-1, 0], resistance)


def test_a_turn_expires_after_the_lookback() -> None:
    low = valley(8 + LOOKBACK + 2, at=8)
    levels = support_resistance(low + 1000, low, np.full(low.shape, 100.0))
    assert levels.support[8 + LOOKBACK, 0] == 95.0
    assert np.isnan(levels.support[8 + LOOKBACK + 1, 0])


@pytest.mark.parametrize("last", [60, 200, 333])
def test_later_bars_never_change_a_level(last: int) -> None:
    high, low, close = walk()
    whole = support_resistance(high, low, close)
    cut = support_resistance(high[: last + 1], low[: last + 1], close[: last + 1])
    np.testing.assert_array_equal(cut.support, whole.support[: last + 1])
    np.testing.assert_array_equal(cut.resistance, whole.resistance[: last + 1])
    assert np.isfinite(cut.support[-1]).any()
    assert np.isfinite(cut.resistance[-1]).any()


def test_changing_the_last_bar_changes_its_levels() -> None:
    high, low, close = walk()
    before = support_resistance(high, low, close)
    close[-1] *= 3
    high[-1] *= 3
    after = support_resistance(high, low, close)
    assert not np.array_equal(before.resistance[-1], after.resistance[-1], equal_nan=True)
    np.testing.assert_array_equal(before.resistance[:-1], after.resistance[:-1])


def test_a_day_without_a_bar_stands_at_the_last_close() -> None:
    high, low, close = walk()
    filled = [grid.copy() for grid in (high, low, close)]
    for day in range(1, len(close)):
        empty = np.isnan(filled[2][day])
        for grid in filled[:2]:
            grid[day] = np.where(empty, filled[2][day - 1], grid[day])
        filled[2][day] = np.where(empty, filled[2][day - 1], filled[2][day])
    expected: Levels = support_resistance(*filled)
    levels = support_resistance(high, low, close)
    np.testing.assert_array_equal(levels.support, expected.support)
    np.testing.assert_array_equal(levels.resistance, expected.resistance)

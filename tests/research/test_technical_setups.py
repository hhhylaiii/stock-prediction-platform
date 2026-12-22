import numpy as np
import pytest

from apps.research.technical.pivots import Grid
from apps.research.technical.setups import LONG_BLACK, PULLBACK, VOLUME_SURGE, tag_masks

DAYS = 80


def rising(last: list[float]) -> Grid:
    """Closes rising half a percent a day, then the given daily returns."""
    steps = np.array([0.005] * (DAYS - len(last)) + last)
    return (100 * np.cumprod(1 + steps))[:, None]


def last_day(
    returns: list[float], volume: float = 1000.0, pct: float = 1.0, quiet: float = 1000.0
) -> dict[str, bool]:
    close = rising(returns)
    volumes = np.full(close.shape, quiet)
    volumes[-1] = volume
    masks = tag_masks(close, volumes, np.full(close.shape, pct))
    return {name: bool(mask[-1, 0]) for name, mask in masks.items()}


@pytest.mark.parametrize(("change", "tagged"), [(-0.051, True), (-0.049, False)])
def test_long_black_is_a_day_under_minus_five_percent(change: float, tagged: bool) -> None:
    assert last_day([change])[LONG_BLACK] is tagged


@pytest.mark.parametrize(("change", "tagged"), [(-0.018, True), (-0.015, False)])
def test_pullback_is_three_days_down_five_percent_in_an_uptrend(
    change: float, tagged: bool
) -> None:
    assert last_day([change] * 3)[PULLBACK] is tagged


def pulled_back(before: list[float]) -> bool:
    """Whether 50 days at 100 that end in a six percent fall are a pullback after those closes."""
    close = np.array([*before, *[100.0] * 47, 98.0, 96.0, 94.0])[:, None]
    masks = tag_masks(close, np.ones(close.shape), np.ones(close.shape))
    return bool(masks[PULLBACK][-1, 0])


def test_a_pullback_needs_the_sixty_day_average_above_its_value_five_days_ago() -> None:
    assert pulled_back([10.0] * 30)
    assert pulled_back([*[10.0] * 19, 200.0, *[10.0] * 10])
    assert not pulled_back([*[10.0] * 15, *[200.0] * 5, *[10.0] * 10])


def test_a_fall_through_the_sixty_day_average_is_no_pullback() -> None:
    assert not last_day([-0.09] * 3)[PULLBACK]


@pytest.mark.parametrize(
    ("change", "volume", "tagged"),
    [(0.021, 2001.0, True), (0.019, 2001.0, False), (0.021, 2000.0, False)],
)
def test_a_surge_doubles_the_volume_of_the_twenty_days_before(
    change: float, volume: float, tagged: bool
) -> None:
    assert last_day([change], volume)[VOLUME_SURGE] is tagged


@pytest.mark.parametrize(("volume", "tagged"), [(4001.0, True), (3999.0, False)])
def test_the_usual_volume_is_the_mean_of_all_twenty_days(volume: float, tagged: bool) -> None:
    close = rising([0.03])
    volumes = np.array([*[1000.0] * (DAYS - 21), *[3000.0] * 10, *[1000.0] * 10, volume])[:, None]
    masks = tag_masks(close, volumes, np.ones(close.shape))
    assert bool(masks[VOLUME_SURGE][-1, 0]) is tagged


@pytest.mark.parametrize(
    ("name", "returns", "at"),
    [(LONG_BLACK, [-0.06], 0.90), (PULLBACK, [-0.02] * 3, 0.90), (VOLUME_SURGE, [0.03], 0.70)],
)
def test_each_tag_needs_its_platform_percentile(name: str, returns: list[float], at: float) -> None:
    assert last_day(returns, 3000.0, at)[name]
    assert not last_day(returns, 3000.0, at - 0.001)[name]
    assert not last_day(returns, 3000.0, np.nan)[name]


def test_a_day_without_a_bar_counts_as_no_volume() -> None:
    close = rising([0.03])
    volume = np.full(close.shape, 1000.0)
    volume[-1] = 1950.0
    pct = np.ones(close.shape)
    assert not tag_masks(close, volume, pct)[VOLUME_SURGE][-1, 0]
    close[-10], volume[-10] = np.nan, np.nan
    assert tag_masks(close, volume, pct)[VOLUME_SURGE][-1, 0]

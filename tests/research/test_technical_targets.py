import math

import numpy as np
import pytest

from apps.research.technical.features import Values
from apps.research.technical.targets import (
    SETTLE_DAYS,
    Mask,
    buyable_next,
    forward_returns,
    target_percentiles,
)

DAYS = 30


def grids(listings: int = 1) -> tuple[Values, Values, Mask]:
    """Opens of 100 + day, closes half a point higher, every day sellable."""
    days = np.arange(DAYS, dtype="float64")[:, None]
    open_ = np.repeat(100 + days, listings, axis=1)
    return open_, open_ + 0.5, np.ones(open_.shape, dtype=bool)


def test_the_return_runs_from_the_next_open_to_the_sixth_open() -> None:
    returns = forward_returns(*grids())

    assert returns[3, 0] == pytest.approx(109 / 104 - 1)


@pytest.mark.parametrize("blocked", range(6))
def test_an_unsellable_exit_waits_for_the_first_day_it_can_sell(blocked: int) -> None:
    open_, close, sellable = grids()
    sellable[9 : 9 + blocked] = False

    returns = forward_returns(open_, close, sellable)

    assert returns[3, 0] == pytest.approx((109 + blocked) / 104 - 1)


def test_after_five_more_days_the_last_close_is_the_price() -> None:
    open_, close, sellable = grids()
    sellable[9:15] = False

    assert forward_returns(open_, close, sellable)[3, 0] == pytest.approx(114.5 / 104 - 1)


def test_a_block_before_the_sixth_day_changes_nothing() -> None:
    open_, close, sellable = grids()
    sellable[4:9] = False

    assert forward_returns(open_, close, sellable)[3, 0] == pytest.approx(109 / 104 - 1)


def test_only_days_whose_whole_wait_has_passed_are_settled() -> None:
    returns = forward_returns(*grids())

    assert np.isfinite(returns[: DAYS - SETTLE_DAYS]).all()
    assert np.isnan(returns[DAYS - SETTLE_DAYS :]).all()


@pytest.mark.parametrize("length", [0, 5, SETTLE_DAYS])
def test_a_history_too_short_to_settle_has_no_return(length: int) -> None:
    open_, close, sellable = grids()

    returns = forward_returns(open_[:length], close[:length], sellable[:length])

    assert returns.shape == (length, 1)
    assert np.isnan(returns).all()


def test_later_bars_never_change_a_settled_return() -> None:
    open_, close, sellable = grids()
    known = forward_returns(open_[:20].copy(), close[:20].copy(), sellable[:20].copy())
    open_[20:] *= 3
    sellable[20:] = False

    whole = forward_returns(open_, close, sellable)

    settled = 20 - SETTLE_DAYS
    np.testing.assert_array_equal(whole[:settled], known[:settled])


def test_buying_needs_a_trade_and_an_open_under_the_limit_on_the_next_day() -> None:
    traded = np.array([[True], [False], [True], [True], [True]])
    limit_up = np.array([[True], [False], [False], [True], [False]])

    assert buyable_next(traded, limit_up)[:, 0].tolist() == [False, True, False, True, False]


def test_percentiles_rank_each_day_among_the_listings_that_could_be_bought() -> None:
    dates = np.array(["2015-01-05"] * 4 + ["2015-01-06"] * 2, dtype="datetime64[D]")
    returns = np.array([0.01, 0.05, 0.03, math.nan, 0.09, 0.02])

    ranked = target_percentiles(dates, returns)

    assert ranked[[0, 1, 2, 4, 5]].tolist() == pytest.approx([1 / 3, 1.0, 2 / 3, 1.0, 0.5])
    assert math.isnan(ranked[3])


def test_equal_returns_share_their_average_percentile() -> None:
    dates = np.full(3, np.datetime64("2015-01-05"))

    ranked = target_percentiles(dates, np.array([0.02, 0.02, 0.01]))

    assert ranked.tolist() == pytest.approx([2.5 / 3, 2.5 / 3, 1 / 3])

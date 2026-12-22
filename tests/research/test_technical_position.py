import math

import numpy as np
import pytest

from apps.research.technical.costs import DISCOUNTED, FULL, STOP_PLACES
from apps.research.technical.fills import Bar, Fill
from apps.research.technical.position import Outcome, Reason, open_order, session, stop_price

STOP = 94.0
OPEN = Bar(100.0, 101.0, 99.0, True, False, False)
TOUCHED = Bar(100.0, 101.0, 90.0, True, False, False)
LOCKED = Bar(90.0, 90.0, 90.0, True, False, True)
HALTED = Bar(90.0, 90.0, 90.0, False, False, False)


def test_the_stop_stands_three_atrs_under_the_entry() -> None:
    assert stop_price(100.0, 2.0) == 94.0


@pytest.mark.parametrize(
    ("age", "checking", "pct", "expected"),
    [
        (5, True, 0.90, None),
        (5, True, 0.8999, Reason.CHECK),
        (5, True, math.nan, Reason.CHECK),
        (6, False, 0.10, None),
        (19, False, 0.10, None),
        (20, True, 1.0, Reason.CAP),
        (21, False, 1.0, Reason.CAP),
    ],
)
def test_open_orders(age: int, checking: bool, pct: float, expected: Reason | None) -> None:
    assert open_order(age, checking, pct) == expected


def test_a_check_on_a_locked_day_waits_and_keeps_its_reason() -> None:
    missed = session(LOCKED, STOP, Reason.CHECK)
    assert missed == Outcome(reason=Reason.CHECK)
    assert missed.waiting


def test_a_locked_day_that_touches_the_stop_owes_a_sale() -> None:
    assert session(LOCKED, STOP, None) == Outcome(reason=Reason.STOP)


@pytest.mark.parametrize(("closed", "stop"), [(HALTED, STOP), (LOCKED, 89.0)])
def test_a_closed_day_without_a_reason_to_sell_keeps_the_position(closed: Bar, stop: float) -> None:
    assert session(closed, stop, None) == Outcome()


def test_an_owed_stop_sells_at_the_next_open_even_above_the_stop() -> None:
    owed = session(LOCKED, STOP, None).reason
    assert session(OPEN, STOP, owed) == Outcome(Fill(100.0, True, False), Reason.STOP)
    assert session(OPEN, STOP, None) == Outcome()


def test_a_check_beats_a_stop_touched_the_same_day() -> None:
    assert session(TOUCHED, STOP, Reason.CHECK).reason == Reason.CHECK
    assert session(TOUCHED, STOP, None).reason == Reason.STOP


def test_full_costs_leave_the_price_alone() -> None:
    assert (FULL.buy_fee, FULL.sell_fee) == pytest.approx((0.001425, 0.004425))
    raw = np.array([99.7])
    assert (FULL.bought_at(raw), FULL.sold_at(raw)) == (raw, raw)


@pytest.mark.parametrize(("raw", "tick"), [(9.99, 0.01), (10.0, 0.05), (50.0, 0.1), (1000.0, 5.0)])
def test_discounted_costs_lose_a_tick_on_each_side(raw: float, tick: float) -> None:
    assert (DISCOUNTED.buy_fee, DISCOUNTED.sell_fee) == pytest.approx((0.000399, 0.003399))
    assert float(DISCOUNTED.bought_at(np.array(raw))) == pytest.approx(raw + tick)
    assert float(DISCOUNTED.sold_at(np.array(raw))) == pytest.approx(raw - tick)


def test_rounding_picks_the_tick_but_never_moves_the_price() -> None:
    noisy = np.array(49.999996)
    assert float(DISCOUNTED.sold_at(noisy)) == pytest.approx(49.999996 - 0.1, abs=1e-9)
    assert float(DISCOUNTED.sold_at(noisy, STOP_PLACES)) == pytest.approx(49.899996, abs=1e-9)


def test_a_stop_just_under_a_band_keeps_the_lower_tick() -> None:
    stop = np.array(49.9966)
    assert float(DISCOUNTED.sold_at(stop, STOP_PLACES)) == pytest.approx(49.9466)
    assert float(DISCOUNTED.sold_at(stop)) == pytest.approx(49.8966)

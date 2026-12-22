import pytest

from apps.research.technical.fills import Bar, Fill, exit_fill, missed_stop, rebase

STOP = 94.0


def bar(
    open_: float = 100.0,
    high: float = 101.0,
    low: float = 99.0,
    traded: bool = True,
    limit_up_open: bool = False,
    limit_down_close: bool = False,
) -> Bar:
    return Bar(open_, high, low, traded, limit_up_open, limit_down_close)


LOCKED = bar(90.0, 90.0, 90.0, limit_down_close=True)
HALTED = bar(90.0, 90.0, 90.0, traded=False)


def test_touching_the_stop_fills_at_the_stop() -> None:
    assert exit_fill(bar(low=94.0), STOP, leaving=False) == Fill(94.0, False, True)


def test_a_low_above_the_stop_keeps_the_position() -> None:
    assert exit_fill(bar(low=94.01), STOP, leaving=False) is None


def test_a_gap_through_the_stop_fills_at_the_open() -> None:
    gapped = bar(open_=92.0, high=95.0, low=91.0)
    assert exit_fill(gapped, STOP, leaving=False) == Fill(92.0, True, True)


def test_an_open_just_above_the_stop_still_fills_at_the_stop() -> None:
    assert exit_fill(bar(open_=94.5, low=91.0), STOP, leaving=False) == Fill(94.0, False, True)


def test_a_due_sale_takes_the_open_even_when_the_stop_is_touched() -> None:
    assert exit_fill(bar(low=90.0), STOP, leaving=True) == Fill(100.0, True, False)


def test_a_position_without_a_stop_only_leaves_when_due() -> None:
    assert exit_fill(bar(low=1.0), None, leaving=False) is None
    assert exit_fill(bar(low=1.0), None, leaving=True) == Fill(100.0, True, False)


@pytest.mark.parametrize("leaving", [False, True])
@pytest.mark.parametrize("closed", [LOCKED, HALTED])
def test_nothing_fills_on_a_locked_or_halted_session(closed: Bar, leaving: bool) -> None:
    assert exit_fill(closed, STOP, leaving) is None


def test_limit_down_that_traded_off_the_limit_still_sells() -> None:
    opened = bar(open_=95.0, high=96.0, low=90.0, limit_down_close=True)
    assert exit_fill(opened, STOP, leaving=False) == Fill(94.0, False, True)


def test_one_price_all_day_away_from_limit_down_still_sells() -> None:
    assert exit_fill(bar(90.0, 90.0, 90.0), STOP, leaving=False) == Fill(90.0, True, True)


def test_only_a_locked_session_can_miss_a_stop() -> None:
    assert missed_stop(LOCKED, STOP)
    assert not missed_stop(HALTED, STOP)
    assert not missed_stop(LOCKED, 89.0)
    assert not missed_stop(LOCKED, None)
    assert not missed_stop(bar(low=90.0), STOP)


def test_an_ex_dividend_gap_does_not_reach_the_rebased_stop() -> None:
    ex_day = bar(open_=93.0, high=94.0, low=92.0)
    stop = rebase(STOP, factor_then=0.93, factor_now=1.0)
    assert stop == pytest.approx(87.42)
    assert exit_fill(ex_day, stop, leaving=False) is None
    assert exit_fill(ex_day, STOP, leaving=False) is not None


def test_a_real_fall_on_the_ex_day_still_stops() -> None:
    stop = rebase(STOP, factor_then=0.93, factor_now=1.0)
    fill = exit_fill(bar(open_=93.0, high=94.0, low=87.0), stop, leaving=False)
    assert fill == Fill(stop, False, True)


def test_raw_and_adjusted_prices_stop_on_the_same_day_at_the_same_price() -> None:
    factor = 0.8
    raw = exit_fill(bar(low=90.0), STOP, leaving=False)
    adjusted = exit_fill(bar(80.0, 80.8, 72.0), STOP * factor, leaving=False)
    assert raw is not None
    assert adjusted is not None
    assert adjusted.price == pytest.approx(raw.price * factor)


def test_buying_needs_a_session_that_does_not_open_at_limit_up() -> None:
    assert bar().buyable
    assert not bar(limit_up_open=True).buyable
    assert not HALTED.buyable
    assert LOCKED.buyable

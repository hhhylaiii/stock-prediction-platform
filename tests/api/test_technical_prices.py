from datetime import date
from decimal import Decimal

import pytest

from apps.api.technical_prices import BARS, LOOKBACK, Basis, Way, load_prices, on_tick
from apps.market.calendar import TradingDays
from apps.market.models import DailyPrice
from tests.api.conftest import OCT_28, OCT_29, OCT_30, SESSIONS, add_bars, add_stock

DAY = date(2026, 10, 30)


@pytest.mark.parametrize(
    ("price", "down", "nearest", "up"),
    [
        (9.876, 9.87, 9.88, 9.88),
        (49.97, 49.95, 49.95, 50.0),
        (87.33, 87.3, 87.3, 87.4),
        (123.3, 123.0, 123.5, 123.5),
        (677.6, 677.0, 678.0, 678.0),
        (1234.0, 1230.0, 1235.0, 1235.0),
        (94.0, 94.0, 94.0, 94.0),
    ],
)
def test_a_stop_goes_down_a_target_up_and_the_rest_to_the_nearest_tick(
    price: float, down: float, nearest: float, up: float
) -> None:
    assert on_tick(price, Way.DOWN) == down
    assert on_tick(price) == nearest
    assert on_tick(price, Way.UP) == up


def test_float_noise_does_not_move_a_price_that_is_on_a_tick() -> None:
    assert on_tick(29.3 * 0.9 / 0.9 + 1e-12, Way.UP) == 29.3
    assert on_tick(29.3 - 1e-12, Way.DOWN) == 29.3


@pytest.mark.parametrize(("base", "latest", "shown"), [(0.9, 1.0, 90.0), (1.0, 0.8, 125.0)])
def test_a_price_moves_by_its_day_s_factor_over_the_latest(
    base: float, latest: float, shown: float
) -> None:
    assert Basis(DAY, base, latest).shown(100.0) == shown


def test_the_tick_is_the_shown_price_s_not_the_raw_one_s() -> None:
    assert Basis(DAY, 0.9, 1.0).shown(104.3, Way.DOWN) == 93.8


def test_no_price_or_no_bar_shows_nothing() -> None:
    assert Basis(DAY, 1.0, 1.0).shown(None) is None
    assert Basis(DAY, None, 1.0).shown(100.0) is None
    assert Basis(DAY, None, None).shown(100.0) is None


def test_bars_skip_untraded_days_and_stop_at_the_day(calendar_in_db: list[date]) -> None:
    days = SESSIONS[: SESSIONS.index(OCT_30) + 1]
    closes: list[float | None] = [100.0 + n for n in range(len(days))]
    closes[-2] = None
    add_stock("9901")
    add_bars("9901", days, closes, factors=[0.5] * (len(days) - 1) + [1.0])

    through = load_prices(["9901"], OCT_30, [], TradingDays.from_db())
    before = load_prices(["9901"], OCT_29, [], TradingDays.from_db())

    bars = through.bars("9901")
    assert (len(bars), bars[-1]["date"], bars[-2]["date"]) == (BARS, OCT_30, OCT_28)
    assert bars[-1]["close"] == closes[-1]
    assert bars[-2]["close"] == pytest.approx((closes[-3] or 0) * 0.5)
    assert before.bars("9901")[-1]["date"] == OCT_28
    assert before.latest == {"9901": 1.0}
    last = before.last_close("9901")
    assert last is not None
    assert last[0] == OCT_28
    assert last[1] == pytest.approx((closes[-3] or 0) * 0.5)


@pytest.mark.parametrize("calendar_start", [date(2026, 1, 1)])
def test_an_entry_older_than_the_window_still_finds_its_bar(calendar_in_db: list[date]) -> None:
    calendar = TradingDays.from_db()
    entry = calendar.shift(OCT_30, -LOOKBACK - 5)
    add_stock("9901")
    add_bars("9901", [entry], [50.0], factors=[0.8])

    assert load_prices(["9901"], OCT_30, [], calendar).latest == {}
    found = load_prices(["9901"], OCT_30, [entry], calendar)

    assert found.basis("9901", entry).factor == 0.8
    assert found.last_close("9901") == (entry, 50.0)


@pytest.mark.parametrize("opened", [None, Decimal(0)])
def test_a_close_without_an_open_is_a_halt(
    calendar_in_db: list[date], opened: Decimal | None
) -> None:
    add_stock("9901")
    add_bars("9901", [OCT_28, OCT_29, OCT_30], [100.0, 101.0, 140.0])
    DailyPrice.objects.filter(stock_id="9901", date=OCT_30).update(open=opened)

    found = load_prices(["9901"], OCT_30, [], TradingDays.from_db())

    assert found.last_close("9901") == (OCT_29, 101.0)
    assert found.bars("9901")[-1]["date"] == OCT_29

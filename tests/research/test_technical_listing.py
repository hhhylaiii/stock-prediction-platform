from typing import Any

import numpy as np
import pytest
from django.db.models import F

from apps.market.calendar import TradingDays
from apps.market.models import DailyPrice
from apps.research.models import TechnicalSignal
from apps.research.panel import load_price_panel
from apps.research.technical import listing
from apps.research.technical.features import FEATURES, Values
from apps.research.technical.levels import support_resistance
from apps.research.technical.listing import day_signals, platform_scores, rank_pool
from apps.research.technical.pool import Part, pool_part
from apps.research.technical.setups import VOLUME_SURGE
from apps.research.universe import load_universe_panel
from tests.research.technical_history import (
    CHEAP,
    DAYS,
    EX,
    NEW,
    REUSED,
    STOCKS,
    THIN,
    predict,
    save_history,
)

pytestmark = pytest.mark.django_db
SCORES = {stock: float(k) for k, stock in enumerate(STOCKS)}
Seen = list[np.ndarray[Any, Any]]


@pytest.fixture
def calendar() -> TradingDays:
    return save_history()


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> Seen:
    """The features each day was scored on; the stand-in score is the first of them."""
    matrices: Seen = []

    def score(model: Any, features: Any) -> Any:
        matrices.append(features)
        return np.arange(len(features), dtype=np.float64)

    monkeypatch.setattr(listing, "score", score)
    return matrices


def listed(at: int, calendar: TradingDays) -> list[TechnicalSignal]:
    model: Any = None
    return day_signals(DAYS[at], calendar, model, platform_scores(DAYS[at]))


def whole_history(at: int, calendar: TradingDays) -> Part:
    """The day's rows as the training code builds them from every bar there is."""

    def levels(high: Values, low: Values, close: Values) -> tuple[Values, Values]:
        found = support_resistance(high, low, close)
        return found.support, found.resistance

    panel = load_universe_panel(calendar, DAYS[0], DAYS[at])
    days = np.array(DAYS[: at + 1], dtype="datetime64[D]")
    part = pool_part(panel, days, levels)
    today = part.dates == np.datetime64(DAYS[at])
    order = np.argsort(part.listings[today])
    return Part(
        part.dates[today][order],
        part.listings[today][order],
        part.features[today][order],
        part.returns[today][order],
    )


@pytest.mark.parametrize("at", [899, 893, 860])
def test_a_day_scores_the_rows_that_training_on_the_whole_history_builds(
    at: int, calendar: TradingDays, seen: Seen
) -> None:
    predict(DAYS[at], SCORES)

    rows = listed(at, calendar)

    whole = whole_history(at, calendar)
    assert [row.stock_id for row in rows] == [name.split(".")[0] for name in whole.listings]
    assert STOCKS[NEW] in {row.stock_id for row in rows} or at < 899
    assert STOCKS[REUSED] in {row.stock_id for row in rows}
    assert not {STOCKS[THIN], STOCKS[CHEAP]} & {row.stock_id for row in rows}
    np.testing.assert_allclose(seen[0], whole.features, rtol=1e-6, atol=1e-6)
    assert np.isfinite(seen[0]).all(axis=0).any()
    assert seen[0].shape[1] == len(FEATURES)


def test_prices_are_raw_on_the_signal_day_even_after_a_later_ex_dividend_day(
    calendar: TradingDays, seen: Seen
) -> None:
    predict(DAYS[893], SCORES)
    after = {row.stock_id: row for row in listed(893, calendar)}
    for (day, k), size in EX.items():
        if day > 893:
            earlier = DailyPrice.objects.filter(stock_id=STOCKS[k], date__lt=DAYS[day])
            earlier.update(adj_factor=F("adj_factor") / size)

    before = {row.stock_id: row for row in listed(893, calendar)}

    names = ("entry_ref", "atr", "stop", "target_ref", "support", "resistance")
    for stock, row in before.items():
        bar = DailyPrice.objects.get(stock_id=stock, date=DAYS[893])
        assert row.entry_ref == float(bar.close or 0)
        for name in names:
            now, then = getattr(after[stock], name), getattr(row, name)
            assert (now is None) is (then is None)
            assert then is None or now == pytest.approx(then, rel=1e-9)
        assert after[stock].support_date == row.support_date
        assert after[stock].resistance_date == row.resistance_date
        assert after[stock].tags == row.tags


def test_each_level_is_a_low_or_a_high_of_the_day_it_names(
    calendar: TradingDays, seen: Seen
) -> None:
    predict(DAYS[899], SCORES)
    panel = load_price_panel(calendar, DAYS[0], DAYS[899])
    lows, highs = (
        panel.pivot(index="date", columns="stock_id", values=name)
        for name in ("adj_low", "adj_high")
    )

    rows = listed(899, calendar)

    found = 0
    for row in rows:
        for price, day, bars in (
            (row.support, row.support_date, lows),
            (row.resistance, row.resistance_date, highs),
        ):
            assert (price is None) is (day is None)
            if price is not None:
                found += 1
                assert price == pytest.approx(bars.at[day, row.stock_id], rel=1e-9)
    assert found > len(rows)


def test_the_platform_percentile_is_of_its_universe_and_its_gaps_are_never_listed(
    calendar: TradingDays, seen: Seen
) -> None:
    outside, unscored = STOCKS[3], STOCKS[4]
    predict(DAYS[899], {**SCORES, unscored: None}, outside=(outside,))

    rows = {row.stock_id: row for row in listed(899, calendar)}

    scored = [stock for stock in STOCKS if stock not in (outside, unscored)]
    assert rows[STOCKS[0]].platform_pct_universe == pytest.approx(1 / len(scored))
    assert rows[STOCKS[0]].platform_pct == pytest.approx(1 / (len(rows) - 2))
    for stock in (outside, unscored):
        row = rows[stock]
        assert row.platform_pct is row.platform_pct_universe is row.pct_sum is None
        assert row.rank_pct is row.buy_order is None
        assert row.tech_pct > 0
    TechnicalSignal.objects.bulk_create(rows.values())


def test_tags_read_the_percentile_of_the_whole_universe(calendar: TradingDays, seen: Seen) -> None:
    """The ninth of 14 is at 0.64 in the universe but 0.75 in the pool, over the tag's 0.7."""
    predict(DAYS[899], SCORES)
    for stock in STOCKS[8:10]:
        before = DailyPrice.objects.get(stock_id=stock, date=DAYS[898])
        jump = round(float(before.close or 0) * 1.05, 2)
        DailyPrice.objects.filter(stock_id=stock, date=DAYS[899]).update(
            close=jump, high=jump, volume=50_000_000
        )

    rows = {row.stock_id: row for row in listed(899, calendar)}

    assert VOLUME_SURGE not in rows[STOCKS[8]].tags
    assert VOLUME_SURGE in rows[STOCKS[9]].tags


def test_no_prediction_lists_the_pool_without_an_order(calendar: TradingDays, seen: Seen) -> None:
    rows = listed(899, calendar)

    assert rows
    assert {row.buy_order for row in rows} == {None} == {row.rank_pct for row in rows}


def test_two_rank_runs_of_one_day_are_refused(calendar: TradingDays) -> None:
    predict(DAYS[899], SCORES)
    predict(DAYS[899], SCORES, run_id="rank-2.lightgbm.h5")

    with pytest.raises(ValueError, match="more than one run"):
        platform_scores(DAYS[899])


def test_a_day_without_any_price_is_refused_and_one_without_a_pool_is_empty(
    calendar: TradingDays, seen: Seen
) -> None:
    assert listed(10, calendar) == []

    DailyPrice.objects.filter(date=DAYS[899]).delete()
    with pytest.raises(ValueError, match="no bar"):
        listed(899, calendar)


def test_equal_ranks_go_by_stock_and_a_stock_without_an_atr_gets_no_place() -> None:
    nan = np.nan
    ranks = rank_pool(
        tech=np.array([3.0, 1.0, 2.0, 4.0, 5.0]),
        universe_pct=np.array([0.1, 0.3, 0.2, 0.4, nan]),
        atr=np.array([1.0, 1.0, 1.0, nan, 1.0]),
    )

    np.testing.assert_allclose(ranks.tech, [0.6, 0.2, 0.4, 0.8, 1.0])
    np.testing.assert_allclose(ranks.platform, [0.25, 0.75, 0.5, 1.0, nan])
    np.testing.assert_allclose(ranks.both, [0.85, 0.95, 0.9, 1.8, nan])
    np.testing.assert_allclose(ranks.rank, [0.25, 0.75, 0.5, 1.0, nan])
    assert ranks.place == {1: 1, 2: 2, 0: 3}

    tied = rank_pool(np.array([1.0, 2.0]), np.array([0.9, 0.1]), np.ones(2))
    assert tied.place == {0: 1, 1: 2}

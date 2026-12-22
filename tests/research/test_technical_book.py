from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from apps.research.technical.book import (
    SLOTS,
    Held,
    Ledger,
    Quotes,
    Side,
    Trade,
    combined_score,
    entries,
    simulate,
    step,
)
from apps.research.technical.costs import DISCOUNTED, FULL, GROSS, LEDGERS, Costs
from apps.research.technical.position import Reason
from tests.research.technical_quotes import DAYS, edited, halted, locked, quotes

NAN = np.nan
ENTRY = 1
CHECK = ENTRY + 5


def sales(market: Quotes, costs: Costs = GROSS) -> list[tuple[int, str, float]]:
    """Row, reason and raw price of every sale."""
    trades = simulate(market, 0, costs).trades
    sold = trades[trades["side"] == Side.SELL]
    return [
        (DAYS.index(day), str(reason), float(price))
        for day, reason, price in zip(sold["day"], sold["reason"], sold["price"], strict=True)
    ]


def once(market: Quotes) -> Quotes:
    """The market with entries only on the first day, so a sale is not bought back."""
    return replace(market, limit_up_open=edited(market.limit_up_open, slice(ENTRY + 1, None), True))


def weak_from(day: int, market: Quotes) -> Quotes:
    return replace(market, score=edited(market.score, slice(day, None), 0.5))


def test_an_entry_spends_a_tenth_and_pays_the_fee() -> None:
    book = simulate(quotes(3), 0, FULL)
    bought = book.trades.iloc[0]
    assert (bought["day"], bought["side"], bought["price"]) == (DAYS[1], Side.BUY, 100.0)
    assert bought["amount"] == pytest.approx(0.1)
    assert book.daily["worth"].tolist() == pytest.approx([1.0, *[0.9 + 0.1 * (1 - 0.001425)] * 2])


def test_worth_follows_the_close() -> None:
    market = quotes(4)
    risen = replace(market, closes=edited(market.closes, (2, 0), 110.0))
    worth = simulate(risen, 0, GROSS).daily["worth"].tolist()
    assert worth == pytest.approx([1.0, 1.0, 1.01, 1.0])


def test_entries_are_sized_on_the_open_worth() -> None:
    market = quotes(4, 2, score=np.tile([1.0, NAN], (4, 1)))
    later = replace(
        market,
        opens=edited(market.opens, (2, 0), 120.0),
        highs=edited(market.highs, (2, 0), 121.0),
        score=edited(market.score, (1, 1), 0.9),
    )
    trades = simulate(later, 0, GROSS).trades
    assert trades["stock"].tolist() == ["1000", "1001"]
    assert trades["amount"].tolist() == pytest.approx([0.1, 0.102])


def test_a_weak_score_sells_at_the_check_and_not_before() -> None:
    assert sales(once(weak_from(1, quotes()))) == [(CHECK, "check", 100.0)]


def test_an_open_sale_returns_its_money_less_both_fees() -> None:
    daily = simulate(once(weak_from(1, quotes())), 0, FULL).daily
    left = 0.9 + 0.1 * (1 - 0.001425) * (1 - 0.004425)
    assert daily["cash"].iloc[CHECK - 1 : CHECK + 1].tolist() == pytest.approx([0.9, left])
    assert daily["worth"].iloc[CHECK:].tolist() == pytest.approx([left] * (40 - CHECK))


def test_an_open_sale_pays_for_an_entry_of_the_same_open() -> None:
    market = quotes(30, SLOTS + 1)
    stocks = [str(1000 + k) for k in range(SLOTS)]
    held = {stock: Held(DAYS[20], 0.1, 50.0, 0.1) for stock in stocks}
    due = Ledger(0.0, {**held, stocks[-1]: Held(DAYS[1], 0.1, 50.0, 0.1)})
    score = edited(market.score, (slice(None), slice(SLOTS)), 0.95)
    after, trades = step(replace(market, score=score), 21, due, GROSS)
    assert [(trade.stock, trade.side) for trade in trades] == [("1009", "sell"), ("1010", "buy")]
    assert trades[1].amount == pytest.approx(0.1)
    assert after.cash == pytest.approx(0.0)


def test_a_strong_score_is_held_to_the_cap() -> None:
    assert sales(once(quotes())) == [(ENTRY + 20, "cap", 100.0)]


@pytest.mark.parametrize("age", [5, 10, 15])
def test_each_fifth_session_looks_at_the_score_of_the_day_before(age: int) -> None:
    market = quotes()
    dipped = replace(market, score=edited(market.score, ENTRY + age - 1, 0.89))
    assert sales(once(dipped)) == [(ENTRY + age, "check", 100.0)]
    unseen = replace(market, score=edited(market.score, ENTRY + age, 0.89))
    assert sales(once(unseen)) == [(ENTRY + 20, "cap", 100.0)]


def test_a_stock_without_a_score_leaves_at_the_check() -> None:
    score = np.ones((40, 2))
    score[:, 1] = 0.95
    score[CHECK - 1, 0] = NAN
    assert sales(once(quotes(names=2, score=score)))[0] == (CHECK, "check", 100.0)


def test_a_day_without_any_score_puts_the_check_off_and_keeps_the_cycle() -> None:
    score = np.ones((40, 1))
    score[CHECK - 1] = NAN
    late = edited(score, CHECK, 0.5)
    assert sales(once(quotes(score=late))) == [(CHECK + 1, "check", 100.0)]
    cycle = edited(score, CHECK + 4, 0.5)
    assert sales(once(quotes(score=cycle))) == [(ENTRY + 10, "check", 100.0)]
    between = edited(score, CHECK + 5, 0.5)
    assert sales(once(quotes(score=between))) == [(ENTRY + 20, "cap", 100.0)]


def test_without_scores_nothing_is_bought_but_the_cap_still_sells() -> None:
    score = np.ones((40, 1))
    score[1:] = NAN
    trades = simulate(quotes(score=score), 0, GROSS).trades
    assert trades["side"].tolist() == [Side.BUY, Side.SELL]
    assert trades["reason"].iloc[1] == Reason.CAP


def test_a_capped_stock_can_be_bought_back_at_the_same_open() -> None:
    trades = simulate(quotes(), 0, FULL).trades
    again = trades[trades["day"] == DAYS[ENTRY + 20]]
    assert again["side"].tolist() == [Side.SELL, Side.BUY]
    assert again["price"].tolist() == [100.0, 100.0]


def test_the_stop_sells_at_its_price_even_on_the_entry_day() -> None:
    market = once(quotes())
    for day in (ENTRY, ENTRY + 3, CHECK):
        assert sales(replace(market, lows=edited(market.lows, day, 94.0))) == [(day, "stop", 94.0)]
    assert sales(replace(market, lows=edited(market.lows, ENTRY + 3, 94.1)))[0][1] == "cap"


def test_a_gap_through_the_stop_sells_at_the_open() -> None:
    market = once(quotes())
    gapped = replace(
        market,
        opens=edited(market.opens, 4, 92.0),
        lows=edited(market.lows, 4, 91.0),
    )
    assert sales(gapped) == [(4, "gap", 92.0)]


def test_an_open_at_the_stop_is_an_open_sale() -> None:
    market = once(quotes())
    grids = {name: edited(getattr(market, name), 4, 94.0) for name in ("opens", "lows")}
    sold = simulate(replace(market, **grids), 0, DISCOUNTED).trades.iloc[-1]
    assert (sold["reason"], sold["price"]) == (Reason.GAP, pytest.approx(93.9))


def test_a_failed_check_beats_a_stop_of_the_same_day() -> None:
    market = once(weak_from(1, quotes()))
    assert sales(replace(market, lows=edited(market.lows, CHECK, 90.0))) == [
        (CHECK, "check", 100.0)
    ]


def test_stop_money_only_buys_the_next_day() -> None:
    names = SLOTS + 2
    market = quotes(12, names)
    given = Ledger(0.0, {f"{1000 + k}": Held(DAYS[1], 0.1, 94.0, 0.1) for k in range(SLOTS)})
    fallen = replace(market, lows=edited(market.lows, (3, 0), 90.0))
    after, trades = step(fallen, 3, given, GROSS)
    assert [trade.side for trade in trades] == [Side.SELL]
    assert after.cash == pytest.approx(0.094)
    _, following = step(fallen, 4, after, GROSS)
    assert [trade.side for trade in following] == [Side.BUY]


@pytest.mark.parametrize("shut", ["halted", "locked"])
def test_a_failed_check_on_a_closed_day_sells_later_without_a_new_look(shut: str) -> None:
    market = once(quotes())
    closed = halted(market, CHECK) if shut == "halted" else locked(market, CHECK, 95.0)
    score = edited(market.score, CHECK - 1, 0.5)
    assert sales(replace(market, score=score, **closed)) == [(CHECK + 1, "check", 100.0)]


@pytest.mark.parametrize("shut", ["halted", "locked"])
def test_a_passed_check_on_a_closed_day_keeps_the_stock(shut: str) -> None:
    market = once(quotes())
    closed = halted(market, CHECK) if shut == "halted" else locked(market, CHECK, 95.0)
    assert sales(replace(market, **closed)) == [(ENTRY + 20, "cap", 100.0)]


def test_a_locked_day_under_the_stop_sells_at_the_next_open_it_can() -> None:
    market = once(quotes())
    down = replace(market, **locked(market, slice(3, 5), 90.0))
    book = simulate(down, 0, GROSS)
    sold = book.trades.iloc[-1]
    assert (sold["day"], sold["reason"], sold["price"]) == (DAYS[5], Reason.STOP, 100.0)
    assert sold["waited"] == 2


def test_a_halt_does_not_judge_the_stop_and_stands_at_the_last_close() -> None:
    market = once(quotes())
    risen = replace(market, closes=edited(market.closes, 2, 110.0))
    paused = replace(risen, **halted(risen, slice(3, 5)))
    book = simulate(paused, 0, GROSS)
    assert book.daily["worth"].iloc[2:5].tolist() == pytest.approx([1.01] * 3)
    assert sales(paused) == [(ENTRY + 20, "cap", 100.0)]


def test_a_close_without_an_open_is_a_halt_and_does_not_move_the_worth() -> None:
    market = once(quotes())
    odd = replace(
        market,
        opens=edited(market.opens, 3, 0.0),
        closes=edited(market.closes, 3, 80.0),
        lows=edited(market.lows, 3, 80.0),
    )
    assert simulate(odd, 0, GROSS).daily["worth"].iloc[3] == pytest.approx(1.0)
    assert sales(odd) == [(ENTRY + 20, "cap", 100.0)]


def test_a_sale_records_its_entry_result_and_limit_down_open() -> None:
    market = once(weak_from(1, quotes()))
    fallen = replace(
        market,
        opens=edited(market.opens, CHECK, 95.0),
        limit_down_open=edited(market.limit_down_open, CHECK, True),
    )
    bought, sold = simulate(fallen, 0, GROSS).trades.to_dict("records")
    assert (sold["entered"], sold["sessions"], sold["waited"]) == (DAYS[ENTRY], 5, 0)
    assert sold["net"] == pytest.approx(-0.05)
    assert (bought["limit_down_open"], sold["limit_down_open"]) == (False, True)


def test_a_delisted_holding_settles_at_its_last_close_without_slippage() -> None:
    market = once(quotes())
    gone = replace(market, delisted=np.array([6]), **halted(market, slice(4, None)))
    sold = simulate(gone, 0, DISCOUNTED).trades.iloc[-1]
    assert (sold["day"], sold["reason"]) == (DAYS[6], Reason.DELISTED)
    shares = 0.1 * (1 - DISCOUNTED.buy_fee) / 100.5
    assert sold["amount"] == pytest.approx(shares * 100.0 * (1 - DISCOUNTED.sell_fee))


def test_slippage_moves_both_sides_by_a_tick_and_leaves_the_stop_alone() -> None:
    market = once(quotes())
    touched = replace(market, lows=edited(market.lows, 3, 94.0))
    trades = simulate(touched, 0, DISCOUNTED).trades
    assert trades["price"].tolist() == pytest.approx([100.5, 93.9])
    shares = 0.1 * (1 - DISCOUNTED.buy_fee) / 100.5
    assert trades["amount"].iloc[1] == pytest.approx(shares * 93.9 * (1 - DISCOUNTED.sell_fee))


def test_a_touched_stop_looks_its_tick_up_at_four_places() -> None:
    market = once(quotes(atr=np.full((40, 1), 50.0034 / 3)))
    touched = replace(market, lows=edited(market.lows, 3, 49.0))
    assert sales(touched, DISCOUNTED)[0][2] == pytest.approx(49.9966 - 0.05)


def test_the_stop_uses_the_atr_of_the_signal_day() -> None:
    market = once(quotes())
    wide = replace(market, atr=edited(market.atr, 0, 4.0), lows=edited(market.lows, 3, 80.0))
    assert sales(wide) == [(3, "stop", 88.0)]


def test_a_halted_holding_counts_at_its_last_close_when_sizing() -> None:
    market = quotes(4, 2, score=np.array([[1.0, NAN], [NAN, 1.0], [NAN, NAN], [NAN, NAN]]))
    risen = replace(market, closes=edited(market.closes, (1, 0), 110.0))
    paused = replace(risen, **halted(risen, (2, 0)))
    assert simulate(paused, 0, GROSS).trades["amount"].tolist() == pytest.approx([0.1, 0.101])


def test_ties_go_to_the_lower_stock_id() -> None:
    market = quotes(names=30)
    assert entries(market, 1, {}) == ["1000", "1001"]
    ranked = replace(market, score=edited(market.score, (slice(None), 0), 0.99))
    assert entries(ranked, 1, {}) == ["1001", "1002"]


def test_entries_come_from_the_best_eight_that_can_be_bought() -> None:
    held = {str(1000 + k): Held(DAYS[0], 0.1, 90.0, 0.1) for k in range(7)}
    score = np.tile(np.linspace(1.0, 0.9, 12), (40, 1))
    market = quotes(names=12, score=score)
    assert entries(market, 1, held) == ["1007"]
    shut = replace(market, limit_up_open=edited(market.limit_up_open, (1, 7), True))
    assert entries(shut, 1, held) == ["1008"]
    paused = replace(market, **halted(market, (1, slice(5, 8))))
    assert entries(paused, 1, held) == ["1008", "1009"]


def test_no_more_than_ten_slots() -> None:
    held = {str(2000 + k): Held(DAYS[0], 0.1, 90.0, 0.1) for k in range(SLOTS - 1)}
    assert entries(quotes(names=30), 1, held) == ["1000"]


def test_the_last_cash_is_spent_and_then_nothing_is_bought() -> None:
    market = quotes(names=3)
    given = Ledger(0.05, {"1000": Held(DAYS[0], 0.95, 50.0, 0.95)})
    after, trades = step(market, 1, given, GROSS)
    assert [trade.stock for trade in trades] == ["1001"]
    assert trades[0].amount == pytest.approx(0.05)
    assert after.cash == 0.0


def test_both_ledgers_trade_on_the_same_days() -> None:
    market = random_market()
    found = [simulate(market, 0, costs).trades for costs in LEDGERS]
    keys = ["day", "stock", "side", "reason"]
    assert found[0][keys].equals(found[1][keys])
    assert {str(reason) for reason in found[0]["reason"].dropna()} >= {"stop", "check"}


def random_market(days: int = 120, names: int = 40, seed: int = 3) -> Quotes:
    rng = np.random.default_rng(seed)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (days, names)), axis=0))
    opens = closes * np.exp(rng.normal(0, 0.01, (days, names)))
    top, bottom = np.maximum(opens, closes), np.minimum(opens, closes)
    market = quotes(
        days,
        names,
        opens=opens,
        closes=closes,
        highs=top * 1.01,
        lows=bottom * 0.99,
        score=rng.random((days, names)),
    )
    return replace(market, **halted(market, rng.random((days, names)) < 0.02))


def test_later_days_never_change_an_earlier_worth() -> None:
    market = random_market()
    whole = simulate(market, 0, FULL).daily["worth"]
    grids = {
        name: getattr(market, name)[:70]
        for name in Quotes.__dataclass_fields__
        if name not in {"days", "stocks", "delisted"}
    }
    cut = replace(market, days=market.days[:70], delisted=np.full(len(market.stocks), 70), **grids)
    np.testing.assert_array_equal(simulate(cut, 0, FULL).daily["worth"], whole[:70])


def dividends(market: Quotes, ex_days: dict[int, float], known: int) -> Quotes:
    """The market as read on a day, with raw prices that fell by each ex-day's factor.

    An ex-day after known is not in the factors yet, as when it lies ahead.
    """
    raw = np.ones(len(market.days))
    factor = np.ones(len(market.days))
    for day, size in ex_days.items():
        raw[day:] *= size
        if day <= known:
            factor[:day] *= size
    grids: dict[str, Any] = {
        name: getattr(market, name) * (raw * factor)[:, None]
        for name in ("opens", "highs", "lows", "closes", "atr")
    }
    return replace(market, factor=np.broadcast_to(factor[:, None], market.closes.shape), **grids)


@pytest.mark.parametrize("costs", LEDGERS)
def test_a_ledger_carried_over_rewritten_prices_matches_one_read(costs: Costs) -> None:
    market = random_market()
    ex_days = {20: 0.95, 47: 0.9, 80: 0.97}
    whole = simulate(dividends(market, ex_days, len(market.days)), 0, costs)
    ledger, trades = Ledger(), list[Trade]()
    worths = [1.0]
    for row in range(1, len(market.days)):
        ledger, done = step(dividends(market, ex_days, row), row, ledger, costs)
        trades += done
        worths.append(ledger.worth)
    np.testing.assert_allclose(worths, whole.daily["worth"], rtol=1e-12)
    assert [trade.reason for trade in trades] == whole.trades["reason"].tolist()
    np.testing.assert_allclose([trade.price for trade in trades], whole.trades["price"])


def test_an_ex_dividend_fall_alone_does_not_stop() -> None:
    market = once(quotes())
    assert sales(dividends(market, {3: 0.9}, 40)) == [(ENTRY + 20, "cap", 90.0)]
    unadjusted = replace(dividends(market, {3: 0.9}, 0), atr=market.atr)
    assert sales(unadjusted)[0][1] == "gap"


def test_a_stock_without_an_atr_is_passed_over_before_the_best_eight() -> None:
    market = quotes(names=12, score=np.tile(np.linspace(1.0, 0.9, 12), (40, 1)))
    held = {str(1000 + k): Held(DAYS[0], 0.1, 90.0, 0.1) for k in range(7)}
    missing = replace(market, atr=edited(market.atr, (0, 7), NAN))
    assert entries(missing, 1, held) == ["1008"]
    assert entries(replace(market, atr=edited(market.atr, (1, 7), NAN)), 1, held) == ["1007"]


def test_the_combined_score_ranks_each_model_among_its_own_scores() -> None:
    platform = np.array([[0.3, 0.1, NAN, 0.2, 9.0]])
    technical = np.array([[1.0, 2.0, 3.0, NAN, 9.0]])
    pool = np.array([[True, True, True, True, False]])
    found = combined_score(platform, technical, pool)
    np.testing.assert_allclose(found, [[1.0, 0.5, NAN, NAN, NAN]])


def test_equal_sums_share_a_rank_despite_float_noise() -> None:
    names = 5
    platform = np.arange(1.0, names + 1)[None, :]
    technical = platform[:, ::-1]
    found = combined_score(platform, technical, np.ones((1, names), dtype=bool))
    assert set(found[0].tolist()) == {(names + 1) / 2 / names}

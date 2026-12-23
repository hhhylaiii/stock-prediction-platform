from collections.abc import Callable
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from typing import Any

import numpy as np
import pytest
from django.db.models import QuerySet
from django.utils import timezone

from apps.market.calendar import TradingDays
from apps.market.models import DailyPrice
from apps.research.models import TechnicalBookDay, TechnicalSignal, TechnicalTrade
from apps.research.technical.book import Book, Held, Ledger, Side, simulate
from apps.research.technical.daybook import (
    BOOKS,
    Ahead,
    Listed,
    next_action,
    stored_ledger,
    write_fill,
    write_list,
)
from apps.research.technical.models import TechnicalBook
from apps.research.technical.position import Reason
from tests.research.technical_market import (
    Market,
    frozen_model,
    one_read,
    pass_ex_days,
    random_market,
    save,
    signals,
    with_dividends,
)

pytestmark = pytest.mark.django_db
FULL, DISCOUNTED = TechnicalBook.FULL, TechnicalBook.DISCOUNTED
NAN = float("nan")


def morning_after(day: date) -> datetime:
    return timezone.make_aware(datetime.combine(day + timedelta(days=1), time(6, 5)))


def mornings(
    market: Market, calendar: TradingDays, before: Callable[[int], None] = lambda at: None
) -> None:
    """Every morning of the market: the fill of the day before's list, then the day's list."""
    model = frozen_model(market.days[0])
    ledgers: dict[TechnicalBook, Ledger] = {book: Ledger() for book in BOOKS}
    for at, day in enumerate(market.days):
        before(at)
        now = morning_after(day)
        if at:
            ledgers = write_fill(market.days[at - 1], day, calendar, now)
        ahead = Ahead(day, calendar.shift(day, 1), calendar)
        write_list(Listed(signals(market, at), "rank.h5", model), ledgers, ahead, now)


def fills(book: TechnicalBook) -> list[TechnicalBookDay]:
    rows = TechnicalBookDay.objects.filter(book=book, phase="fill")
    return list(rows.order_by("signal_date"))


def gone_quiet(market: Market) -> Market:
    """Two days without any score, one stock with the second best score that is delisted."""
    score = market.score.copy()
    score[:40, 3] = 0.999
    score[[17, 18]] = np.nan
    return replace(market, score=score, delist={3: 14})


def locked_down(market: Market, day: int, k: int) -> Market:
    """One stock opens and stays at limit down all day, below a stop 7.8% down."""
    grids = {name: getattr(market, name).copy() for name in ("opens", "highs", "lows", "closes")}
    limit = np.floor(grids["closes"][day - 1, k] * 0.9 / 0.1) * 0.1 + 0.1
    fall = limit / grids["closes"][day, k]
    for grid in grids.values():
        grid[day:, k] *= fall
        grid[day, k] = limit
    atr = market.atr.copy()
    atr[:day, k] = 0.026 * grids["closes"][day - 1, k]
    return replace(market, atr=atr, **grids)


def busy_market(ex: dict[tuple[int, int], float]) -> Market:
    return locked_down(with_dividends(gone_quiet(random_market()), ex), *LOCKED)


def entries_of(market: Market) -> dict[int, list[int]]:
    """Each stock's entry rows in the full book."""
    calendar = save(market, len(market.days))
    book = simulate(one_read(market, calendar, 0), 0, BOOKS[FULL])
    found: dict[int, list[int]] = {}
    buys = book.trades[book.trades["side"] == Side.BUY]
    for stock, day in zip(buys["stock"].tolist(), buys["day"].tolist(), strict=True):
        found.setdefault(market.stocks.index(stock), []).append(market.days.index(day))
    return found


LOCKED = (30, 15)
EX = {(25, 13): 0.9, (50, 14): 0.95, (11, 15): 0.95, (60, 9): 0.93}


def assert_same(book: TechnicalBook, whole: Book, rel: float) -> None:
    """The stored days and trades against one simulation: bit for bit when rel is 0."""
    rows = fills(book)
    for column, stored in (("worth", "value"), ("cash", "cash")):
        found = np.array([getattr(row, stored) for row in rows], dtype=np.float64)
        np.testing.assert_allclose(found, whole.daily[column].iloc[1:], rtol=rel)
    assert [row.held for row in rows] == whole.daily["held"].iloc[1:].tolist()
    name = BOOKS[book].name
    lines = {(line.stock_id, line.entry_date): line for line in TechnicalTrade.objects.all()}
    trades = whole.trades
    buys, sales = trades[trades["side"] == Side.BUY], trades[trades["side"] == Side.SELL]
    mine = {key: line for key, line in lines.items() if getattr(line, f"spent_{name}") is not None}
    assert set(mine) == set(zip(buys["stock"], buys["day"], strict=True))
    np.testing.assert_allclose(
        [
            getattr(mine[key], f"spent_{name}")
            for key in zip(buys["stock"], buys["day"], strict=True)
        ],
        buys["amount"],
        rtol=rel,
    )
    left = {key: line for key, line in mine.items() if line.exit_date is not None}
    assert len(left) == len(sales)
    for sale in sales.to_dict("records"):
        line = left[sale["stock"], sale["entered"]]
        ended = (line.exit_date, line.exit_reason, line.waited, line.limit_down_open)
        assert ended == tuple(sale[key] for key in ("day", "reason", "waited", "limit_down_open"))
        assert getattr(line, f"net_{name}") == pytest.approx(sale["net"], rel=rel, abs=rel)
        if book == FULL and sale["reason"] != Reason.DELISTED:
            assert line.exit_price == pytest.approx(sale["price"], rel=rel, abs=0)
    ends = {row["stock_id"]: row for row in rows[-1].ledger or []}
    assert list(ends) == list(whole.ledger.held)
    for stock, held in whole.ledger.held.items():
        assert ends[stock]["stop"] == pytest.approx(held.stop, rel=rel, abs=0)


def test_days_stored_one_by_one_equal_one_simulation_bit_for_bit() -> None:
    market = busy_market(EX)
    calendar = save(market, len(market.days))

    mornings(market, calendar)

    quotes = one_read(market, calendar, 0)
    for book, costs in BOOKS.items():
        whole = simulate(quotes, 0, costs)
        assert_same(book, whole, rel=0)
        reasons = set(whole.trades["reason"].dropna())
        assert reasons == set(Reason)
        assert (whole.trades["waited"] > 0).any()
    orders = [[row["stock_id"] for row in day.ledger or []] for day in fills(FULL)]
    assert any(order != sorted(order) for order in orders)


def test_the_dividend_market_has_ex_days_on_an_entry_day_and_while_held() -> None:
    entered = entries_of(busy_market(EX))
    assert any(day in entered.get(k, []) for day, k in EX)
    assert any(any(entry < day < entry + 5 for entry in entered.get(k, [])) for day, k in EX)


def test_a_history_rewritten_between_two_mornings_changes_nothing_beyond_rounding() -> None:
    market = busy_market(EX)
    calendar = save(market, known=0)

    mornings(market, calendar, before=lambda at: pass_ex_days(market, at))

    quotes = one_read(market, calendar, 0)
    np.testing.assert_allclose(
        quotes.factor[quotes.traded], market.factor(len(market.days))[quotes.traded], rtol=1e-15
    )
    for book, costs in BOOKS.items():
        assert_same(book, simulate(quotes, 0, costs), rel=1e-9)


def test_the_actions_of_a_list_are_what_the_next_open_does() -> None:
    market = busy_market(EX)
    calendar = save(market, len(market.days))
    mornings(market, calendar)
    kinds = set[tuple[str, str | None]]()
    for book in BOOKS:
        lists = TechnicalBookDay.objects.filter(book=book, phase="list")
        listed = {row.signal_date: row for row in lists}
        for fill in fills(book):
            actions = {row["stock_id"]: row for row in listed[fill.signal_date].actions or []}
            after = {row["stock_id"]: row for row in fill.ledger or []}
            trades = TechnicalTrade.objects.filter(exit_date=fill.trade_date)
            sold = {
                line.stock_id: line.exit_reason
                for line in trades
                if line.entry_date < fill.trade_date
                and getattr(line, f"spent_{BOOKS[book].name}") is not None
            }
            assert {*sold} <= {*actions}
            for stock, action in actions.items():
                kinds.add((action["next_action"], action["reason"]))
                if action["next_action"] == "sell":
                    left = sold.get(stock) or after[stock]["owed"]
                    assert left == action["reason"], (fill.trade_date, stock)
                    assert action["next_check_date"] is action["next_check_kind"] is None
                else:
                    if stock in after and not after[stock]["owed"]:
                        assert after[stock]["unchecked"] == action["check_deferred"]
                    assert sold.get(stock, "stop") in {"stop", "gap"}
                    assert action["next_check_date"] > fill.trade_date.isoformat()
    sells = {("sell", reason) for reason in ("check", "cap", "delisted", "stop")}
    assert kinds >= {("keep", None), *sells}


THURSDAY, FRIDAY, MONDAY = date(2026, 3, 5), date(2026, 3, 6), date(2026, 3, 9)


def action(held: Held, scores: dict[str, float], delist: date | None = None) -> dict[str, Any]:
    """The holding's line on Thursday's list for Friday's open."""
    calendar = TradingDays.from_db()
    return next_action("1101", held, scores, delist, Ahead(THURSDAY, FRIDAY, calendar))


@pytest.fixture
def calendar_only() -> None:
    save(replace(random_market(2, 1), days=[date(2026, 1, 5), date(2026, 1, 6)]), 0)


@pytest.mark.usefixtures("calendar_only")
@pytest.mark.parametrize(
    ("entered", "held", "score", "expected"),
    [
        (date(2026, 2, 27), {}, 0.89, ("sell", "check", None, None, False, None)),
        (date(2026, 2, 27), {}, 0.90, ("keep", None, "2026-03-13", "check", False, None)),
        (date(2026, 2, 6), {}, 1.0, ("sell", "cap", None, None, False, None)),
        (date(2026, 2, 13), {}, 1.0, ("keep", None, "2026-03-13", "cap", False, None)),
        (date(2026, 3, 4), {}, 0.1, ("keep", None, "2026-03-11", "check", False, None)),
        (
            date(2026, 3, 3),
            {"owed": Reason.STOP, "waited": 2},
            1.0,
            ("sell", "stop", None, None, False, "2026-03-04"),
        ),
        (date(2026, 2, 27), {}, None, ("keep", None, "2026-03-09", "check", True, None)),
        (
            date(2026, 2, 9),
            {"unchecked": True},
            None,
            ("keep", None, "2026-03-09", "cap", True, None),
        ),
        (date(2026, 3, 3), {"unchecked": True}, 0.5, ("sell", "check", None, None, False, None)),
        (date(2026, 3, 2), {}, None, ("keep", None, "2026-03-09", "check", False, None)),
    ],
)
def test_each_kind_of_action(
    entered: date, held: dict[str, Any], score: float | None, expected: tuple[Any, ...]
) -> None:
    line = action(Held(entered, 0.1, 90.0, 0.1, **held), {} if score is None else {"1101": score})
    names = ("next_action", "reason", "next_check_date", "next_check_kind")
    found = [line[name] for name in (*names, "check_deferred", "sell_due_since")]
    assert tuple(found) == expected


@pytest.mark.usefixtures("calendar_only")
def test_a_stock_out_of_the_pool_is_sold_at_its_check_when_others_are_scored() -> None:
    held = Held(date(2026, 2, 27), 0.1, 90.0, 0.1)
    assert action(held, {"1102": 1.0})["reason"] == "check"


@pytest.mark.usefixtures("calendar_only")
@pytest.mark.parametrize(
    ("delist", "reason"), [(THURSDAY, "delisted"), (FRIDAY, None), (date(2026, 3, 1), "delisted")]
)
def test_a_delisted_holding_settles_from_the_day_after_its_delisting(
    delist: date, reason: str | None
) -> None:
    held = Held(date(2026, 3, 3), 0.1, 90.0, 0.1)
    assert action(held, {"1101": 1.0}, delist)["reason"] == reason


def flat_market(days: int, **changes: Any) -> Market:
    """One stock flat at 100 and always the best, with a raw ATR of 2."""
    shape = (days, 1)
    flat = np.full(shape, 100.0)
    base = replace(
        random_market(days, 1),
        opens=flat,
        highs=flat + 1,
        lows=flat - 1,
        closes=flat,
        halted=np.zeros(shape, dtype=bool),
        score=np.ones(shape),
        atr=np.full(shape, 2.0),
    )
    return replace(base, **changes)


@pytest.mark.parametrize("known", [0, 1])
def test_an_ex_dividend_entry_day_moves_the_stored_atr_onto_its_own_prices(known: int) -> None:
    """Raw ATR 2 on the signal day at a factor of 0.9 is 1.8 on the entry day at 1.0."""
    lows = np.full((3, 1), 99.0)
    lows[2] = 80.0
    market = with_dividends(flat_market(3, lows=lows), {(1, 0): 0.9})
    calendar = save(market, known)

    mornings(market, calendar, before=lambda at: pass_ex_days(market, at) if at > known else None)

    line = TechnicalTrade.objects.get(signal_date=market.days[0])
    assert (line.entry_date, line.entry_price) == (market.days[1], 90.0)
    assert (line.atr, line.stop, line.target_ref) == pytest.approx((1.8, 84.6, 100.8), rel=1e-12)
    assert (line.exit_date, line.exit_reason) == (market.days[2], "stop")
    assert line.exit_price == pytest.approx(84.6, rel=1e-12)


def test_an_ex_dividend_day_while_held_moves_the_exit_price_but_not_the_row_s_stop() -> None:
    lows = np.full((4, 1), 99.0)
    lows[3] = 80.0
    market = with_dividends(flat_market(4, lows=lows), {(2, 0): 0.9})
    calendar = save(market, 0)

    mornings(market, calendar, before=lambda at: pass_ex_days(market, at))

    line = TechnicalTrade.objects.get(signal_date=market.days[0])
    assert (line.stop, line.exit_reason) == (94.0, "stop")
    assert line.exit_price == pytest.approx(94.0 * 0.9, rel=1e-12)


def test_two_books_that_buy_a_stock_on_different_days_keep_two_rows() -> None:
    """The full book's first entry is taken back, so it buys the stock a day later."""
    market = flat_market(8)
    calendar = save(market, 0)
    model = frozen_model(market.days[0])
    now = morning_after(market.days[1])
    ahead = Ahead(market.days[0], market.days[1], calendar)
    write_list(
        Listed(signals(market, 0), "rank.h5", model), {b: Ledger() for b in BOOKS}, ahead, now
    )
    write_fill(market.days[0], market.days[1], calendar, now)
    first = TechnicalTrade.objects.get()
    first.spent_full = None
    first.save(force_update=True)
    TechnicalBookDay.objects.filter(book=FULL, phase="fill").update(ledger=[], cash=1.0, value=1.0)
    score = market.score.copy()
    score[6] = 0.5
    market = replace(market, score=score)
    for at in range(1, 7):
        ahead = Ahead(market.days[at], market.days[at + 1], calendar)
        ledgers = {book: stored_ledger(book) for book in BOOKS}
        write_list(Listed(signals(market, at), "rank.h5", model), ledgers, ahead, now)
        write_fill(market.days[at], market.days[at + 1], calendar, now)
        rows = list(TechnicalTrade.objects.order_by("entry_date")[:2])
        assert [row.entry_date for row in rows] == market.days[1:3]
        assert [(row.spent_full is None, row.spent_discounted is None) for row in rows] == [
            (True, False),
            (False, True),
        ]
    early, late = rows
    assert early.exit_date is None
    assert (late.exit_date, late.exit_reason) == (market.days[7], "check")
    assert late.net_full is not None
    assert (late.net_discounted, early.net_full, early.net_discounted) == (None, None, None)
    again = TechnicalTrade.objects.get(entry_date=market.days[7])
    assert (again.spent_full is None, again.spent_discounted) == (False, None)


def test_traded_counts_prices_times_shares_without_fees_and_the_delisting() -> None:
    market = replace(flat_market(6), delist={0: 3})
    calendar = save(market, 0)

    mornings(market, calendar)

    full, discounted = fills(FULL), fills(DISCOUNTED)
    bought = 0.1 * (1 - 0.001425)
    assert [row.traded for row in full] == pytest.approx([bought, 0, 0, bought, 0])
    assert [(row.buys, row.sells) for row in full] == [(1, 0), (0, 0), (0, 0), (0, 1), (0, 0)]
    shares = 0.1 * (1 - 0.28 * 0.001425) / 100.5
    assert discounted[0].traded == pytest.approx(shares * 100.5)
    line = TechnicalTrade.objects.get()
    assert (line.exit_reason, line.exit_price) == ("delisted", None)


def test_a_day_without_scores_is_listed_and_filled_as_such() -> None:
    score = np.ones((4, 1))
    score[1] = np.nan
    market = flat_market(4, score=score)
    calendar = save(market, 0)

    mornings(market, calendar)

    lists = TechnicalBookDay.objects.filter(book=FULL, phase="list").order_by("signal_date")
    assert [row.status for row in lists] == ["listed", "no_prediction", "listed", "listed"]
    assert [row.status for row in fills(FULL)] == ["traded", "idle", "traded"]


def rows(found: QuerySet[Any]) -> list[dict[str, Any]]:
    return [dict(row) for row in found.values()]


def test_a_rewritten_history_never_changes_a_stored_row() -> None:
    market = busy_market(EX)
    calendar = save(market, known=0)
    seen: list[list[dict[str, Any]]] = []

    def stored(at: int) -> None:
        pass_ex_days(market, at)
        now = [
            rows(TechnicalBookDay.objects.order_by("book", "signal_date", "phase")),
            rows(TechnicalSignal.objects.order_by("date", "stock_id")),
            rows(TechnicalTrade.objects.exclude(exit_date=None).order_by("signal_date")),
        ]
        for before, after in zip(seen, now, strict=bool(seen)):
            assert all(row in after for row in before)
        seen[:] = now

    mornings(replace(market, days=market.days[:30]), calendar, before=stored)

    assert DailyPrice.objects.filter(adj_factor__lt=1).exists()

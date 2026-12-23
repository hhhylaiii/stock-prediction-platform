"""A small random market in the database, whose adjusted prices can be rewritten as days pass."""

from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np
from django.db.models import F

from apps.market.calendar import TradingDays
from apps.market.models import DailyPrice, StockMaster, TradingCalendar
from apps.research.models import TechnicalModel, TechnicalSignal
from apps.research.technical.book import Quotes
from apps.research.technical.daybook import fill_quotes
from apps.research.technical.pivots import Grid, Mask
from tests.research.conftest import weekday_calendar

START = date(2026, 3, 2)
SPAN = weekday_calendar(date(2026, 1, 1), date(2026, 12, 31))


@dataclass(frozen=True)
class Market:
    """Raw prices, scores and raw ATRs by day and stock; ex names each stock's ex-dividend day.

    An ex-dividend day drops the raw prices by its size and rewrites every earlier factor.
    """

    days: list[date]
    stocks: list[str]
    opens: Grid
    highs: Grid
    lows: Grid
    closes: Grid
    halted: Mask
    score: Grid
    atr: Grid
    ex: dict[tuple[int, int], float] = field(default_factory=dict)
    delist: dict[int, int] = field(default_factory=dict)

    def factor(self, known: int) -> Grid:
        """The factors as read after the known row's close."""
        out = np.ones(self.closes.shape)
        for (day, k), size in self.ex.items():
            if day <= known:
                out[:day, k] *= size
        return out


def random_market(days: int = 90, names: int = 30, seed: int = 11) -> Market:
    """Steps of up to 6%, 2% of the bars halted, one stock that keeps the best score."""
    rng = np.random.default_rng(seed)
    closes = 100 * np.exp(np.cumsum(rng.uniform(-0.04, 0.04, (days, names)), axis=0))
    before = np.vstack([closes[:1], closes[:-1]])
    opens = before * np.exp(rng.uniform(-0.02, 0.02, closes.shape))
    score = rng.random(closes.shape)
    score[:, names // 2] = 1.0
    return Market(
        days=list(SPAN.between(START, date(2026, 12, 31)))[:days],
        stocks=[str(1101 + k) for k in range(names)],
        opens=opens,
        highs=np.maximum(opens, closes) * 1.005,
        lows=np.minimum(opens, closes) * 0.995,
        closes=closes,
        halted=rng.random(closes.shape) < 0.02,
        score=score,
        atr=rng.uniform(1.0, 4.0, closes.shape),
    )


def with_dividends(market: Market, ex: dict[tuple[int, int], float]) -> Market:
    """The same market with raw prices that fall by each ex-dividend day's size."""
    drop = np.ones(market.closes.shape)
    for (day, k), size in ex.items():
        drop[day:, k] *= size
    grids = {name: getattr(market, name) * drop for name in ("opens", "highs", "lows", "closes")}
    return replace(market, atr=market.atr * drop, ex=ex, **grids)


def save(market: Market, known: int) -> TradingDays:
    """Stocks, calendar and every bar, with the factors as read after the known row's close."""
    TradingCalendar.objects.bulk_create(
        TradingCalendar(date=day, is_trading_day=open_) for day, open_ in SPAN.all_days()
    )
    StockMaster.objects.bulk_create(
        StockMaster(
            stock_id=stock,
            name=stock,
            market="TWSE",
            industry="半導體業",
            list_date=date(2020, 1, 2),
            delist_date=market.days[market.delist[k]] if k in market.delist else None,
        )
        for k, stock in enumerate(market.stocks)
    )
    factor = market.factor(known)
    DailyPrice.objects.bulk_create(
        DailyPrice(
            stock_id=stock,
            date=day,
            **{
                name: round(float(getattr(market, f"{name}s")[at, k]), 2)
                for name in ("open", "high", "low", "close")
            },
            volume=1_000_000,
            turnover=100_000_000,
            adj_factor=float(factor[at, k]),
        )
        for at, day in enumerate(market.days)
        for k, stock in enumerate(market.stocks)
        if not market.halted[at, k] and at < market.delist.get(k, len(market.days))
    )
    return TradingDays.from_db()


def pass_ex_days(market: Market, at: int) -> None:
    """The rewrite of the row's own ex-dividend days, as the adjustment job makes it."""
    for (day, k), size in market.ex.items():
        if day == at:
            DailyPrice.objects.filter(stock_id=market.stocks[k], date__lt=market.days[day]).update(
                adj_factor=F("adj_factor") * size
            )


def one_read(market: Market, calendar: TradingDays, first: int) -> Quotes:
    """The whole market in one read, with every day's score and ATR as the lists stored them."""
    held = dict.fromkeys(market.stocks, market.days[0])
    quotes = fill_quotes([], held, market.days[-2], market.days[-1], calendar)
    traded = quotes.traded
    score = np.where(traded, market.score, np.nan)
    score[:first] = np.nan
    return replace(quotes, score=score, atr=np.where(traded, market.atr, np.nan) * quotes.factor)


def signals(market: Market, at: int) -> list[TechnicalSignal]:
    """The day's stored pool: the stocks that traded and carry a score."""
    rows = []
    order = 0
    for k in np.argsort(-market.score[at], kind="stable"):
        gone = at >= market.delist.get(int(k), len(market.days))
        if market.halted[at, k] or gone or not np.isfinite(market.score[at, k]):
            continue
        order += 1
        close, atr = round(float(market.closes[at, k]), 2), float(market.atr[at, k])
        rows.append(
            TechnicalSignal(
                date=market.days[at],
                stock_id=market.stocks[k],
                tech_score=0.5,
                tech_pct=0.5,
                platform_pct=0.5,
                platform_pct_universe=0.5,
                pct_sum=1.0,
                rank_pct=float(market.score[at, k]),
                buy_order=order,
                entry_ref=close,
                atr=atr,
                stop=close - 3 * atr,
                target_ref=close + 6 * atr,
            )
        )
    return rows


def frozen_model(first_signal: date) -> TechnicalModel:
    as_of = SPAN.shift(first_signal, -1)
    return TechnicalModel.objects.create(
        run_id=f"technical-{as_of}",
        as_of=as_of,
        train_start=date(2011, 1, 14),
        train_end=SPAN.shift(as_of, -11),
        rows=1,
        path=f"technical/technical-{as_of}.txt",
        sha256="0" * 64,
        recipe={},
        first_signal=first_signal,
    )

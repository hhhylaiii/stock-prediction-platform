"""A few stocks with years of bars in the database: long enough to list, to train and to score."""

from collections.abc import Mapping
from datetime import date

import numpy as np

from apps.etl.models import EtlRun
from apps.market.calendar import TradingDays
from apps.market.models import DailyPrice, MarketHistory, StockMaster, TradingCalendar
from apps.research.models import ModelObjective, ModelRun, Prediction
from tests.research.conftest import weekday_calendar

SPAN = weekday_calendar(date(2022, 1, 3), date(2026, 12, 31))
DAYS = list(SPAN.between(date(2022, 1, 3), date(2025, 12, 31)))[:900]
STOCKS = [str(2201 + k) for k in range(14)]
NEW, REUSED, THIN, CHEAP = 10, 11, 12, 13
EX = {(700, 0): 0.93, (895, 1): 0.9, (897, 2): 0.95}


def save_history(seed: int = 4) -> TradingDays:
    """One new listing, one code used again, one thin stock, one cheap one, halts and dividends."""
    rng = np.random.default_rng(seed)
    shape = (len(DAYS), len(STOCKS))
    drift = np.cumsum(rng.normal(0, 0.012, shape), axis=0)
    closes = np.array([100.0] * CHEAP + [5.0]) * np.exp(drift - 0.02 * np.abs(drift))
    opens = closes * np.exp(rng.normal(0, 0.004, shape))
    factor = np.ones(shape)
    for (day, k), size in EX.items():
        closes[day:, k] *= size
        opens[day:, k] *= size
        factor[:day, k] *= size
    halted = rng.random(shape) < 0.01
    halted[-12:] = False
    halted[: len(DAYS) - 120, NEW] = True
    halted[250:790, REUSED] = True
    highs = np.maximum(opens, closes) * (1 + rng.uniform(0, 0.01, shape))
    lows = np.minimum(opens, closes) * (1 - rng.uniform(0, 0.01, shape))
    turnover = np.where(np.arange(shape[1]) == THIN, 20_000_000, 100_000_000)
    volume = rng.integers(500_000, 3_000_000, shape)
    TradingCalendar.objects.bulk_create(
        TradingCalendar(date=day, is_trading_day=open_) for day, open_ in SPAN.all_days()
    )
    StockMaster.objects.bulk_create(
        StockMaster(
            stock_id=stock,
            name=stock,
            market="TWSE",
            industry="半導體業",
            list_date=DAYS[-120] if k == NEW else date(2020, 1, 2),
        )
        for k, stock in enumerate(STOCKS)
    )
    MarketHistory.objects.bulk_create(
        MarketHistory(stock_id=stock, start_date=date(2020, 1, 2), market="TWSE")
        for stock in STOCKS
    )
    land(DAYS[0], DAYS[-1])
    DailyPrice.objects.bulk_create(
        DailyPrice(
            stock_id=stock,
            date=day,
            open=round(float(opens[at, k]), 2),
            high=round(float(highs[at, k]), 2),
            low=round(float(lows[at, k]), 2),
            close=round(float(closes[at, k]), 2),
            volume=int(volume[at, k]),
            turnover=int(turnover[k]),
            adj_factor=float(factor[at, k]),
        )
        for at, day in enumerate(DAYS)
        for k, stock in enumerate(STOCKS)
        if not halted[at, k]
    )
    return TradingDays.from_db()


def land(first: date, last: date) -> None:
    """Successful runs of both markets' prices and dividends over the days."""
    EtlRun.objects.bulk_create(
        EtlRun(source=source, dataset=dataset, start_date=first, end_date=last, status="success")
        for source in ("twse", "tpex")
        for dataset in ("daily_price", "dividend_event")
    )


def rank_run(run_id: str = "rank.lightgbm.h5") -> ModelRun:
    run, _ = ModelRun.objects.get_or_create(
        run_id=run_id,
        defaults={
            "run_key": "rank",
            "model_type": "lightgbm",
            "objective": ModelObjective.RANK,
            "version": "1",
            "train_start": date(2012, 1, 2),
            "train_end": date(2021, 1, 4),
            "lib_versions": {},
            "feature_hash": "0" * 64,
        },
    )
    return run


def predict(
    day: date,
    scores: Mapping[str, float | None],
    outside: tuple[str, ...] = (),
    run_id: str = "rank.lightgbm.h5",
) -> None:
    """The day's 5-day scores of the rank run; the stocks named outside are not in its universe."""
    run = rank_run(run_id)
    Prediction.objects.bulk_create(
        Prediction(
            run=run,
            stock_id=stock,
            date=day,
            horizon=5,
            score=score,
            in_universe=stock not in outside,
        )
        for stock, score in scores.items()
    )

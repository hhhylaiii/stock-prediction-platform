"""A signal day's candidate pool with its scores, order, tags and price levels."""

from dataclasses import dataclass
from datetime import date
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from apps.market.calendar import OutsideCalendarError, TradingDays
from apps.research.models import ModelObjective, Prediction, TechnicalSignal
from apps.research.panel import REUSE_GAP, load_price_panel
from apps.research.technical.book import daily_percentile, summed
from apps.research.technical.features import (
    FEATURES,
    HISTORY_BARS,
    Bars,
    Values,
    atr14,
    filled_bars,
    score_features,
)
from apps.research.technical.levels import Levels, support_resistance
from apps.research.technical.model import score
from apps.research.technical.pivots import Grid, Rows
from apps.research.technical.pool import pool_mask
from apps.research.technical.position import stop_price, target_price
from apps.research.technical.setups import tag_masks
from apps.research.universe import load_universe_panel

HORIZON = 5
KEYS = ["stock_id", "segment"]
BAR_COLUMNS = ("adj_open", "adj_high", "adj_low", "adj_close", "volume")


@dataclass(frozen=True)
class Platform:
    """The day's 5-day rank scores as percentiles of the whole universe, by stock."""

    universe_pct: pd.Series
    run_id: str


@dataclass(frozen=True)
class History:
    """Each pool stock's filled bars through the signal day, on adjusted prices."""

    days: list[date]
    bars: list[Bars]

    def grid(self, name: str) -> Grid:
        return np.column_stack([getattr(bar, name) for bar in self.bars])


def platform_scores(day: date) -> Platform:
    """The serving rank run's stored predictions; a stock outside its universe has none."""
    found = Prediction.objects.filter(
        run__objective=ModelObjective.RANK, horizon=HORIZON, date=day
    ).values_list("stock_id", "run_id", "in_universe", "score")
    rows = pd.DataFrame(list(found), columns=["stock_id", "run_id", "in_universe", "score"])
    if rows["stock_id"].duplicated().any():
        raise ValueError(f"{day} has rank predictions of more than one run")
    scored = rows[rows["in_universe"].eq(True)].set_index("stock_id")["score"].astype("float64")
    return Platform(scored.rank(pct=True), ",".join(sorted(set(rows["run_id"]))))


def _history_start(calendar: TradingDays, day: date) -> date:
    """HISTORY_BARS sessions, and as many more as a listing may halt before its first bar."""
    try:
        return calendar.shift(day, 1 - HISTORY_BARS - REUSE_GAP)
    except OutsideCalendarError:
        return calendar.start


def load_history(pool: pd.DataFrame, day: date, calendar: TradingDays) -> History:
    """The bars of the pool's listings, in the pool's order."""
    start = _history_start(calendar, day)
    days = list(calendar.between(start, day))
    stocks = pool["stock_id"].tolist()
    panel = load_price_panel(calendar, start, day, stocks).merge(pool[KEYS], on=KEYS)
    wide = {
        name: panel.pivot(index="date", columns="stock_id", values=name)
        .reindex(index=days, columns=stocks)
        .to_numpy(dtype=np.float64)
        for name in BAR_COLUMNS
    }
    return History(
        days, [filled_bars(*(wide[name][:, k] for name in BAR_COLUMNS)) for k in range(len(stocks))]
    )


def last_features(history: History, levels: Levels) -> np.ndarray:
    """The signal day's features, cut to float32 as the training rows are."""
    rows = [
        score_features(bar, levels.support[:, k], levels.resistance[:, k]).iloc[-1]
        for k, bar in enumerate(history.bars)
    ]
    return pd.DataFrame(rows, columns=list(FEATURES)).to_numpy(dtype=np.float32)


def _tags(history: History, universe_pct: Values) -> list[list[str]]:
    """Each stock's tags on the last day; the tags read the percentile of the whole universe."""
    platform = np.full((len(history.days), len(history.bars)), np.nan)
    platform[-1] = universe_pct
    masks = tag_masks(history.grid("close"), history.grid("volume"), platform)
    return [[name for name, mask in masks.items() if mask[-1, k]] for k in range(len(history.bars))]


def _known(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


@dataclass(frozen=True)
class Ranks:
    """The day's percentiles and the candidates' places, in the pool's order."""

    tech: Values
    platform: Values
    both: Values
    rank: Values
    place: dict[int, int]


def rank_pool(tech: Values, universe_pct: Values, atr: Values) -> Ranks:
    """Both models' percentiles within the pool; a stock without a rank or an ATR gets no place."""
    whole = np.ones((1, len(tech)), dtype=bool)
    tech_pct = daily_percentile(tech[None], whole)
    platform_pct = daily_percentile(universe_pct[None], whole)
    both = summed(platform_pct, tech_pct)
    rank = daily_percentile(both, whole)[0]
    known = np.isfinite(rank) & np.isfinite(atr)
    order = [int(k) for k in np.argsort(-rank, kind="stable") if known[k]]
    place = {k: number for number, k in enumerate(order, start=1)}
    return Ranks(tech_pct[0], platform_pct[0], both[0], rank, place)


def _level(prices: Grid, rows: Rows, k: int, days: list[date], factor: float) -> dict[str, Any]:
    """The last day's level on that day's raw prices, with the day it turned."""
    price = prices[-1, k]
    if not np.isfinite(price):
        return {"price": None, "day": None}
    return {"price": float(price / factor), "day": days[rows[-1, k]]}


def day_signals(
    day: date, calendar: TradingDays, model: lgb.Booster, platform: Platform
) -> list[TechnicalSignal]:
    """One row per pool stock, by stock id; prices are put back on the day's raw prices."""
    panel = load_universe_panel(calendar, day, day)
    if not panel["has_bar"].any():
        raise ValueError(f"daily_price has no bar on {day}")
    pool = panel[pool_mask(panel)].reset_index(drop=True)
    if pool.empty:
        return []
    history = load_history(pool, day, calendar)
    levels = support_resistance(*(history.grid(name) for name in ("high", "low", "close")))
    tech = score(model, last_features(history, levels))
    universe_pct = platform.universe_pct.reindex(pool["stock_id"]).to_numpy(dtype=np.float64)
    factor = pool["adj_factor"].to_numpy(dtype=np.float64)
    atr = np.array([atr14(bar)[-1] for bar in history.bars]) / factor
    ranks = rank_pool(tech, universe_pct, atr)
    tags = _tags(history, universe_pct)
    rows = []
    for k, stock in enumerate(pool["stock_id"]):
        entry, known = float(pool["close"].iloc[k]), _known(atr[k])
        under = _level(levels.support, levels.support_row, k, history.days, factor[k])
        over = _level(levels.resistance, levels.resistance_row, k, history.days, factor[k])
        rows.append(
            TechnicalSignal(
                date=day,
                stock_id=stock,
                tech_score=float(tech[k]),
                tech_pct=float(ranks.tech[k]),
                platform_pct=_known(ranks.platform[k]),
                platform_pct_universe=_known(universe_pct[k]),
                pct_sum=_known(ranks.both[k]),
                rank_pct=_known(ranks.rank[k]),
                buy_order=ranks.place.get(k),
                entry_ref=entry,
                atr=known,
                stop=None if known is None else stop_price(entry, known),
                target_ref=None if known is None else target_price(entry, known),
                support=under["price"],
                support_date=under["day"],
                resistance=over["price"],
                resistance_date=over["day"],
                tags=tags[k],
            )
        )
    return rows

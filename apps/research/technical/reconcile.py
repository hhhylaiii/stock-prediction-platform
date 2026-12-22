"""Replays the study scripts' books to check the figures of technical prereg section 7.

This follows roll2.py and rollstop.py, not the preregistered rules: the pool leaves out stocks
that cannot be bought on the next open, and a check missed on a halt sells without a new look.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from apps.market.models import IndexId
from apps.research.technical.fills import Bar, Fill, exit_fill
from apps.research.technical.levels import carry
from apps.research.technical.pivots import Grid, Mask, Rows
from apps.research.technical.study_data import ending, verified

FIRST_YEAR = 2016
YEAR_DAYS = 245
SLOTS = 10
ENTRIES = 2
LOOKED_AT = 8
CHECK_EVERY = 5
CAP = 20
KEEP_AT = 0.90
STOP_ATRS = 3.0
SIDE_COST = (0.0038 + 0.0043) / 2
CASH_FLOOR = 1e-9
LIMIT_SLACK = 1.0001
PERSISTENCE = 0.97
TOLERANCE = 0.5
FILES = (
    "data/m.npz",
    "data/s.npz",
    "data/index.parquet",
    "data/fw2.npz",
    "data/ml.npy",
    "pred_X5.npy",
)
TECHNICAL, PLATFORM, COMBINED = "technical", "platform", "combined"
RANDOM = "random"
Prices = npt.NDArray[np.float32]


@dataclass(frozen=True)
class Study:
    """Day by stock grids of the study; prices are adjusted, gaps stand at the last close."""

    days: pd.DatetimeIndex
    opens: Prices
    highs: Prices
    lows: Prices
    closes: Prices
    atr: Prices
    support: Prices
    resistance: Prices
    traded: Mask
    limit_up_open: Mask
    limit_down_close: Mask
    index: Grid

    @property
    def start(self) -> int:
        """Row of the first signal day."""
        return int(np.argmax(self.days.year >= FIRST_YEAR))

    def bar(self, day: int, name: int) -> Bar:
        return Bar(
            open=float(self.opens[day, name]),
            high=float(self.highs[day, name]),
            low=float(self.lows[day, name]),
            traded=bool(self.traded[day, name]),
            limit_up_open=bool(self.limit_up_open[day, name]),
            limit_down_close=bool(self.limit_down_close[day, name]),
        )


@dataclass(frozen=True)
class Picks:
    """Pool cells of the study and the two models' raw scores on them."""

    rows: Rows
    names: Rows
    technical: Grid
    platform: Grid


@dataclass(frozen=True)
class Version:
    """One row of prereg section 7 and the figures printed there."""

    name: str
    score: str
    annual: float
    drawdown: float
    stop_atrs: float | None = None
    cap: int = CAP
    seed: int = 0


VERSIONS = (
    Version("prereg_rules", COMBINED, 27.3, -29.0, stop_atrs=STOP_ATRS),
    Version("no_stop", COMBINED, 27.9, -28.6),
    Version("no_stop_sold_day_5", COMBINED, 10.1, -37.7, cap=CHECK_EVERY),
    Version("platform_only_no_stop", PLATFORM, 15.2, -35.8),
    Version("technical_only_no_stop", TECHNICAL, 13.0, -36.6),
    Version("random_0_no_stop", RANDOM, -1.3, -42.5, seed=0),
    Version("random_1_no_stop", RANDOM, -0.7, -33.3, seed=1),
    Version("random_2_no_stop", RANDOM, 0.9, -55.2, seed=2),
)
INDEX_ROW = Version(IndexId.TAIEX_TR.value, "", 16.6, -28.6)


@dataclass(frozen=True)
class Position:
    bought: int
    shares: float
    stop: float | None
    due: bool = False


@dataclass(frozen=True)
class State:
    cash: float
    held: Mapping[int, Position]


@dataclass(frozen=True)
class Market:
    """What one version trades on: the study, open marks and percentile scores."""

    study: Study
    marks: Grid
    scores: Grid
    version: Version


def load_study(folder: Path, end: date) -> tuple[Study, Picks]:
    """The study's checked matrices, refused unless their last day is end."""
    matrices, signals, index, cells, platform, technical = verified(folder, FILES)
    with np.load(matrices) as raw, np.load(signals) as bars:
        days = ending(pd.DatetimeIndex(raw["days"]), end)
        limit_down = raw["limit_down"] * raw["adj_factor"] * LIMIT_SLACK
        study = Study(
            days=days,
            opens=bars["O"],
            highs=bars["H"],
            lows=bars["L"],
            closes=bars["C"],
            atr=bars["ATR"],
            support=bars["SUP"],
            resistance=bars["RES"],
            traded=bars["bar"],
            limit_up_open=raw["limit_up_open"],
            limit_down_close=bars["C"] <= limit_down,
            index=index_levels(index, days),
        )
    with np.load(cells) as pool:
        rows, names = pool["t"], pool["n"]
    scores = np.load(platform)[rows, names].astype(np.float64)
    return study, Picks(rows, names, np.load(technical), scores)


def index_levels(path: Path, days: pd.DatetimeIndex) -> Grid:
    """TAIEX_TR closes of the days, carried over missing ones."""
    table = pd.read_parquet(path)
    levels = table[table["i"] == IndexId.TAIEX_TR].set_index("date")["c"]
    levels.index = pd.to_datetime(levels.index)
    return np.asarray(levels.reindex(days).ffill(), dtype=np.float64)


def _daily_rank(values: Grid, rows: Rows) -> Grid:
    ranked = pd.Series(values).groupby(rows).rank(pct=True)
    return np.asarray(ranked, dtype=np.float64)


def score_grids(picks: Picks, shape: tuple[int, int]) -> dict[str, Grid]:
    """Daily percentiles of each model and of the sum of both, as day by stock grids."""
    technical = _daily_rank(picks.technical, picks.rows)
    platform = _daily_rank(picks.platform, picks.rows)
    combined = _daily_rank(technical + platform, picks.rows)
    out = {}
    for name, values in ((TECHNICAL, technical), (PLATFORM, platform), (COMBINED, combined)):
        grid = np.full(shape, np.nan)
        grid[picks.rows, picks.names] = values
        out[name] = grid
    return out


def random_scores(scored: Mask, seed: int) -> Grid:
    """Percentiles of persistent noise on the scored cells."""
    rng = np.random.default_rng(seed)
    noise = np.empty(scored.shape)
    noise[0] = rng.standard_normal(scored.shape[1])
    for day in range(1, len(noise)):
        fresh = rng.standard_normal(scored.shape[1])
        noise[day] = PERSISTENCE * noise[day - 1] + (1 - PERSISTENCE**2) ** 0.5 * fresh
    kept = pd.DataFrame(np.where(scored, noise, np.nan))
    return kept.rank(axis=1, pct=True).to_numpy(dtype=np.float64)


def _checked(market: Market, day: int, name: int, position: Position) -> Position:
    """The position marked due when this open must sell it."""
    age = day - position.bought
    if position.due or age >= market.version.cap:
        return replace(position, due=True)
    if age < CHECK_EVERY or age % CHECK_EVERY:
        return position
    kept = market.scores[day - 1, name] >= KEEP_AT
    halted = not market.study.bar(day, name).sellable
    return replace(position, due=halted or not kept)


def _settle(market: Market, day: int, state: State, wanted: Callable[[Fill], bool]) -> State:
    """The state after the fills wanted in this phase of the session."""
    cash, held = state.cash, {}
    for name, position in state.held.items():
        fill = exit_fill(market.study.bar(day, name), position.stop, position.due)
        if fill is None or not wanted(fill):
            held[name] = position
        else:
            cash += position.shares * fill.price * (1 - SIDE_COST)
    return State(cash, held)


def _worth(market: Market, day: int, state: State) -> float:
    return state.cash + sum(p.shares * float(market.marks[day, n]) for n, p in state.held.items())


def _chosen(market: Market, day: int, held: Mapping[int, Position]) -> list[int]:
    """New names from the best LOOKED_AT buyable scores of the day before."""
    study, scores = market.study, market.scores[day - 1]
    open_to_buy = study.traded[day] & ~study.limit_up_open[day]
    names = np.flatnonzero(np.isfinite(scores) & open_to_buy)
    best = names[np.argsort(-scores[names])][:LOOKED_AT]
    return [int(n) for n in best if n not in held][: min(ENTRIES, SLOTS - len(held))]


def _bought(market: Market, day: int, state: State, worth: float) -> State:
    cash, held = state.cash, dict(state.held)
    atrs = market.version.stop_atrs
    for name in _chosen(market, day, state.held):
        spent = min(cash, worth / SLOTS)
        if spent < CASH_FLOOR:
            break
        price = float(market.marks[day, name])
        atr = float(market.study.atr[day - 1, name])
        stop = None if atrs is None else price - atrs * atr
        held[name] = Position(day, spent * (1 - SIDE_COST) / price, stop)
        cash -= spent
    return State(cash, held)


def replay(study: Study, scores: Grid, version: Version) -> pd.Series:
    """Worth of the version's book at each open, before that open's entries."""
    marks = carry(np.where(study.traded, study.opens, np.nan))
    market = Market(study, marks, scores, version)
    state = State(1.0, {})
    worths = []
    first, last = study.start + 1, len(study.days) - 1
    for day in range(first, last):
        held = {n: _checked(market, day, n, p) for n, p in state.held.items()}
        state = _settle(market, day, State(state.cash, held), lambda fill: fill.at_open)
        worths.append(_worth(market, day, state))
        state = _bought(market, day, state, worths[-1])
        state = _settle(market, day, state, lambda fill: fill.stopped)
    return pd.Series(worths, index=study.days[first:last])


def index_worth(study: Study) -> pd.Series:
    """Index growth to the day after each day, as the study dated it."""
    levels = pd.Series(study.index, index=study.days)
    growth = levels.shift(-1).fillna(levels.iloc[-1]) / levels.iloc[study.start]
    return growth.iloc[study.start :]


def figures(returns: pd.Series, worths: pd.Series) -> dict[str, float]:
    """Annual return and largest drawdown in percent."""
    annual = float(np.prod(1 + returns)) ** (YEAR_DAYS / len(returns)) - 1
    drawdown = float((worths / worths.cummax() - 1).min())
    return {"annual": 100 * annual, "drawdown": 100 * drawdown}


def _row(version: Version, returns: pd.Series, worths: pd.Series) -> dict[str, object]:
    found = figures(returns, worths)
    gap = max(abs(found["annual"] - version.annual), abs(found["drawdown"] - version.drawdown))
    years = (1 + returns).groupby(pd.DatetimeIndex(returns.index).year).prod() - 1
    return {
        "book": version.name,
        "annual": found["annual"],
        "prereg_annual": version.annual,
        "drawdown": found["drawdown"],
        "prereg_drawdown": version.drawdown,
        "within": gap <= TOLERANCE,
        **{str(year): 100 * value for year, value in years.items()},
    }


def reconcile(study: Study, picks: Picks) -> pd.DataFrame:
    """Every row of prereg section 7 replayed next to the printed figures."""
    grids = score_grids(picks, study.closes.shape)
    rows = []
    for version in VERSIONS:
        if version.score == RANDOM:
            scores = random_scores(np.isfinite(grids[COMBINED]), version.seed)
        else:
            scores = grids[version.score]
        worths = replay(study, scores, version)
        rows.append(_row(version, worths.pct_change().dropna(), worths))
    worths = index_worth(study)
    returns = (worths / worths.shift(1).fillna(1.0)) - 1
    rows.append(_row(INDEX_ROW, returns, worths))
    return pd.DataFrame(rows)

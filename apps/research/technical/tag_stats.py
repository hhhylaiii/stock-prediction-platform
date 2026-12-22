"""How each tag's candidates did over the five-day hold, next to the pool of the same days."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from apps.research.technical.book import Quotes
from apps.research.technical.costs import Costs
from apps.research.technical.levels import carry
from apps.research.technical.pivots import Grid, Mask

ENTRY = 1
EXIT = 6
LAST_EXIT = 11


def _ahead(grid: Grid, days: int) -> Grid:
    out = np.full(grid.shape, np.nan)
    out[:-days] = grid[days:]
    return out


def hold_returns(quotes: Quotes, costs: Costs) -> Grid:
    """Net return of a signal bought at the next open and sold at the open of its sixth day.

    A sale that cannot trade waits up to five days, then takes the last close. NaN where the
    next open cannot be bought or the wait would pass the last day.
    """
    factor = carry(quotes.factor)
    locked = quotes.limit_down_close & (quotes.highs == quotes.lows)
    opens = quotes.opens / factor
    sales = np.where(quotes.traded & ~locked, costs.sold_at(opens) * factor, np.nan)
    entries = np.where(
        quotes.traded & ~quotes.limit_up_open, costs.bought_at(opens) * factor, np.nan
    )
    received = _ahead(sales, EXIT)
    for later in range(EXIT + 1, LAST_EXIT + 1):
        received = np.where(np.isnan(received), _ahead(sales, later), received)
    closes = costs.sold_at(quotes.marks / factor) * factor
    received = np.where(np.isnan(received), _ahead(closes, LAST_EXIT), received)
    received[max(len(received) - LAST_EXIT, 0) :] = np.nan
    kept = (1 - costs.buy_fee) * (1 - costs.sell_fee)
    result: Grid = received / _ahead(entries, ENTRY) * kept - 1
    return result


def _daily_mean(returns: Grid, chosen: Mask) -> pd.Series:
    """Mean of the chosen cells of each day; NaN on a day without one."""
    return pd.DataFrame(np.where(chosen, returns, np.nan)).mean(axis=1)


def tag_stats(
    returns: Grid, pool: Mask, tags: Mapping[str, Mask]
) -> dict[str, dict[str, float | None]]:
    """Trades, win rate, mean return and mean daily excess over the whole pool, in percent."""
    counted = pool & np.isfinite(returns)
    control = _daily_mean(returns, counted)
    return {name: _record(returns, counted & tag, control) for name, tag in tags.items()}


def _record(returns: Grid, chosen: Mask, control: pd.Series) -> dict[str, float | None]:
    values = returns[chosen]
    if not len(values):
        return {"trades": 0, "win_rate": None, "mean": None, "excess": None}
    excess = (_daily_mean(returns, chosen) - control).dropna()
    return {
        "trades": len(values),
        "win_rate": 100 * float((values > 0).mean()),
        "mean": 100 * float(values.mean()),
        "excess": 100 * float(excess.mean()),
    }

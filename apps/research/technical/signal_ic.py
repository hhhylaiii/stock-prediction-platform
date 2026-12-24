"""Daily rank IC of the stored technical and composite scores (technical prereg section 6).

The prereg names no return to rank against. It is the technical model's own target (section 2.2),
chosen on 2026-12-23, before the first list was written.
"""

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from apps.market.calendar import TradingDays
from apps.research.metrics.ic import daily_rank_ic
from apps.research.panel import load_price_panel
from apps.research.pricelimit import apply_price_limits
from apps.research.technical.models import TechnicalSignal
from apps.research.technical.pool import settled_returns
from apps.research.technical.targets import SETTLE_DAYS, target_percentiles

KEYS = ["date", "stock_id"]
SCORES = {"technical score": "tech_score", "composite score": "rank_pct"}


@dataclass(frozen=True)
class SignalIC:
    """The settled signal days in order and each score's IC on those that have one."""

    days: list[date]
    daily: dict[str, pd.Series]

    def first(self, count: int) -> dict[str, pd.Series]:
        """Each score's IC on the first count settled signal days."""
        chosen = self.days[:count]
        return {name: ic[ic.index.isin(chosen)] for name, ic in self.daily.items()}


def signal_ic(calendar: TradingDays, days: list[date]) -> SignalIC:
    """The IC of each signal day of the days whose target is settled on their prices."""
    settled = days[: max(len(days) - SETTLE_DAYS, 0)]
    rows = TechnicalSignal.objects.filter(date__in=settled).order_by(*KEYS)
    columns = [*KEYS, *SCORES.values()]
    pool = pd.DataFrame(list(rows.values_list(*columns)), columns=columns)
    if pool.empty:
        return SignalIC(settled, {name: pd.Series(dtype="float64") for name in SCORES})
    stocks = sorted(set(pool["stock_id"]))
    panel = apply_price_limits(load_price_panel(calendar, days[0], days[-1], stocks))
    made = settled_returns(panel, np.array(days, dtype="datetime64[D]"))
    frame = pool.merge(made, on=KEYS, how="left", validate="one_to_one").astype(
        dict.fromkeys(SCORES.values(), "float64")
    )
    target = target_percentiles(
        frame["date"].to_numpy(dtype="datetime64[D]"), frame["return"].to_numpy(dtype="float64")
    )
    frame = frame.assign(target=target)
    daily = {name: daily_rank_ic(frame, column, "target") for name, column in SCORES.items()}
    return SignalIC(settled, daily)

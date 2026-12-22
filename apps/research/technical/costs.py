"""The two cost ledgers of the shadow book (technical prereg section 4)."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from apps.research.metrics.deciles import BUY_COST, SELL_COST
from apps.research.pricelimit import tick_size

FEE_SHARE = 0.28
OPEN_PLACES = 2
STOP_PLACES = 4
Prices = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Costs:
    """Fees of each side and the ticks lost to slippage, on raw prices.

    Rounding to places only picks the tick; the price itself is never rounded.
    """

    name: str
    buy_fee: float
    sell_fee: float
    ticks: int

    def bought_at(self, raw: Prices) -> Prices:
        return raw + self.ticks * tick_size(np.round(raw, OPEN_PLACES))

    def sold_at(self, raw: Prices, places: int = OPEN_PLACES) -> Prices:
        return raw - self.ticks * tick_size(np.round(raw, places))


GROSS = Costs("gross", 0.0, 0.0, ticks=0)
FULL = Costs("full", BUY_COST, SELL_COST, ticks=0)
DISCOUNTED = Costs(
    "discounted", FEE_SHARE * BUY_COST, FEE_SHARE * BUY_COST + (SELL_COST - BUY_COST), ticks=1
)
LEDGERS = (FULL, DISCOUNTED)

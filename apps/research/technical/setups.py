"""The three tags describing how a candidate looks (technical prereg section 5)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from apps.research.technical.levels import carry
from apps.research.technical.pivots import Grid, Mask

LONG_BLACK = "long_black"
PULLBACK = "uptrend_pullback"
VOLUME_SURGE = "volume_surge"


@dataclass(frozen=True)
class Tag:
    """Lowest platform rank percentile the tag was measured at."""

    name: str
    platform_at: float


TAGS = (Tag(LONG_BLACK, 0.90), Tag(PULLBACK, 0.90), Tag(VOLUME_SURGE, 0.70))


def _change(closes: pd.DataFrame, days: int) -> pd.DataFrame:
    return closes / closes.shift(days) - 1


def peer_masks(platform_pct: Grid) -> dict[str, Mask]:
    """Each tag's days and stocks ranked high enough to carry it, whatever their bars look like."""
    return {tag.name: platform_pct >= tag.platform_at for tag in TAGS}


def tag_masks(close: Grid, volume: Grid, platform_pct: Grid) -> dict[str, Mask]:
    """Each tag's days and stocks from adjusted closes; a halt has no close and no volume."""
    closes = pd.DataFrame(carry(close))
    volumes = pd.DataFrame(np.where(closes.isna(), np.nan, np.nan_to_num(volume)))
    average = closes.rolling(60).mean()
    usual = volumes.rolling(20).mean().shift(1)
    day = _change(closes, 1)
    shapes = {
        LONG_BLACK: day < -0.05,
        PULLBACK: (average > average.shift(5)) & (closes > average) & (_change(closes, 3) < -0.05),
        VOLUME_SURGE: (volumes > 2 * usual) & (day > 0.02),
    }
    peers = peer_masks(platform_pct)
    return {name: shape.to_numpy() & peers[name] for name, shape in shapes.items()}

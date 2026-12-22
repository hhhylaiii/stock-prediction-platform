"""The 53 price and volume features of the technical score (technical/prereg.md §2).

The last HISTORY_BARS bars of filled_bars, cut after filling, give the whole history's values to
within 1e-6 of each value, or 1e-9 where it is a running sum's rounding residue.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
import talib
from talib import MA_Type

Values = npt.NDArray[np.float64]
Columns = dict[str, Values]

RETURN_DAYS = (1, 2, 3, 5, 10, 20, 60, 120)
AVERAGE_DAYS = (5, 10, 20, 60, 120, 240)
EXTREME_DAYS = (20, 60, 250)
RSI_DAYS = (14, 2, 5)
SESSION_DAYS = (5, 20)
WILDER_DAYS = 14
MONTH = 20
HISTORY_BARS = 500

FEATURES = (
    *(f"ret{days}" for days in RETURN_DAYS),
    *(f"bias{days}" for days in AVERAGE_DAYS),
    "slope20",
    "slope60",
    "atrp",
    "atr5_20",
    *(f"rsi{days}" for days in RSI_DAYS),
    "adx",
    "di",
    "dif",
    "hist",
    "dhist",
    "k",
    "kd",
    "cci",
    "mfi",
    "bbp",
    "bbw",
    "clv",
    "body",
    "gap",
    "intr",
    "rng",
    "ovn5",
    "int5",
    "ovn20",
    "int20",
    "vr",
    "vr5",
    "obv20",
    *(f"{side}{days}" for days in EXTREME_DAYS for side in ("hi", "lo")),
    "vol20",
    "dsup",
    "dres",
)


@dataclass(frozen=True)
class Bars:
    """One listing's adjusted daily bars, oldest first; only leading closes may be missing."""

    open: Values
    high: Values
    low: Values
    close: Values
    volume: Values

    def __post_init__(self) -> None:
        columns = (self.open, self.high, self.low, self.close, self.volume)
        if len({column.shape for column in columns}) != 1 or self.close.ndim != 1:
            raise ValueError("bars need five one-dimensional columns of the same length")
        first = self.first
        for name, column in zip(("open", "high", "low", "close", "volume"), columns, strict=True):
            missing = np.flatnonzero(~np.isfinite(column[first:]))
            if len(missing):
                raise ValueError(f"bar {first + missing[0]} has no {name}")

    @property
    def first(self) -> int:
        """The position of the first close, or the length when there is none."""
        seen = np.isfinite(self.close)
        return int(seen.argmax()) if seen.any() else len(self.close)


def filled_bars(open_: Values, high: Values, low: Values, close: Values, volume: Values) -> Bars:
    """Bars where a day without an open and a close repeats the last close at zero volume."""
    traded = np.isfinite(close) & (np.nan_to_num(open_) > 0)
    carried = pd.Series(np.where(traded, close, np.nan)).ffill().to_numpy().astype("float64")
    return Bars(
        open=np.where(traded, open_, carried),
        high=np.where(traded, high, carried),
        low=np.where(traded, low, carried),
        close=carried,
        volume=np.where(traded, np.nan_to_num(volume), 0.0),
    )


def _seen(bars: Bars) -> Bars:
    """The bars from the first close on."""
    columns = (bars.open, bars.high, bars.low, bars.close, bars.volume)
    return Bars(*(column[bars.first :].astype("float64") for column in columns))


def atr14(bars: Bars) -> Values:
    """TA-Lib's 14-day ATR of every bar, the one behind both atrp and the book's stop."""
    seen = _seen(bars)
    values = talib.ATR(seen.high, seen.low, seen.close, WILDER_DAYS)
    return np.concatenate([np.full(bars.first, np.nan), values])


def _lag(values: Values, days: int) -> Values:
    missing = np.full(min(days, len(values)), np.nan)
    return np.concatenate([missing, values[: len(values) - len(missing)]])


def _over(numerator: Values, denominator: Values) -> Values:
    """The ratio, NaN where the denominator is not positive."""
    safe = np.where(denominator > 0, denominator, np.nan)
    return numerator / safe


def _trend(bars: Bars) -> Columns:
    """Returns and slopes in percent, as TA-Lib's ROC gives them; gaps to averages as ratios."""
    close = bars.close
    averages = {days: talib.SMA(close, days) for days in AVERAGE_DAYS}
    return {
        **{f"ret{days}": talib.ROC(close, days) for days in RETURN_DAYS},
        **{f"bias{days}": close / average - 1 for days, average in averages.items()},
        "slope20": talib.ROC(averages[20], 5),
        "slope60": talib.ROC(averages[60], 20),
        "vol20": talib.STDDEV(talib.ROC(close, 1), MONTH),
    }


def _oscillators(bars: Bars) -> Columns:
    high, low, close = bars.high, bars.low, bars.close
    line, _, histogram = talib.MACD(close, 12, 26, 9)
    k_line, d_line = talib.STOCH(high, low, close, 9, 5, MA_Type.EMA, 5, MA_Type.EMA)
    plus = talib.PLUS_DI(high, low, close, WILDER_DAYS)
    minus = talib.MINUS_DI(high, low, close, WILDER_DAYS)
    return {
        **{f"rsi{days}": talib.RSI(close, days) for days in RSI_DAYS},
        "adx": talib.ADX(high, low, close, WILDER_DAYS),
        "di": plus - minus,
        "dif": line / close,
        "hist": histogram / close,
        "dhist": (histogram - _lag(histogram, 1)) / close,
        "k": k_line,
        "kd": k_line - d_line,
        "cci": talib.CCI(high, low, close, 20),
        "mfi": talib.MFI(high, low, close, bars.volume, WILDER_DAYS),
    }


def _ranges(bars: Bars) -> Columns:
    high, low, close = bars.high, bars.low, bars.close
    upper, middle, lower = talib.BBANDS(close, MONTH, 2, 2)
    fast, slow = (talib.ATR(high, low, close, days) for days in (5, MONTH))
    highs = {f"hi{days}": close / talib.MAX(high, days) - 1 for days in EXTREME_DAYS}
    lows = {f"lo{days}": close / talib.MIN(low, days) - 1 for days in EXTREME_DAYS}
    return {
        "atrp": atr14(bars) / close,
        "atr5_20": _over(fast, slow),
        "bbp": _over(close - lower, upper - lower),
        "bbw": (upper - lower) / middle,
        **highs,
        **lows,
    }


def _sessions(bars: Bars) -> Columns:
    """The day's bar, and running sums of its overnight and open-to-close returns."""
    open_, close = bars.open, bars.close
    previous, span = _lag(close, 1), bars.high - bars.low
    overnight, inside = open_ / previous - 1, close / open_ - 1
    sums = {
        f"{name}{days}": talib.SUM(np.nan_to_num(steps), days)
        for days in SESSION_DAYS
        for name, steps in (("ovn", overnight), ("int", inside))
    }
    return {
        "clv": _over(close - bars.low, span),
        "body": _over(close - open_, span),
        "gap": overnight,
        "intr": inside,
        "rng": span / previous,
        **sums,
    }


def _volume(bars: Bars) -> Columns:
    volume = bars.volume
    average = talib.SMA(volume, MONTH)
    balance = talib.OBV(bars.close, volume)
    return {
        "vr": _over(volume, average),
        "vr5": _over(talib.SMA(volume, 5), average),
        "obv20": _over(balance - _lag(balance, MONTH), average * MONTH),
    }


def score_features(bars: Bars, support: Values, resistance: Values) -> pd.DataFrame:
    """The features of every bar from bars up to it; rows before the first close are NaN."""
    length, first = len(bars.close), bars.first
    if len(support) != length or len(resistance) != length:
        raise ValueError("support and resistance need one value per bar")
    if first == length:
        return pd.DataFrame(np.nan, index=range(length), columns=list(FEATURES))
    seen = _seen(bars)
    columns = {
        **_trend(seen),
        **_oscillators(seen),
        **_ranges(seen),
        **_sessions(seen),
        **_volume(seen),
        "dsup": seen.close / support[first:] - 1,
        "dres": resistance[first:] / seen.close - 1,
    }
    frame = pd.DataFrame(columns, index=range(first, length), columns=list(FEATURES))
    return frame.reindex(range(length))

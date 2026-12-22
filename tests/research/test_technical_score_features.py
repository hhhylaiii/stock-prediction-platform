import math

import numpy as np
import pandas as pd
import pytest

from apps.research.technical.features import (
    FEATURES,
    HISTORY_BARS,
    Bars,
    Values,
    atr14,
    filled_bars,
    score_features,
)

NAN = math.nan
LENGTH = 420
HALTS = (90, 91, 300)
NAMES = """
    ret1 ret2 ret3 ret5 ret10 ret20 ret60 ret120 bias5 bias10 bias20 bias60 bias120 bias240
    slope20 slope60 atrp atr5_20 rsi14 rsi2 rsi5 adx di dif hist dhist k kd cci mfi bbp bbw
    clv body gap intr rng ovn5 int5 ovn20 int20 vr vr5 obv20 hi20 lo20 hi60 lo60 hi250 lo250
    vol20 dsup dres
"""


def raw(length: int = LENGTH, lead: int = 0, seed: int = 3) -> list[Values]:
    """Open, high, low, close and volume of a random walk with halted days, NaN on both."""
    random = np.random.default_rng(seed)
    close = 50 * np.exp(np.cumsum(random.normal(0, 0.02, length)))
    open_ = close * np.exp(random.normal(0, 0.01, length))
    high = np.maximum(open_, close) * (1 + random.uniform(0, 0.02, length))
    low = np.minimum(open_, close) * (1 - random.uniform(0, 0.02, length))
    volume = random.integers(1_000, 90_000, length).astype("float64")
    columns = [open_, high, low, close, volume]
    empty = [day for day in HALTS if day < length]
    for column in columns:
        column[empty] = NAN
        column[:lead] = NAN
    return columns


def levels(length: int = LENGTH) -> tuple[Values, Values]:
    days = np.arange(length, dtype="float64")
    return 30 + days / 100, np.where(days % 7 == 0, NAN, 90 + days / 100)


def features(columns: list[Values]) -> Values:
    return score_features(filled_bars(*columns), *levels(len(columns[0]))).to_numpy()


def flat(length: int, price: float = 20.0) -> Bars:
    prices = np.full(length, price)
    return Bars(prices, prices, prices, prices, np.full(length, 1_000.0))


def value(columns: list[Values], name: str, day: int = -1) -> float:
    return float(features(columns)[day, FEATURES.index(name)])


def wilder(steps: Values, days: int) -> Values:
    """Wilder's average seeded by the mean of the first `days` steps, as TA-Lib seeds it."""
    result = np.full(len(steps), NAN)
    result[days - 1] = steps[:days].mean()
    for day in range(days, len(steps)):
        result[day] = (result[day - 1] * (days - 1) + steps[day]) / days
    return result


def test_the_score_reads_53_distinct_features() -> None:
    frame = score_features(filled_bars(*raw()), *levels())

    assert len(FEATURES) == len(set(FEATURES)) == 53
    assert list(FEATURES) == NAMES.split()
    assert tuple(frame.columns) == FEATURES
    assert len(frame) == LENGTH
    assert np.isfinite(frame.drop(columns="dres").iloc[-1]).all()


@pytest.mark.parametrize("day", [0, 12, 60, 90, 259, 300, 330, LENGTH - 2])
@pytest.mark.parametrize("lead", [0, 11])
def test_no_feature_changes_when_the_later_bars_are_removed(day: int, lead: int) -> None:
    columns, end = raw(lead=lead), day + 1
    support, resistance = levels()

    whole = score_features(filled_bars(*columns), support, resistance)
    cut = score_features(
        filled_bars(*(column[:end] for column in columns)), support[:end], resistance[:end]
    )

    np.testing.assert_array_equal(cut.to_numpy(), whole.to_numpy()[:end])


@pytest.mark.parametrize("name", FEATURES)
def test_every_feature_reads_the_day_itself(name: str) -> None:
    """The truncation test would also pass on constants, so each feature must move with its day."""
    support, resistance = levels()
    columns = raw()
    moved = [column.copy() for column in columns]
    for column, factor in zip(moved, (1.01, 1.09, 0.93, 1.05, 3.0), strict=True):
        column[-1] *= factor

    before = score_features(filled_bars(*columns), support, resistance)[name]
    after = score_features(filled_bars(*moved), support, resistance)[name]

    assert np.isfinite([before.iloc[-1], after.iloc[-1]]).all()
    assert before.iloc[-1] != after.iloc[-1]
    np.testing.assert_array_equal(before.iloc[:-1], after.iloc[:-1])


def rescaled(columns: list[Values], factor: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The features before and after a later dividend multiplies every adjusted price."""
    scaled = [*(column * factor for column in columns[:4]), columns[4]]
    support, resistance = levels(len(columns[0]))
    before = score_features(filled_bars(*columns), support, resistance)
    return before, score_features(filled_bars(*scaled), support * factor, resistance * factor)


def on_ticks(length: int = 1_200) -> list[Values]:
    """Bars on a 0.05 tick, where the high often rises by exactly as much as the low falls."""
    random = np.random.default_rng(3)
    close = 2_000 + np.cumsum(random.integers(-6, 7, length))
    open_ = close + random.integers(-3, 4, length)
    high = np.maximum(open_, close) + random.integers(0, 5, length)
    low = np.minimum(open_, close) - random.integers(0, 5, length)
    volume = random.integers(1_000, 90_000, length).astype("float64")
    return [*(np.round(ticks * 0.05, 2) for ticks in (open_, high, low, close)), volume]


def test_a_later_dividend_changes_nothing_when_no_two_price_moves_are_equal() -> None:
    before, after = rescaled(raw(), 0.4)

    np.testing.assert_allclose(after, before, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("factor", [0.9731, 0.95, 0.4])
def test_on_tick_prices_a_later_dividend_moves_adx_and_di_only(factor: float) -> None:
    """TA-Lib drops a day whose up and down moves are equal; rescaling rounds that tie away."""
    before, after = rescaled(on_ticks(), factor)
    others = [name for name in FEATURES if name not in ("adx", "di")]

    np.testing.assert_allclose(after[others], before[others], rtol=1e-7, atol=1e-7)
    for name in ("adx", "di"):
        assert (after[name] - before[name]).abs().max() > 0.01


def test_returns_and_averages_follow_their_definitions() -> None:
    columns = raw()
    bars = filled_bars(*columns)
    close, open_ = bars.close, bars.open

    assert value(columns, "ret5") == pytest.approx(100 * (close[-1] / close[-6] - 1))
    assert value(columns, "bias20") == pytest.approx(close[-1] / close[-20:].mean() - 1)
    assert value(columns, "slope20") == pytest.approx(
        100 * (close[-20:].mean() / close[-25:-5].mean() - 1)
    )
    assert value(columns, "gap") == pytest.approx(open_[-1] / close[-2] - 1)
    assert value(columns, "intr") == pytest.approx(close[-1] / open_[-1] - 1)
    assert value(columns, "ovn5") == pytest.approx((open_[-5:] / close[-6:-1] - 1).sum())
    assert value(columns, "int20") == pytest.approx((close[-20:] / open_[-20:] - 1).sum())


def test_the_first_bars_missing_overnight_return_counts_as_zero() -> None:
    bars = filled_bars(*raw(30))
    frame = score_features(bars, *levels(30))

    assert frame["ovn5"].first_valid_index() == 4
    assert frame["ovn20"].first_valid_index() == 19
    assert frame["ovn5"].iloc[4] == pytest.approx((bars.open[1:5] / bars.close[:4] - 1).sum())


def test_volatility_and_the_long_slope_follow_their_definitions() -> None:
    columns = raw()
    bars = filled_bars(*columns)
    close = bars.close
    ranges = np.maximum(bars.high[1:], close[:-1]) - np.minimum(bars.low[1:], close[:-1])
    steps = 100 * (close[1:] / close[:-1] - 1)

    assert value(columns, "vol20") == pytest.approx(steps[-20:].std())
    assert value(columns, "slope60") == pytest.approx(
        100 * (close[-60:].mean() / close[-80:-20].mean() - 1)
    )
    assert value(columns, "atr5_20") == pytest.approx(
        wilder(ranges, 5)[-1] / wilder(ranges, 20)[-1]
    )


def test_ranges_and_levels_follow_their_definitions() -> None:
    columns = raw()
    bars = filled_bars(*columns)
    high, low, close = bars.high, bars.low, bars.close
    support, resistance = levels()
    span = high[-1] - low[-1]
    middle, spread = close[-20:].mean(), 2 * close[-20:].std()

    assert value(columns, "clv") == pytest.approx((close[-1] - low[-1]) / span)
    assert value(columns, "body") == pytest.approx((close[-1] - bars.open[-1]) / span)
    assert value(columns, "rng") == pytest.approx(span / close[-2])
    assert value(columns, "hi250") == pytest.approx(close[-1] / high[-250:].max() - 1)
    assert value(columns, "lo60") == pytest.approx(close[-1] / low[-60:].min() - 1)
    assert value(columns, "bbp") == pytest.approx((close[-1] - middle + spread) / (2 * spread))
    assert value(columns, "bbw") == pytest.approx(2 * spread / middle)
    assert value(columns, "dsup") == pytest.approx(close[-1] / support[-1] - 1)
    assert value(columns, "dres") == pytest.approx(resistance[-1] / close[-1] - 1)


def test_the_body_of_a_falling_day_is_negative() -> None:
    columns = raw()
    open_, high, low, close, _ = (column[-1] for column in columns)
    columns[0][-1], columns[3][-1] = max(open_, close), min(open_, close)

    assert value(columns, "body") == pytest.approx(-abs(close - open_) / (high - low))


def test_volume_features_follow_their_definitions() -> None:
    columns = raw()
    bars = filled_bars(*columns)
    average = bars.volume[-20:].mean()
    signed = np.sign(np.diff(bars.close)) * bars.volume[1:]

    assert value(columns, "vr") == pytest.approx(bars.volume[-1] / average)
    assert value(columns, "vr5") == pytest.approx(bars.volume[-5:].mean() / average)
    assert value(columns, "obv20") == pytest.approx(signed[-20:].sum() / (20 * average))


def ema(values: Values, span: int) -> Values:
    """An exponential average; after 400 bars its seed no longer shows."""
    result = [values[0]]
    for item in values[1:]:
        result.append(result[-1] + (item - result[-1]) * 2 / (span + 1))
    return np.array(result)


@pytest.mark.parametrize("days", [2, 5, 14])
def test_rsi_weighs_wilders_average_gain_against_the_loss(days: int) -> None:
    columns = raw()
    steps = np.diff(filled_bars(*columns).close)
    gain = wilder(np.maximum(steps, 0), days)[-1]
    loss = wilder(np.maximum(-steps, 0), days)[-1]

    assert value(columns, f"rsi{days}") == pytest.approx(100 * gain / (gain + loss))


def test_macd_is_12_26_9_over_the_close() -> None:
    columns = raw()
    close = filled_bars(*columns).close
    line = ema(close, 12) - ema(close, 26)
    histogram = line - ema(line, 9)

    assert value(columns, "dif") == pytest.approx(line[-1] / close[-1])
    assert value(columns, "hist") == pytest.approx(histogram[-1] / close[-1])
    assert value(columns, "dhist") == pytest.approx((histogram[-1] - histogram[-2]) / close[-1])


def test_directional_movement_follows_wilder() -> None:
    columns = raw()
    bars = filled_bars(*columns)
    high, low, close = bars.high, bars.low, bars.close
    ranges = np.maximum(high[1:], close[:-1]) - np.minimum(low[1:], close[:-1])
    up, down = np.diff(high), -np.diff(low)
    rising = np.where((up > down) & (up > 0), up, 0)
    falling = np.where((down > up) & (down > 0), down, 0)
    average = wilder(ranges, 14)[13:]
    plus = 100 * wilder(rising, 14)[13:] / average
    minus = 100 * wilder(falling, 14)[13:] / average
    strength = wilder(100 * abs(plus - minus) / (plus + minus), 14)

    assert value(columns, "di") == pytest.approx(plus[-1] - minus[-1])
    assert value(columns, "adx") == pytest.approx(strength[-1])


def test_cci_and_mfi_read_the_typical_price() -> None:
    columns = raw()
    bars = filled_bars(*columns)
    typical = (bars.high + bars.low + bars.close) / 3
    window = typical[-20:]
    flow, steps = (typical * bars.volume)[-14:], np.diff(typical)[-14:]

    assert value(columns, "cci") == pytest.approx(
        (window[-1] - window.mean()) / (0.015 * abs(window - window.mean()).mean())
    )
    assert value(columns, "mfi") == pytest.approx(
        100 * flow[steps > 0].sum() / flow[steps != 0].sum()
    )


def test_kd_smooths_twice_with_an_exponential_average() -> None:
    columns = raw(80)
    bars = filled_bars(*columns)
    fast = np.array(
        [
            100
            * (bars.close[day] - bars.low[day - 8 : day + 1].min())
            / (bars.high[day - 8 : day + 1].max() - bars.low[day - 8 : day + 1].min())
            for day in range(8, 80)
        ]
    )

    def smoothed(values: Values) -> Values:
        result = [values[:5].mean()]
        for item in values[5:]:
            result.append(result[-1] + (item - result[-1]) / 3)
        return np.array(result)

    k_line = smoothed(fast)
    d_line = smoothed(k_line)

    assert value(columns, "k") == pytest.approx(k_line[-1])
    assert value(columns, "kd") == pytest.approx(k_line[-1] - d_line[-1])


def test_atr_is_wilders_average_and_the_same_one_atrp_uses() -> None:
    lead = 11
    bars = filled_bars(*raw(lead=lead))
    high, low, close = (column[lead:] for column in (bars.high, bars.low, bars.close))
    ranges = np.maximum(high[1:], close[:-1]) - np.minimum(low[1:], close[:-1])

    atr = atr14(bars)

    assert np.isnan(atr[: lead + 14]).all()
    np.testing.assert_allclose(atr[lead + 14 :], wilder(ranges, 14)[13:])
    frame = score_features(bars, *levels())
    np.testing.assert_array_equal(frame["atrp"], atr / bars.close)


def test_a_halted_day_is_one_flat_bar_at_the_last_close_without_volume() -> None:
    columns = raw()
    bars = filled_bars(*columns)

    for day in HALTS:
        held = bars.close[day]
        assert bars.open[day] == bars.high[day] == bars.low[day] == held
        assert bars.volume[day] == 0
    assert bars.close[90] == bars.close[91] == columns[3][89]
    assert value(columns, "ret1", 300) == 0
    assert value(columns, "vr", 300) == 0
    assert math.isnan(value(columns, "clv", 300))
    assert value(columns, "ret2", 92) == pytest.approx(100 * (columns[3][92] / columns[3][89] - 1))


@pytest.mark.parametrize(("column", "missing"), [(0, 0.0), (0, NAN), (3, NAN)])
def test_a_day_without_an_open_or_a_close_did_not_trade(column: int, missing: float) -> None:
    """Block and odd-lot trades leave volume on a day without a regular price."""
    columns = raw(30)
    columns[column][20] = missing

    bars = filled_bars(*columns)

    assert columns[4][20] > 0
    assert bars.volume[20] == 0
    assert bars.open[20] == bars.high[20] == bars.low[20] == bars.close[20] == columns[3][19]


@pytest.mark.parametrize(("column", "name"), [(1, "high"), (2, "low")])
def test_a_traded_day_without_a_high_or_a_low_is_refused_by_name(column: int, name: str) -> None:
    columns = raw(30, lead=4)
    columns[column][20] = NAN

    with pytest.raises(ValueError, match=f"bar 20 has no {name}"):
        filled_bars(*columns)


def recent_gap(bars_read: int, seed: int) -> float:
    """The last day's largest relative distance from the full history's features.

    Limit-sized moves around the cut and calm bars after it leave the averages their worst seed.
    """
    length = 1_500
    random = np.random.default_rng(seed)
    size = np.full(length, 0.003)
    size[length - bars_read - 30 : length - bars_read + 30] = 0.09
    close = 50 * np.exp(np.cumsum(random.uniform(-size, size)))
    open_ = close * np.exp(random.uniform(-size, size))
    high = np.maximum(open_, close) * (1 + random.uniform(0, size))
    low = np.minimum(open_, close) * (1 - random.uniform(0, size))
    columns = [open_, high, low, close, random.uniform(1_000, 90_000, length), *levels(length)]

    def last_day(read: int) -> Values:
        *bars, support, resistance = (column[-read:] for column in columns)
        frame = score_features(filled_bars(*bars), support, resistance)
        values: Values = frame.iloc[-1].to_numpy()
        return values

    whole, recent = last_day(length), last_day(bars_read)
    np.testing.assert_array_equal(np.isnan(recent), np.isnan(whole))
    return float(np.nanmax(abs(recent - whole) / abs(whole)))


@pytest.mark.parametrize("seed", range(20))
def test_the_recent_bars_give_the_same_features_as_the_whole_history(seed: int) -> None:
    assert recent_gap(HISTORY_BARS, seed) < 1e-6


def test_a_money_flow_of_zero_keeps_only_a_rounding_residue() -> None:
    """After 14 falling days MFI is 0 but for its running sum's residue, so no ratio can hold."""
    residues = []
    for seed in range(20):
        columns = raw(1_500, seed=seed)
        for column in columns[:4]:
            column[-18:] = column[-19] * 0.99 ** np.arange(1, 19)
        whole = value(columns, "mfi")
        recent = value([column[-HISTORY_BARS:] for column in columns], "mfi")
        assert abs(recent - whole) < 1e-9
        residues.append(abs(recent - whole) > 1e-6 * abs(whole))

    assert any(residues)


@pytest.mark.parametrize("seed", range(3))
def test_a_year_of_bars_would_not_be_enough(seed: int) -> None:
    """Smoothed averages still show their seed after 260 bars, so the longer window is needed."""
    assert recent_gap(260, seed) > 1e-6


@pytest.mark.parametrize("length", [1, 2, 6, 15, 40])
def test_a_young_listing_keeps_the_features_it_can_compute(length: int) -> None:
    columns = raw(length)

    row = score_features(filled_bars(*columns), *levels(length)).iloc[-1]

    assert math.isnan(row["bias240"])
    assert math.isnan(row["hi250"])
    assert np.isfinite(row[["clv", "body", "intr", "dsup"]]).all()
    assert np.isfinite(row["ret5"]) == (length > 5)
    assert np.isfinite(row["rsi14"]) == (length > 14)


def test_a_history_under_260_bars_scores_as_it_does_once_it_is_longer() -> None:
    """The study dropped listings that never reach 260 bars, which only the future can tell."""
    short, long = features([column[:200] for column in raw()]), features(raw())

    np.testing.assert_array_equal(short[-1], long[199])
    assert np.isfinite(short[-1]).sum() >= 50


def test_no_close_at_all_gives_rows_without_values() -> None:
    empty = np.full(30, NAN)

    frame = score_features(filled_bars(*[empty] * 5), empty, empty)

    assert frame.shape == (30, 53)
    assert frame.isna().all(axis=None)
    assert np.isnan(atr14(filled_bars(*[empty] * 5))).all()


def test_a_price_that_never_moves_gives_gaps_and_never_an_infinity() -> None:
    frame = score_features(flat(300), *levels(300))

    assert not np.isinf(frame.to_numpy()).any()
    assert frame[["clv", "body", "bbp", "atr5_20"]].isna().all(axis=None)
    assert frame["ret20"].iloc[-1] == 0


def test_talib_values_of_a_price_that_never_moves_are_kept() -> None:
    """The model was fit on TA-Lib's own answer to a zero denominator, not on a missing value."""
    last = score_features(flat(300), *levels(300)).iloc[-1]

    assert last[["k", "kd", "cci", "mfi", "adx", "di"]].tolist() == [0] * 6
    assert last[["rsi2", "rsi5", "rsi14"]].tolist() == [50] * 3


def test_bars_refuse_gaps_and_uneven_columns() -> None:
    good = np.arange(1.0, 11.0)
    holed = good.copy()
    holed[5] = NAN

    with pytest.raises(ValueError, match="bar 5 has no close"):
        Bars(good, good, good, holed, good)
    with pytest.raises(ValueError, match="bar 5 has no open"):
        Bars(holed, good, good, good, good)
    with pytest.raises(ValueError, match="same length"):
        Bars(good, good[:9], good, good, good)
    with pytest.raises(ValueError, match="one value per bar"):
        score_features(Bars(good, good, good, good, good), good[:9], good)

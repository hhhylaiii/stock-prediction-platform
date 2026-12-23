import numpy as np
import pandas as pd
import pytest

from apps.research.technical.features import FEATURES, Values, filled_bars, score_features
from apps.research.technical.model import ModelError, Rows
from apps.research.technical.pool import listing_keys, pool_mask, pool_part, pool_rows
from apps.research.technical.targets import SETTLE_DAYS

DAYS = np.arange(np.datetime64("2015-01-05"), np.datetime64("2015-03-26"))


def panel(listings: int = 3, seed: int = 3) -> pd.DataFrame:
    """Sorted universe rows of listings that trade every day at a raw price twice the adjusted."""
    random = np.random.default_rng(seed)
    parts = []
    for number in range(listings):
        close = 50 * np.exp(np.cumsum(random.normal(0, 0.01, len(DAYS))))
        open_ = close * (1 + random.normal(0, 0.004, len(DAYS)))
        parts.append(
            pd.DataFrame(
                {
                    "stock_id": f"S{number}",
                    "segment": 1,
                    "date": pd.DatetimeIndex(DAYS).date,
                    "in_universe": True,
                    "turnover_med_20d": 6e7,
                    "adj_open": open_,
                    "adj_high": np.maximum(open_, close) * 1.003,
                    "adj_low": np.minimum(open_, close) * 0.997,
                    "adj_close": close,
                    "open": open_ * 2,
                    "close": close * 2,
                    "volume": random.integers(1_000, 9_000, len(DAYS)).astype("float64"),
                    "adj_factor": 0.5,
                    "limit_down": close * 2 * 0.9,
                    "limit_up_open": False,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def levels(high: Values, low: Values, close: Values) -> tuple[Values, Values]:
    return close * 0.95, close * 1.05


def built(found: pd.DataFrame) -> Rows:
    return pool_rows([pool_part(found, DAYS, levels)])


def cell(rows: Rows, stock: str, day: int) -> int:
    at = np.flatnonzero((rows.listings == f"{stock}.1") & (rows.dates == DAYS[day]))
    assert len(at) == 1
    return int(at[0])


def change(found: pd.DataFrame, stock: str, day: int, **values: float) -> pd.DataFrame:
    result = found.copy()
    row = result.index[(result["stock_id"] == stock)][day]
    for name, value in values.items():
        result.loc[row, name] = value
    return result


@pytest.mark.parametrize(
    ("column", "value", "kept"),
    [
        ("in_universe", False, False),
        ("open", 0.0, False),
        ("open", np.nan, False),
        ("close", np.nan, False),
        ("close", 9.99, False),
        ("close", 10.0, True),
        ("turnover_med_20d", 49_999_999.0, False),
        ("turnover_med_20d", 50_000_000.0, True),
        ("turnover_med_20d", np.nan, False),
        ("limit_up_open", True, True),
    ],
)
def test_the_pool_reads_only_what_is_known_at_the_close(
    column: str, value: float, kept: bool
) -> None:
    changed = change(panel(1), "S0", 5, **{column: value})

    assert bool(pool_mask(changed)[5]) is kept


def test_rows_carry_the_listings_own_features_and_target() -> None:
    found = panel()
    rows = built(found)
    one = found[found["stock_id"] == "S1"]
    prices = [one[f"adj_{name}"].to_numpy("float64") for name in ("open", "high", "low", "close")]
    bars = filled_bars(
        prices[0], prices[1], prices[2], prices[3], one["volume"].to_numpy("float64")
    )
    expected = score_features(bars, bars.close * 0.95, bars.close * 1.05)

    at = cell(rows, "S1", 60)
    made = {
        stock: float(group["adj_open"].iloc[66] / group["adj_open"].iloc[61] - 1)
        for stock, group in found.groupby("stock_id")
    }

    assert len(rows.dates) == 3 * len(DAYS)
    np.testing.assert_array_equal(
        rows.features[at], expected.loc[60, list(FEATURES)].to_numpy("float32")
    )
    assert rows.target[at] == pytest.approx(sorted(made.values()).index(made["S1"]) / 3 + 1 / 3)


def test_splitting_the_listings_into_parts_changes_nothing() -> None:
    found = panel(4)
    first = found["stock_id"].isin(["S0", "S3"])

    whole = built(found)
    split = pool_rows(
        [pool_part(found[~first], DAYS, levels), pool_part(found[first], DAYS, levels)]
    )

    np.testing.assert_array_equal(split.dates, whole.dates)
    np.testing.assert_array_equal(split.listings, whole.listings)
    np.testing.assert_array_equal(split.features, whole.features)
    np.testing.assert_array_equal(split.target, whole.target)


@pytest.mark.parametrize("blocked", [{"limit_up_open": True}, {"open": 0.0}])
def test_a_row_that_cannot_be_bought_is_scored_but_has_no_target(
    blocked: dict[str, float],
) -> None:
    rows = built(change(panel(), "S0", 31, **blocked))

    assert np.isnan(rows.target[cell(rows, "S0", 30)])
    assert np.isfinite(rows.features[cell(rows, "S0", 30), FEATURES.index("ret5")])
    assert rows.target[cell(rows, "S1", 30)] in (0.5, 1.0)


def test_a_locked_limit_down_exit_waits_for_the_next_open() -> None:
    found = panel(1)
    price = float(found["adj_close"][36])
    locked = {"adj_open": price, "adj_high": price, "adj_low": price, "limit_down": price * 2}
    opened = change(found, "S0", 36, **{**locked, "adj_high": price * 1.01})

    waits = pool_part(change(found, "S0", 36, **locked), DAYS, levels)
    sells = pool_part(opened, DAYS, levels)

    entry = found["adj_open"][31]
    assert waits.returns[30] == pytest.approx(found["adj_open"][37] / entry - 1)
    assert sells.returns[30] == pytest.approx(price / entry - 1)


@pytest.mark.parametrize(
    ("limit_over_price", "waits"), [(0.9, False), (1 / 1.0002, False), (1 / 1.00005, True)]
)
def test_one_price_all_day_blocks_the_sale_only_at_the_adjusted_lower_limit(
    limit_over_price: float, waits: bool
) -> None:
    found = panel(1)
    price = float(found["adj_close"][36])
    limit = price * limit_over_price / 0.5
    day = {"adj_open": price, "adj_high": price, "adj_low": price, "limit_down": limit}

    part = pool_part(change(found, "S0", 36, **day), DAYS, levels)

    sold = found["adj_open"][37] if waits else price
    assert part.returns[30] == pytest.approx(sold / found["adj_open"][31] - 1)


def test_a_halted_exit_waits_for_the_next_open() -> None:
    found = panel(1)

    part = pool_part(change(found, "S0", 36, open=0.0, adj_open=0.0), DAYS, levels)

    assert part.returns[30] == pytest.approx(found["adj_open"][37] / found["adj_open"][31] - 1)


def test_days_that_miss_a_session_or_run_backwards_are_refused() -> None:
    with pytest.raises(ModelError, match="not among the given days"):
        pool_part(panel(1), np.delete(DAYS, 40), levels)
    with pytest.raises(ModelError, match="in order"):
        pool_part(panel(1), DAYS[::-1], levels)


def test_the_last_days_are_pool_rows_without_a_target() -> None:
    rows = built(panel())
    unsettled = rows.dates > DAYS[-SETTLE_DAYS - 1]

    assert unsettled.sum() == 3 * SETTLE_DAYS
    assert np.isnan(rows.target[unsettled]).all()
    assert np.isfinite(rows.target[~unsettled]).all()


def test_later_days_never_change_a_row_or_a_settled_target() -> None:
    found = panel()
    cut = pd.DatetimeIndex(found["date"]) <= DAYS[59]

    whole = built(found)
    early = pool_rows([pool_part(found[cut], DAYS[:60], levels)])
    settled = np.isfinite(early.target)
    same = whole.dates <= DAYS[59]

    np.testing.assert_array_equal(whole.features[same], early.features)
    np.testing.assert_array_equal(whole.target[same][settled], early.target[settled])


def test_a_reused_code_is_two_listings() -> None:
    found = panel(1)
    again = found.assign(segment=np.where(found.index < 40, 1, 2))
    rows = built(again)

    assert sorted(set(listing_keys(again))) == ["S0.1", "S0.2"]
    later = rows.listings == "S0.2"
    assert later.sum() == 40
    assert np.isnan(rows.features[later][0, FEATURES.index("ret1")])

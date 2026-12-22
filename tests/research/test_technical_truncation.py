import numpy as np
import pandas as pd
import pytest

from apps.research.technical.features import FEATURES, Values, filled_bars, score_features
from apps.research.technical.levels import Levels, support_resistance
from apps.research.technical.pivots import confirmed_lows
from tests.research.test_technical_score_features import HALTS, raw


def scored(columns: list[Values]) -> tuple[pd.DataFrame, Levels]:
    """The features of filled bars on their own support and resistance."""
    bars = filled_bars(*columns)
    levels = support_resistance(*(grid[:, None] for grid in (bars.high, bars.low, bars.close)))
    return score_features(bars, levels.support[:, 0], levels.resistance[:, 0]), levels


def fresh(lows: Values, level: Values) -> list[int]:
    """Days whose level is a low confirmed that very day by its fifth bar on the right."""
    days = np.flatnonzero(confirmed_lows(lows[:, None])[:, 0])
    return [int(day) for day in days if level[day] == lows[day - 5] != level[day - 1]]


@pytest.mark.parametrize("lead", [0, 11])
def test_features_on_real_levels_never_read_a_later_bar(lead: int) -> None:
    columns = raw(lead=lead)
    whole, levels = scored(columns)
    bars = filled_bars(*columns)
    under = fresh(bars.low, levels.support[:, 0])
    over = fresh(-bars.high, -levels.resistance[:, 0])
    assert min(len(under), len(over)) >= 5
    for day in {day + step for day in (*HALTS, *under, *over) for step in (-1, 0, 1)}:
        end = day + 1
        cut, known = scored([column[:end] for column in columns])
        np.testing.assert_array_equal(cut.to_numpy(), whole.to_numpy()[:end], f"day {day}")
        np.testing.assert_array_equal(known.support, levels.support[:end])
        np.testing.assert_array_equal(known.resistance, levels.resistance[:end])
    assert tuple(whole.columns) == FEATURES
    assert np.isfinite(whole["dsup"].iloc[under]).all()
    assert np.isfinite(whole["dres"].iloc[over]).all()

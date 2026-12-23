import numpy as np
import pandas as pd
import pytest

from apps.research.holding_report import YEAR_DAYS, summarise
from apps.research.metrics.turnover import yearly_turnover
from apps.research.technical.summary import YEAR_DAYS as TECHNICAL_YEAR_DAYS
from tests.research.test_holding_report import DAYS


def test_each_day_is_over_the_day_before_s_value() -> None:
    traded = np.array([9.0, 1.0, 0.2])
    value = np.array([1.0, 2.0, 4.0])

    assert yearly_turnover(traded, value, 245) == pytest.approx((1.0 / 1 + 0.2 / 2) / 2 / 2 * 245)


def test_the_holding_report_keeps_its_252_days_to_the_last_bit() -> None:
    rng = np.random.default_rng(5)
    for _ in range(50):
        value = np.cumprod(1 + rng.normal(0.001, 0.02, 200))
        traded = rng.random(200)
        daily = pd.DataFrame(
            {"date": DAYS[:200], "value": value, "paid": 0.001, "traded": traded, "held": 30}
        )
        flat = np.zeros(len(DAYS))

        row = summarise(daily, DAYS, flat, flat)

        assert row["turnover_yr"] == (traded[1:] / value[:-1] / 2).mean() * 252


def test_the_two_reports_count_a_year_apart() -> None:
    assert (YEAR_DAYS, TECHNICAL_YEAR_DAYS) == (252, 245)

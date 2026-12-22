from datetime import date

import numpy as np
import pytest

from apps.research.technical import walk
from apps.research.technical.features import FEATURES
from apps.research.technical.model import ModelError, Rows
from apps.research.technical.walk import daily_rank_ic, last_training_day, yearly_scores

DAYS = np.arange(np.datetime64("2013-11-01"), np.datetime64("2015-02-01"))


def rows(listings: int = 4) -> Rows:
    random = np.random.default_rng(1)
    count = len(DAYS) * listings
    features = random.normal(size=(count, len(FEATURES))).astype("float32")
    names = np.array([f"L{number}" for number in range(listings)])
    return Rows(
        np.repeat(DAYS, listings), np.tile(names, len(DAYS)), features, random.random(count)
    )


def test_each_year_is_scored_by_a_model_fit_on_targets_settled_before_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fitted: list[tuple[date, int]] = []

    def record(training: Rows) -> str:
        fitted.append((training.dates[-1].item(), len(training.dates)))
        return "model"

    monkeypatch.setattr(walk, "fit", record)
    monkeypatch.setattr(walk, "score", lambda model, features: features[:, 0].astype("float64"))
    found = rows()

    scored = dict(yearly_scores(found, DAYS, [2014, 2015]))

    assert fitted == [(date(2013, 12, 21), 51 * 4), (date(2014, 12, 21), 416 * 4)]
    assert {year: len(values) for year, values in scored.items()} == {2014: 365 * 4, 2015: 31 * 4}
    np.testing.assert_array_equal(scored[2015], found.features[-31 * 4 :, 0])


def test_evaluation_refuses_any_day_after_2024() -> None:
    late = np.append(DAYS, np.datetime64("2025-01-02"))

    with pytest.raises(ModelError, match="no day after 2024-12-31"):
        next(yearly_scores(rows(), late, [2014]))


def test_a_year_without_history_or_days_is_refused() -> None:
    with pytest.raises(ModelError, match="no trading day in 2016"):
        next(yearly_scores(rows(), DAYS, [2016]))
    with pytest.raises(ModelError, match="no target is settled"):
        last_training_day(DAYS, 10)
    assert last_training_day(DAYS, 11) == date(2013, 11, 1)


def test_the_rank_correlation_is_taken_day_by_day() -> None:
    dates = np.repeat(np.array(["2014-01-02", "2014-01-03"], dtype="datetime64[D]"), 4)
    scores = np.array([1.0, 2, 3, np.nan, 3, 2, 1, 0])
    target = np.array([0.1, 0.2, 0.9, 0.5, 0.1, 0.4, 0.8, np.nan])

    assert daily_rank_ic(dates, scores, target).tolist() == pytest.approx([1.0, -1.0])

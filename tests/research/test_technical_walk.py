from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from apps.research.technical import walk
from apps.research.technical.features import FEATURES
from apps.research.technical.model import ModelError, Rows
from apps.research.technical.targets import SETTLE_DAYS
from apps.research.technical.walk import last_training_day, rank_ic, yearly_scores

DAYS = np.arange(np.datetime64("2013-11-01"), np.datetime64("2015-02-01"))


def rows(listings: int = 4) -> Rows:
    random = np.random.default_rng(1)
    count = len(DAYS) * listings
    features = random.normal(size=(count, len(FEATURES))).astype("float32")
    names = np.array([f"L{number}" for number in range(listings)])
    target = random.random(count)
    target[-SETTLE_DAYS * listings :] = np.nan
    return Rows(np.repeat(DAYS, listings), np.tile(names, len(DAYS)), features, target)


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


def test_evaluation_refuses_days_and_rows_after_2024() -> None:
    found = rows()
    late = np.append(DAYS, np.datetime64("2025-01-02"))
    moved = found.dates + (np.datetime64("2025-01-02") - DAYS[-1])

    with pytest.raises(ModelError, match="no day after 2024-12-31"):
        next(yearly_scores(found, late, [2014]))
    with pytest.raises(ModelError, match="no day after 2024-12-31"):
        next(yearly_scores(replace(found, dates=moved), DAYS, [2014]))


def test_the_last_day_of_2024_itself_is_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(walk, "fit", lambda training: "model")
    monkeypatch.setattr(walk, "score", lambda model, features: features[:, 0])
    ahead = np.datetime64("2024-12-31") - DAYS[-1]
    found = rows()

    scored = dict(yearly_scores(replace(found, dates=found.dates + ahead), DAYS + ahead, [2024]))

    assert len(scored[2024]) == 366 * 4


def test_a_target_settled_after_the_given_days_is_refused() -> None:
    found = rows()
    target = found.target.copy()
    target[-SETTLE_DAYS * 4] = 0.5

    with pytest.raises(ModelError, match="settled on prices after"):
        next(yearly_scores(replace(found, target=target), DAYS, [2014]))


def test_a_year_without_history_or_days_is_refused() -> None:
    with pytest.raises(ModelError, match="no trading day in 2016"):
        next(yearly_scores(rows(), DAYS, [2016]))
    with pytest.raises(ModelError, match="no target is settled"):
        last_training_day(DAYS, 10)
    assert last_training_day(DAYS, 11) == date(2013, 11, 1)


def test_the_rank_correlation_is_taken_day_by_day_through_2024_only() -> None:
    days = np.arange(np.datetime64("2024-12-01"), np.datetime64("2025-01-01"))
    dates = np.repeat(days[-SETTLE_DAYS - 2 : -SETTLE_DAYS], 31)
    rising = np.arange(31.0)
    scores = np.concatenate([rising, rising])
    target = np.concatenate([rising, -rising])
    scores[3], target[-1] = np.nan, np.nan

    assert rank_ic(days, dates, scores, target).tolist() == pytest.approx([1.0, -1.0])
    with pytest.raises(ModelError, match="settled on prices after"):
        rank_ic(days[:-1], dates, scores, target)
    with pytest.raises(ModelError, match="no day after 2024-12-31"):
        rank_ic(np.append(days, np.datetime64("2025-01-01")), dates, scores, target)
    with pytest.raises(ModelError, match="no day after 2024-12-31"):
        rank_ic(days, np.full(62, np.datetime64("2025-01-02")), scores, target)

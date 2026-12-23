"""The technical score's LightGBM model and its monthly swap checks (technical/prereg.md §2)."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt

from apps.research.technical.features import FEATURES, Values

TRAIN_START = date(2011, 1, 14)
ROUNDS = 200
THREADS = 2
PARAMS: dict[str, Any] = {
    "objective": "l2",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 2000,
    "feature_fraction": 0.6,
    "bagging_fraction": 0.5,
    "bagging_freq": 1,
    "lambda_l2": 10,
    "max_bin": 127,
    "seed": 7,
    "num_threads": THREADS,
    "verbosity": -1,
}

Matrix = npt.NDArray[np.float32]


class ModelError(RuntimeError):
    """Rows or a model file that the technical model must not be fit on or score with."""


@dataclass(frozen=True)
class Rows:
    """Pool rows in date order, then listing order: their keys, features and target."""

    dates: npt.NDArray[np.datetime64]
    listings: npt.NDArray[np.str_]
    features: Matrix
    target: Values

    def __post_init__(self) -> None:
        count = len(self.dates)
        if self.features.shape != (count, len(FEATURES)):
            raise ModelError(f"rows need {len(FEATURES)} features, not {self.features.shape}")
        if len(self.listings) != count or len(self.target) != count:
            raise ModelError("rows need one listing and one target each")
        same_day = self.dates[1:] == self.dates[:-1]
        later = self.dates[1:] > self.dates[:-1]
        if not (later | (same_day & (self.listings[1:] > self.listings[:-1]))).all():
            raise ModelError("rows must be unique and sorted by date, then by listing")

    def training(self, last_day: date) -> "Rows":
        """The rows from TRAIN_START through last_day that carry a target."""
        first, last = np.datetime64(TRAIN_START), np.datetime64(last_day)
        chosen = (self.dates >= first) & (self.dates <= last) & np.isfinite(self.target)
        return Rows(
            self.dates[chosen], self.listings[chosen], self.features[chosen], self.target[chosen]
        )


def fit(rows: Rows) -> lgb.Booster:
    """The frozen recipe on every given row; pass Rows.training so each target is settled."""
    if not np.isfinite(rows.target).all():
        raise ModelError("a training row has no target")
    data = lgb.Dataset(rows.features, rows.target, feature_name=list(FEATURES))
    return lgb.train(PARAMS, data, ROUNDS)


def score(model: lgb.Booster, features: Matrix) -> Values:
    """The raw score of each row; a model on other features is refused."""
    if model.feature_name() != list(FEATURES):
        raise ModelError("the model was fit on other features than the technical score reads")
    if not len(features):
        return np.empty(0)
    return np.asarray(model.predict(features, num_threads=THREADS), dtype="float64")


def swap_failures(rows: Rows, previous_rows: int | None, latest: Sequence[float]) -> list[str]:
    """Why a new model may not replace the last one; performance is never looked at.

    `latest` holds the new model's score of every pool listing on the latest signal day.
    """
    failures = []
    if previous_rows is not None and len(rows.dates) < previous_rows:
        failures.append(f"{len(rows.dates)} training rows, fewer than the last {previous_rows}")
    empty = np.isnan(rows.features).all(axis=0)
    if empty.any():
        named = [name for name, missing in zip(FEATURES, empty, strict=True) if missing]
        failures.append(f"no training row has a value of {', '.join(named)}")
    scores = np.asarray(latest, dtype="float64")
    if not len(scores):
        failures.append("the latest signal day has no pool listing to score")
    elif not np.isfinite(scores).all():
        unscored = int((~np.isfinite(scores)).sum())
        failures.append(f"{unscored} of {len(scores)} pool listings have no score")
    elif (scores == scores[0]).all():
        failures.append("every pool listing has the same score")
    return failures

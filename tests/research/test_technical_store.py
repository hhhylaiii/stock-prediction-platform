from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
from django.conf import settings
from django.db import IntegrityError, transaction

from apps.market.calendar import TradingDays
from apps.research.models import ModelObjective, ModelRun, ModelStatus, TechnicalModel
from apps.research.runs import RunError, drop_run
from apps.research.technical import store
from apps.research.technical.features import FEATURES
from apps.research.technical.model import ModelError, Rows, score
from apps.research.technical.store import SwapRefusedError, freeze, load, model_on

LISTINGS = 60
AS_OF = date(2015, 11, 1)
DAYS = TradingDays(
    [date(2015, 1, 1) + timedelta(days=day) for day in range(365)],
    date(2015, 1, 1),
    date(2015, 12, 31),
)
FIRST = date(2015, 11, 2)
LATER = date(2015, 12, 1)
NEXT = date(2015, 12, 2)


def rows(days: int = 301) -> Rows:
    random = np.random.default_rng(5)
    features = random.normal(size=(days * LISTINGS, len(FEATURES))).astype("float32")
    listings = np.array([f"L{number:03d}" for number in range(LISTINGS)])
    return Rows(
        dates=np.repeat(np.datetime64("2015-01-05") + np.arange(days), LISTINGS),
        listings=np.tile(listings, days),
        features=features,
        target=1 / (1 + np.exp(-features[:, 0].astype("float64"))),
    )


def last_day(found: Rows, day: date = AS_OF) -> Rows:
    return Rows(
        np.full(LISTINGS, np.datetime64(day)),
        found.listings[-LISTINGS:],
        found.features[-LISTINGS:],
        np.full(LISTINGS, np.nan),
    )


@pytest.fixture(autouse=True)
def model_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(store, "ROUNDS", 5)
    monkeypatch.setattr("apps.research.technical.model.ROUNDS", 5)
    return tmp_path


@pytest.mark.django_db(transaction=True)
def test_a_frozen_model_scores_the_same_after_a_reload(model_dir: Path) -> None:
    found = rows()
    row = freeze(found, last_day(found), AS_OF, FIRST, DAYS)

    loaded = load(TechnicalModel.objects.get())

    assert (row.run_id, row.path) == ("technical-2015-11-01", "technical/technical-2015-11-01.txt")
    assert (row.train_start, row.train_end) == (date(2015, 1, 5), date(2015, 10, 21))
    assert row.rows == len(found.dates) - 11 * LISTINGS
    assert row.recipe["features"] == list(FEATURES)
    once, again = score(loaded, found.features), score(load(row), found.features)
    assert np.isfinite(once).all()
    np.testing.assert_array_equal(once, again)
    assert [path.name for path in (model_dir / "technical").iterdir()] == [f"{row.run_id}.txt"]


@pytest.mark.django_db(transaction=True)
def test_a_target_not_settled_by_the_training_day_is_never_fit() -> None:
    found = rows()
    later = found.dates > np.datetime64("2015-10-21")
    target = np.where(later, 1 - found.target, found.target)

    row = freeze(found, last_day(found), AS_OF, FIRST, DAYS)
    TechnicalModel.objects.all().delete()
    again = freeze(replace(found, target=target), last_day(found), AS_OF, FIRST, DAYS)

    assert again.sha256 == row.sha256


@pytest.mark.django_db(transaction=True)
def test_the_swap_leaves_model_run_as_it_was() -> None:
    ModelRun.objects.create(
        run_id="rank.h5",
        run_key="rank",
        model_type="lightgbm",
        objective=ModelObjective.RANK,
        status=ModelStatus.ACTIVE,
        train_start=date(2014, 1, 2),
        train_end=date(2015, 9, 30),
        version="1",
        params={"horizon": 5},
        feature_hash="0" * 64,
        seed=7,
    )
    before = list(ModelRun.objects.order_by("run_id").values())

    freeze(rows(), last_day(rows()), AS_OF, FIRST, DAYS)

    assert list(ModelRun.objects.order_by("run_id").values()) == before


@pytest.mark.django_db(transaction=True)
def test_a_refused_swap_leaves_no_row_and_no_file(model_dir: Path) -> None:
    found = rows()
    freeze(found, last_day(found), AS_OF, FIRST, DAYS)
    fewer = found.training(date(2015, 10, 20))
    same = np.zeros((LISTINGS, len(FEATURES)), dtype="float32")
    alike = replace(last_day(found, LATER), features=same)

    with pytest.raises(SwapRefusedError, match="fewer than the last"):
        freeze(fewer, last_day(found, LATER), LATER, NEXT, DAYS)
    with pytest.raises(SwapRefusedError, match="no settled training row"):
        freeze(last_day(found, LATER), last_day(found, LATER), LATER, NEXT, DAYS)
    with pytest.raises(SwapRefusedError, match="same score"):
        freeze(found, alike, LATER, NEXT, DAYS)

    assert TechnicalModel.objects.count() == 1
    assert len(list((model_dir / "technical").iterdir())) == 1


@pytest.mark.django_db(transaction=True)
def test_the_row_count_is_held_against_the_last_model_not_the_first() -> None:
    found = rows()
    _row(date(2015, 9, 30), date(2015, 10, 1), rows=1)
    _row(date(2015, 10, 30), date(2015, 11, 1), rows=len(found.dates) * 2)

    with pytest.raises(SwapRefusedError, match="fewer than the last"):
        freeze(found, last_day(found), AS_OF, FIRST, DAYS)


@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize("day", [date(2015, 10, 31), date(2015, 11, 2)])
def test_the_checked_pool_must_be_the_training_days_own(day: date) -> None:
    found = rows()

    with pytest.raises(ModelError, match="the one of 2015-11-01"):
        freeze(found, last_day(found, day), AS_OF, FIRST, DAYS)

    assert not TechnicalModel.objects.exists()


@pytest.mark.django_db(transaction=True)
def test_a_failed_write_leaves_no_temporary_file(
    model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(handle: int) -> None:
        raise OSError("no space left")

    monkeypatch.setattr(store.os, "fsync", full)
    found = rows()

    with pytest.raises(OSError, match="no space"):
        freeze(found, last_day(found), AS_OF, FIRST, DAYS)

    assert list((model_dir / "technical").iterdir()) == []
    assert not TechnicalModel.objects.exists()


@pytest.mark.django_db(transaction=True)
def test_a_second_freeze_of_the_same_day_keeps_the_first_file(model_dir: Path) -> None:
    found = rows()
    row = freeze(found, last_day(found), AS_OF, FIRST, DAYS)
    kept = (model_dir / row.path).read_bytes()

    with pytest.raises(IntegrityError):
        freeze(replace(found, target=1 - found.target), last_day(found), AS_OF, FIRST, DAYS)

    assert (model_dir / row.path).read_bytes() == kept
    assert len(list((model_dir / "technical").iterdir())) == 1


@pytest.mark.django_db(transaction=True)
def test_a_changed_or_missing_file_is_refused(model_dir: Path) -> None:
    found = rows()
    row = freeze(found, last_day(found), AS_OF, FIRST, DAYS)
    path = model_dir / row.path

    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ModelError, match="no longer matches"):
        load(row)
    path.unlink()
    with pytest.raises(ModelError, match="no file"):
        load(row)


@pytest.mark.django_db
def test_drop_run_keeps_the_technical_models() -> None:
    with pytest.raises(RunError, match="holds frozen models"):
        drop_run("technical")


def _row(as_of: date, first: date, **changes: object) -> TechnicalModel:
    fields = {
        "run_id": store.run_id_of(as_of),
        "as_of": as_of,
        "train_start": date(2011, 1, 14),
        "train_end": date(2015, 6, 1),
        "rows": 10,
        "path": "technical/x.txt",
        "sha256": "0" * 64,
        "recipe": {},
        "first_signal": first,
    }
    return TechnicalModel.objects.create(**{**fields, **changes})


@pytest.mark.django_db
def test_a_day_is_scored_by_the_latest_model_already_started() -> None:
    old = _row(date(2015, 9, 30), date(2015, 10, 1))
    new = _row(date(2015, 10, 30), date(2015, 11, 2))

    assert model_on(date(2015, 9, 30)) is None
    assert model_on(date(2015, 10, 1)) == old
    assert model_on(date(2015, 11, 1)) == old
    assert model_on(date(2015, 11, 2)) == new


@pytest.mark.django_db
@pytest.mark.parametrize(
    "changes",
    [
        {"first_signal": date(2015, 9, 30)},
        {"train_end": date(2015, 9, 30)},
        {"train_start": date(2015, 6, 1)},
        {"sha256": "x"},
        {"rows": 0},
    ],
)
def test_the_table_refuses_a_row_that_breaks_its_window(changes: dict[str, object]) -> None:
    with pytest.raises(IntegrityError), transaction.atomic():
        _row(date(2015, 9, 30), date(2015, 10, 1), **changes)

import subprocess
import sys
from datetime import date

import lightgbm as lgb
import numpy as np
import pytest

from apps.research.technical.features import FEATURES
from apps.research.technical.model import (
    PARAMS,
    ROUNDS,
    TRAIN_START,
    ModelError,
    Rows,
    fit,
    score,
    swap_failures,
)

LISTINGS = 60


def rows(days: int = 100, start: str = "2015-01-05", seed: int = 5) -> Rows:
    """Pool rows whose target follows the first feature."""
    random = np.random.default_rng(seed)
    count = days * LISTINGS
    features = random.normal(size=(count, len(FEATURES))).astype("float32")
    listings = np.array([f"L{number:03d}" for number in range(LISTINGS)])
    return Rows(
        dates=np.repeat(np.datetime64(start) + np.arange(days), LISTINGS),
        listings=np.tile(listings, days),
        features=features,
        target=1 / (1 + np.exp(-features[:, 0].astype("float64"))),
    )


@pytest.fixture(scope="module")
def model() -> lgb.Booster:
    return fit(rows(days=300))


def test_the_recipe_is_the_preregistered_one() -> None:
    assert ROUNDS == 200
    assert date(2011, 1, 14) == TRAIN_START
    assert {name: value for name, value in PARAMS.items() if name != "verbosity"} == {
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
        "num_threads": 2,
    }


def test_a_fit_learns_the_target_and_grows_every_round(model: lgb.Booster) -> None:
    unseen = rows(seed=6)

    assert model.num_trees() == ROUNDS
    assert np.corrcoef(score(model, unseen.features), unseen.target)[0, 1] > 0.9


def test_the_same_rows_give_the_same_model_and_the_same_scores(model: lgb.Booster) -> None:
    again = fit(rows(days=300))
    unseen = rows(seed=6).features

    assert again.model_to_string() == model.model_to_string()
    np.testing.assert_array_equal(score(model, unseen), score(model, unseen))


def test_missing_features_still_get_a_score(model: lgb.Booster) -> None:
    holed = rows(days=1).features[:5].copy()
    holed[:, 1:] = np.nan

    assert np.isfinite(score(model, holed)).all()


def test_no_rows_give_no_scores(model: lgb.Booster) -> None:
    assert score(model, np.empty((0, len(FEATURES)), dtype="float32")).shape == (0,)


def test_training_keeps_settled_rows_inside_the_window() -> None:
    found = rows(days=10, start="2011-01-10")
    target = found.target.copy()
    target[-1] = np.nan
    target[5 * LISTINGS] = np.nan
    unsettled = Rows(found.dates, found.listings, found.features, target)

    chosen = unsettled.training(date(2011, 1, 18))

    assert chosen.dates.min() == np.datetime64("2011-01-14")
    assert chosen.dates.max() == np.datetime64("2011-01-18")
    assert len(chosen.dates) == 5 * LISTINGS - 1
    assert np.isfinite(chosen.target).all()


def test_a_row_without_a_target_is_never_fit() -> None:
    found = rows(days=2)
    target = found.target.copy()
    target[3] = np.nan

    with pytest.raises(ModelError, match="no target"):
        fit(Rows(found.dates, found.listings, found.features, target))


def test_rows_out_of_order_or_repeated_are_refused() -> None:
    found = rows(days=2)
    backwards = slice(None, None, -1)
    repeated = found.listings.copy()
    repeated[1] = repeated[0]

    with pytest.raises(ModelError, match="sorted by date"):
        Rows(
            found.dates[backwards],
            found.listings[backwards],
            found.features[backwards],
            found.target[backwards],
        )
    with pytest.raises(ModelError, match="unique"):
        Rows(found.dates, repeated, found.features, found.target)
    with pytest.raises(ModelError, match="53 features"):
        Rows(found.dates, found.listings, found.features[:, 1:], found.target)


def test_a_model_on_other_features_is_refused() -> None:
    found = rows()
    names = [*FEATURES[1:], FEATURES[0]]
    other = lgb.train(PARAMS, lgb.Dataset(found.features, found.target, feature_name=names), 2)

    with pytest.raises(ModelError, match="other features"):
        score(other, found.features)


def test_a_sound_model_may_replace_the_last_one() -> None:
    found = rows(days=2)

    assert swap_failures(found, None, [0.1, 0.2]) == []
    assert swap_failures(found, len(found.dates), [0.1, 0.2]) == []


@pytest.mark.parametrize(
    ("previous", "latest", "expected"),
    [
        (2 * LISTINGS + 1, [0.1, 0.2], "fewer than the last"),
        (None, [0.1, np.nan, np.inf], "2 of 3 pool listings have no score"),
        (None, [0.4, 0.4, 0.4], "same score"),
        (None, [], "no pool listing"),
    ],
)
def test_each_mechanical_check_holds_the_swap(
    previous: int | None, latest: list[float], expected: str
) -> None:
    failures = swap_failures(rows(days=2), previous, latest)

    assert len(failures) == 1
    assert expected in failures[0]


def test_a_feature_without_any_value_holds_the_swap_and_is_named() -> None:
    found = rows(days=2)
    features = found.features.copy()
    features[:, FEATURES.index("adx")] = np.nan
    features[1:, FEATURES.index("mfi")] = np.nan

    failures = swap_failures(
        Rows(found.dates, found.listings, features, found.target), None, [0.1, 0.2]
    )

    assert failures == ["no training row has a value of adx"]


@pytest.mark.parametrize(
    ("setup", "modules", "refused"),
    [
        ("", "model pool walk", "production promotion gates models predict"),
        ("import django; django.setup();", "store", "production promotion gates predict"),
    ],
)
def test_the_technical_modules_load_nothing_of_the_platform_models(
    setup: str, modules: str, refused: str
) -> None:
    """A fresh process, since other tests import these modules in this one."""
    wanted = [f"apps.research.technical.{name}" for name in modules.split()]
    code = f"import sys; {setup} import {', '.join(wanted)}; print(*sys.modules, sep='\\n')"

    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert loaded.returncode == 0, loaded.stderr
    names = set(loaded.stdout.splitlines())
    assert names >= set(wanted)
    assert not names & {f"apps.research.{name}" for name in refused.split()}

"""Frozen technical models: one file under MODEL_DIR/technical and one technical_model row."""

import hashlib
import os
import tempfile
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import talib
from django.conf import settings
from django.db import transaction

from apps.market.calendar import TradingDays
from apps.research.models import TechnicalModel
from apps.research.runs import TECHNICAL_MODELS, lib_versions
from apps.research.technical.features import FEATURES
from apps.research.technical.model import (
    PARAMS,
    ROUNDS,
    ModelError,
    Rows,
    fit,
    score,
    swap_failures,
)
from apps.research.technical.targets import SETTLE_DAYS

SUFFIX = ".txt"
UNFINISHED = ".tmp"


class MissingModelError(ModelError):
    """The frozen model's file is gone."""


class ChangedModelError(ModelError):
    """The frozen model's file no longer matches the hash its row keeps."""


class SwapRefusedError(ModelError):
    """The new model failed a mechanical check, so the last one keeps scoring."""


def run_id_of(as_of: date) -> str:
    return f"{TECHNICAL_MODELS}-{as_of.isoformat()}"


def model_on(day: date) -> TechnicalModel | None:
    """The model that scores a signal day: the latest one whose first signal day has come."""
    return TechnicalModel.objects.filter(first_signal__lte=day).order_by("-first_signal").first()


def load(row: TechnicalModel) -> lgb.Booster:
    """The frozen model, refused when its file is missing or no longer matches its hash."""
    path = Path(settings.MODEL_DIR) / row.path
    if not path.exists():
        raise MissingModelError(f"{row} has no file at {row.path}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row.sha256:
        raise ChangedModelError(f"{row}'s file no longer matches its frozen sha256")
    return lgb.Booster(model_str=data.decode())


def _beside(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.stem}-", suffix=UNFINISHED
    )
    try:
        with os.fdopen(handle, "wb") as written:
            written.write(data)
            written.flush()
            os.fsync(written.fileno())
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return Path(temporary)


def clear_temporary() -> None:
    """Drop what a fit killed while writing left behind; the caller holds the research lock."""
    for left in (Path(settings.MODEL_DIR) / TECHNICAL_MODELS).glob(f".*{UNFINISHED}"):
        left.unlink(missing_ok=True)


def freeze(
    rows: Rows, latest: Rows, as_of: date, first_signal: date, calendar: TradingDays
) -> TechnicalModel:
    """Fit on the rows settled by as_of and keep the model, unless a mechanical check holds it.

    `latest` is the whole pool of the as_of day. The caller holds the research lock.
    """
    if (latest.dates != np.datetime64(as_of)).any():
        raise ModelError(f"the latest pool must be the one of {as_of}")
    training = rows.training(calendar.shift(as_of, -SETTLE_DAYS))
    if not len(training.dates):
        raise SwapRefusedError("no settled training row")
    previous = TechnicalModel.objects.order_by("-first_signal").first()
    booster = fit(training)
    data = booster.model_to_string().encode()
    scores = score(lgb.Booster(model_str=data.decode()), latest.features)
    failures = swap_failures(training, None if previous is None else previous.rows, scores.tolist())
    if failures:
        raise SwapRefusedError("; ".join(failures))
    run_id = run_id_of(as_of)
    relative = Path(TECHNICAL_MODELS) / f"{run_id}{SUFFIX}"
    path = Path(settings.MODEL_DIR) / relative
    temporary = _beside(path, data)
    try:
        with transaction.atomic(durable=True):
            row = TechnicalModel.objects.create(
                run_id=run_id,
                as_of=as_of,
                train_start=np.datetime64(training.dates[0], "D").item(),
                train_end=np.datetime64(training.dates[-1], "D").item(),
                rows=len(training.dates),
                path=str(relative),
                sha256=hashlib.sha256(data).hexdigest(),
                recipe={
                    "lightgbm": PARAMS,
                    "rounds": ROUNDS,
                    "features": list(FEATURES),
                    "lib_versions": {**lib_versions(), "ta-lib": talib.__version__},
                    "scored": len(scores),
                },
                first_signal=first_signal,
            )
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return row

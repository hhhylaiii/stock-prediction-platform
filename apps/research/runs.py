"""model_run rows, model files named by run_id and run cleanup (SPEC §7 模型管理)."""

import hashlib
import importlib.metadata
import os
import pickle
import platform
import shutil
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from django.conf import settings
from django.db import connection, transaction

from apps.research.features.store import existing_partition
from apps.research.holdout import (
    PRODUCTION,
    HoldoutTicket,
    ProductionPass,
    authorize_folds,
    authorize_production,
    is_holdout,
    require_key,
)
from apps.research.models import BacktestMetric, HoldoutRun, ModelRun, ModelStatus
from apps.research.prediction_cache import fold_cached, fold_record, other_layout
from apps.research.ranges import years
from apps.research.walkforward import Fold

LIBRARIES = ("django", "numpy", "pandas", "pyarrow", "scikit-learn", "lightgbm")
MODEL_SUFFIX = ".pkl"
CHUNK = 1 << 20
SCREENING_MODEL = "screening"
SHADOW_MODELS = "shadow"
TECHNICAL_MODELS = "technical"
KEPT_MODELS = (SHADOW_MODELS, TECHNICAL_MODELS)


class RunError(RuntimeError):
    """A run cannot be written or dropped without losing a record that must stay."""


@dataclass(frozen=True)
class FittedFold:
    """One model's fold fitted but not written: its runs with their models, predictions, notes."""

    trained: list[tuple[ModelRun, Any]]
    predictions: pd.DataFrame
    notes: dict[str, str]


@dataclass(frozen=True)
class Screened:
    kept: list[str]
    unscreened: list[str]


def screened_features() -> Screened:
    """Features the recorded screening kept, and the market features it left unscreened."""
    rows = list(
        ModelRun.objects.filter(model_type=SCREENING_MODEL).values_list("feature_list", "params")
    )
    if not rows:
        raise RunError("no feature screening is recorded; run ic_report first")
    if len(rows) > 1:
        raise RunError(f"{len(rows)} feature screenings are recorded; drop_run all but one")
    kept, params = rows[0]
    return Screened(list(kept), list(params.get("unscreened", [])))


def lib_versions() -> dict[str, str]:
    """Python and library versions of this process."""
    found = {name: importlib.metadata.version(name) for name in LIBRARIES}
    return {"python": platform.python_version(), **found}


def feature_hash(start: date, end: date, directory: Path) -> str:
    """SHA-256 of the yearly feature partitions that [start, end] reads, in year order."""
    if start > end:
        raise ValueError(f"start {start} is after end {end}")
    digest = hashlib.sha256()
    for low, _ in years(start, end):
        path = existing_partition(directory, low.year)
        digest.update(f"year={low.year}\n".encode())
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(CHUNK), b""):
                digest.update(chunk)
    return digest.hexdigest()


LABEL_DIGEST = """
SELECT count(*), coalesce(sum(('x' || left(md5(label::text), 15))::bit(60)::bigint), 0)
FROM label_daily AS label
WHERE label.date BETWEEN %s AND %s AND label.horizon = ANY(%s)
"""


def label_hash(start: date, end: date, horizons: tuple[int, ...]) -> str:
    """SHA-256 of the label_daily rows of the horizons dated in [start, end], in any row order."""
    with connection.cursor() as cursor:
        cursor.execute(LABEL_DIGEST, [start, end, list(horizons)])
        count, total = cursor.fetchone()
    text = f"{start}..{end} h{sorted(horizons)} rows={count} sum={total}"
    return hashlib.sha256(text.encode()).hexdigest()


def run_dir(run_key: str) -> Path:
    """Directory of one run's model files under MODEL_DIR."""
    return Path(settings.MODEL_DIR) / require_key(run_key)


def model_path(run_key: str, run_id: str) -> Path:
    """Model file named by run_id in its run's directory."""
    return run_dir(run_key) / f"{require_key(run_id)}{MODEL_SUFFIX}"


def load_model(run_key: str, run_id: str) -> Any:
    """The model pickled for run_id; only load files this platform wrote."""
    with model_path(run_key, run_id).open("rb") as handle:
        return pickle.load(handle)  # noqa: S301


def pickle_beside(path: Path, model: Any) -> str:
    """Temporary file beside path holding the pickled model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as written:
            pickle.dump(model, written, protocol=pickle.HIGHEST_PROTOCOL)
            written.flush()
            os.fsync(written.fileno())
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return temporary


def _replaceable(run: ModelRun) -> None:
    stored = ModelRun.objects.select_for_update().filter(run_id=run.run_id).first()
    if stored is None:
        return
    if stored.run_key != run.run_key:
        raise RunError(f"{run.run_id} belongs to run {stored.run_key}, not {run.run_key}")
    if stored.status != ModelStatus.CANDIDATE:
        raise RunError(f"{run.run_id} is {stored.status}; only candidates are rerun")


def _writable(run_key: str, fold: Fold, ticket: HoldoutTicket | None) -> None:
    """A holdout fold needs its run's ticket and is written until any model caches it."""
    authorize_folds([fold], run_key, ticket)
    if is_holdout(fold) and fold_cached(run_key, fold.index):
        raise RunError(f"holdout fold {fold.index} of {run_key} is cached; it is recorded once")


def record_run(
    run: ModelRun,
    model: Any | None = None,
    *,
    fold: Fold | None = None,
    ticket: HoldoutTicket | None = None,
    production: ProductionPass | None = None,
) -> ModelRun:
    """Write a candidate run of a fold with its model file, replacing only a candidate."""
    path = model_path(run.run_key, run.run_id)
    if run.status != ModelStatus.CANDIDATE:
        raise RunError(f"runs are recorded as candidates, not {run.status}")
    if fold is not None:
        run.params = {**run.params, "fold": fold_record(fold)}
    run.full_clean(validate_unique=False)
    if production is not None:
        authorize_production(run.run_key, production, fold)
    elif fold is not None:
        _writable(run.run_key, fold, ticket)
    temporary = None if model is None else pickle_beside(path, model)
    try:
        with transaction.atomic(durable=True):
            _replaceable(run)
            run.save()
            if temporary is None:
                path.unlink(missing_ok=True)
            else:
                os.replace(temporary, path)
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)
    return run


def refuse_holdout_key(run_key: str) -> None:
    """Refuse research fits under a run_key that holds a holdout claim."""
    if HoldoutRun.objects.filter(run_key=run_key).exists():
        raise RunError(f"{run_key} holds a holdout claim; the holdout command fits it")


def refuse_production_key(run_key: str) -> None:
    """Refuse research fits under a run_key that holds a production build."""
    if ModelRun.objects.filter(run_key=run_key, params__has_key=PRODUCTION).exists():
        raise RunError(f"{run_key} holds a production build; build_run refits it")


def _remove(directory: Path) -> None:
    if directory.exists():
        shutil.rmtree(directory)


def drop_run(run_key: str) -> int:
    """Delete a run's model_run rows, backtest metrics, model files and cached predictions.

    Holdout runs stay, and so does the feature screening once any holdout run exists.
    """
    if run_key in KEPT_MODELS:
        raise RunError(f"{run_key} under MODEL_DIR holds frozen models, kept for good")
    models, cache = run_dir(run_key), Path(settings.RESEARCH_CACHE_DIR) / run_key
    with transaction.atomic(durable=True):
        if HoldoutRun.objects.filter(run_key=run_key).exists():
            raise RunError(f"{run_key} holds a holdout run, which is recorded once and kept")
        rows = list(ModelRun.objects.select_for_update().filter(run_key=run_key))
        if any(row.model_type == SCREENING_MODEL for row in rows) and HoldoutRun.objects.exists():
            raise RunError(f"{run_key} holds the feature screening, which a holdout run freezes")
        kept = sorted({row.status for row in rows if row.status != ModelStatus.CANDIDATE})
        if kept:
            raise RunError(
                f"{run_key} has {', '.join(kept)} models, which drop_run keeps; "
                "change or remove them by hand"
            )
        ModelRun.objects.filter(run_id__in=[row.run_id for row in rows]).delete()
        BacktestMetric.objects.filter(run_key=run_key).delete()
    _remove(models)
    _remove(cache)
    return len(rows)


def refuse_other_layout(run_key: str, folds: Iterable[Fold], rerun: bool) -> None:
    """Refuse to refit a run key in place under another walk-forward layout unless asked to."""
    moved = other_layout(run_key, folds)
    if moved and not rerun:
        raise RunError(
            f"{run_key} cached folds {moved} for another walk-forward layout; "
            "fit them with the layout they were written with, use a new run key, or rerun"
        )

"""The research schedule's data_quality_log rows: one per day and check, warnings sent out."""

from __future__ import annotations

from datetime import date
from typing import Any

from celery import Task
from django.db import transaction

from apps.etl.alerts import dispatch
from apps.etl.models import DataQualityLog

Severity = DataQualityLog.Severity
RETRAIN_WINDOW = 5
STARTED = "started"
ALERTED = "alerted"


def month(check: str, day: date) -> Any:
    return DataQualityLog.objects.filter(
        check_name=check, date__year=day.year, date__month=day.month
    )


def append(day: date, check: str, severity: str, detail: dict[str, Any]) -> None:
    row = DataQualityLog.objects.create(
        date=day, check_name=check, severity=severity, detail=detail
    )
    if severity != Severity.INFO:
        dispatch([row])


def record(
    day: date, check: str, severity: str, detail: dict[str, Any], alert: bool = True
) -> None:
    """One row per day and check, replaced on rerun; warnings are sent as alerts."""
    with transaction.atomic():
        DataQualityLog.objects.filter(date=day, check_name=check).delete()
        row = DataQualityLog.objects.create(
            date=day, check_name=check, severity=severity, detail=detail
        )
    if alert and severity != Severity.INFO:
        dispatch([row])


def alert_dead(check: str) -> None:
    """Alert once for each run a dead worker left started: one worker never has two at a time."""
    left = DataQualityLog.objects.filter(check_name=check, detail__reason=STARTED)
    dead = list(left.exclude(detail__has_key=ALERTED).order_by("date"))
    dispatch(dead)
    for row in dead:
        row.detail = {**row.detail, ALERTED: True}
        row.save(update_fields=["detail"])


def worker_processes(task: Task[Any, Any]) -> Any:
    """The worker's configured process count; the schedule runs only when it is exactly 1."""
    return task.app.conf.get("worker_concurrency")

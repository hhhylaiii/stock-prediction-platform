"""Checks and choices that more than one research table uses."""

from django.db import models


def unit_interval(*fields: str) -> models.Q:
    """Each column is NULL or within [0, 1]."""
    condition = models.Q()
    for field in fields:
        condition &= models.Q(**{f"{field}__gte": 0, f"{field}__lte": 1}) | models.Q(
            **{f"{field}__isnull": True}
        )
    return condition


class BookPhase(models.TextChoices):
    LIST = "list", "名單"
    FILL = "fill", "成交"


class BookStatus(models.TextChoices):
    LISTED = "listed", "有名單"
    NO_PREDICTION = "no_prediction", "當天無預測"
    TRADED = "traded", "照名單結算"
    IDLE = "idle", "只估值"


LIST_STATUSES = [BookStatus.LISTED.value, BookStatus.NO_PREDICTION.value]
FILL_STATUSES = [BookStatus.TRADED.value, BookStatus.IDLE.value]

"""The technical list and its two shadow books; rows are added and never recomputed.

A price is raw and unrounded, on the basis of the one day its table names.
"""

from django.db import models
from django.utils import timezone

from apps.market.models import finite
from apps.research.columns import (
    FILL_STATUSES,
    LIST_STATUSES,
    BookPhase,
    BookStatus,
    unit_interval,
)
from apps.research.technical.position import Reason


def _all_set(*fields: str) -> models.Q:
    return models.Q(**{f"{field}__isnull": False for field in fields})


def _all_empty(*fields: str) -> models.Q:
    return models.Q(**{f"{field}__isnull": True for field in fields})


def _together(*fields: str) -> models.Q:
    """All of the columns are NULL or none is."""
    return _all_set(*fields) | _all_empty(*fields)


UNPRICED = ["", Reason.DELISTED.value]


class TechnicalSignal(models.Model):
    """One pool stock on a signal day; its prices are raw prices of that day."""

    pk = models.CompositePrimaryKey("date", "stock_id")
    date = models.DateField()
    stock_id = models.CharField(max_length=10)
    tech_score = models.FloatField()
    tech_pct = models.FloatField()
    platform_pct = models.FloatField(null=True, blank=True)
    platform_pct_universe = models.FloatField(null=True, blank=True)
    pct_sum = models.FloatField(null=True, blank=True)
    rank_pct = models.FloatField(null=True, blank=True)
    buy_order = models.PositiveIntegerField(null=True, blank=True)
    entry_ref = models.FloatField()
    atr = models.FloatField(null=True, blank=True)
    stop = models.FloatField(null=True, blank=True)
    target_ref = models.FloatField(null=True, blank=True)
    support = models.FloatField(null=True, blank=True)
    support_date = models.DateField(null=True, blank=True)
    resistance = models.FloatField(null=True, blank=True)
    resistance_date = models.DateField(null=True, blank=True)
    tags = models.JSONField(default=list, blank=True)

    class Meta:
        db_table = "technical_signal"
        indexes = [models.Index(fields=["stock_id", "date"], name="technical_signal_stock_date")]
        constraints = [
            models.UniqueConstraint(
                fields=["date", "buy_order"], name="technical_signal_buy_order_unique"
            ),
            models.CheckConstraint(
                condition=finite(
                    "tech_score", "entry_ref", "atr", "stop", "target_ref", "support", "resistance"
                ),
                name="technical_signal_finite",
            ),
            models.CheckConstraint(
                condition=unit_interval(
                    "tech_pct", "platform_pct", "platform_pct_universe", "rank_pct"
                ),
                name="technical_signal_unit_interval",
            ),
            models.CheckConstraint(
                condition=models.Q(pct_sum__gte=0, pct_sum__lte=2) | _all_empty("pct_sum"),
                name="technical_signal_sum_range",
            ),
            models.CheckConstraint(
                condition=_together("platform_pct", "pct_sum", "rank_pct"),
                name="technical_signal_rank_needs_platform",
            ),
            models.CheckConstraint(
                condition=_together("atr", "stop", "target_ref"),
                name="technical_signal_stop_needs_atr",
            ),
            models.CheckConstraint(
                condition=(models.Q(buy_order__gte=1) & _all_set("buy_order", "rank_pct", "atr"))
                | (_all_empty("buy_order") & (_all_empty("rank_pct") | _all_empty("atr"))),
                name="technical_signal_buy_order_of_ranked",
            ),
            *(
                models.CheckConstraint(
                    condition=_all_empty(level, f"{level}_date")
                    | (
                        _all_set(level, f"{level}_date")
                        & models.Q(**{f"{level}_date__lt": models.F("date")})
                    ),
                    name=f"technical_signal_{level}_dated",
                )
                for level in ("support", "resistance")
            ),
        ]

    def __str__(self) -> str:
        return f"{self.date} {self.stock_id}"


class TechnicalTrade(models.Model):
    """One entry and its exit, for both cost books; a book that did not buy it has no spent.

    Entry prices are raw prices of the entry day, exit_price one of the exit day, both without
    slippage. The exit is filled in once.
    """

    pk = models.CompositePrimaryKey("signal_date", "stock_id")
    signal_date = models.DateField()
    stock_id = models.CharField(max_length=10)
    entry_date = models.DateField()
    entry_price = models.FloatField()
    atr = models.FloatField()
    stop = models.FloatField()
    target_ref = models.FloatField()
    spent_full = models.FloatField(null=True, blank=True)
    spent_discounted = models.FloatField(null=True, blank=True)
    exit_date = models.DateField(null=True, blank=True)
    exit_reason = models.CharField(
        max_length=8, blank=True, default="", choices=[(kind.value, kind.value) for kind in Reason]
    )
    waited = models.PositiveIntegerField(null=True, blank=True)
    limit_down_open = models.BooleanField(null=True, blank=True)
    exit_price = models.FloatField(null=True, blank=True)
    net_full = models.FloatField(null=True, blank=True)
    net_discounted = models.FloatField(null=True, blank=True)

    class Meta:
        db_table = "technical_trade"
        constraints = [
            models.CheckConstraint(
                condition=finite(
                    "entry_price",
                    "atr",
                    "stop",
                    "target_ref",
                    "spent_full",
                    "spent_discounted",
                    "exit_price",
                    "net_full",
                    "net_discounted",
                ),
                name="technical_trade_finite",
            ),
            models.CheckConstraint(
                condition=models.Q(entry_date__gt=models.F("signal_date"))
                & (_all_empty("exit_date") | models.Q(exit_date__gte=models.F("entry_date"))),
                name="technical_trade_days_ordered",
            ),
            models.CheckConstraint(
                condition=_all_set("spent_full") | _all_set("spent_discounted"),
                name="technical_trade_bought_by_a_book",
            ),
            models.CheckConstraint(
                condition=(
                    _all_set("exit_date", "waited", "limit_down_open")
                    & models.Q(exit_reason__in=[kind.value for kind in Reason])
                )
                | (_all_empty("exit_date", "waited", "limit_down_open") & models.Q(exit_reason="")),
                name="technical_trade_exit_complete",
            ),
            models.CheckConstraint(
                condition=(_all_set("exit_price") & ~models.Q(exit_reason__in=UNPRICED))
                | (_all_empty("exit_price") & models.Q(exit_reason__in=UNPRICED)),
                name="technical_trade_priced_unless_delisted",
            ),
            *(
                models.CheckConstraint(
                    condition=_all_set(f"net_{book}", "exit_date", f"spent_{book}")
                    | (
                        _all_empty(f"net_{book}")
                        & (_all_empty("exit_date") | _all_empty(f"spent_{book}"))
                    ),
                    name=f"technical_trade_net_{book}_of_exit",
                )
                for book in ("full", "discounted")
            ),
        ]

    def __str__(self) -> str:
        return f"{self.signal_date} {self.stock_id}"


class TechnicalBook(models.TextChoices):
    FULL = "tech-full", "全額"
    DISCOUNTED = "tech-discounted", "折扣加滑價"


LIST_FIELDS = ("pool_count", "scored_count", "technical_run", "actions")
FILL_FIELDS = ("value", "cash", "held", "buys", "sells", "traded", "ledger")


class TechnicalBookDay(models.Model):
    """A book's list before a trade day's open, or its fill once that day has closed.

    actions and ledger are arrays: jsonb reorders an object's keys, and with them a float sum.
    """

    pk = models.CompositePrimaryKey("book", "signal_date", "phase")
    book = models.CharField(max_length=32, choices=TechnicalBook.choices)
    signal_date = models.DateField()
    phase = models.CharField(max_length=4, choices=BookPhase.choices)
    trade_date = models.DateField()
    status = models.CharField(max_length=16, choices=BookStatus.choices)
    rule_version = models.CharField(max_length=32)
    pool_count = models.PositiveIntegerField(null=True, blank=True)
    scored_count = models.PositiveIntegerField(null=True, blank=True)
    platform_run_id = models.CharField(max_length=128, blank=True, default="")
    technical_run = models.ForeignKey(
        "research.TechnicalModel",
        on_delete=models.PROTECT,
        null=True,
        blank=True,
        related_name="book_days",
    )
    actions = models.JSONField(null=True, blank=True)
    value = models.FloatField(null=True, blank=True)
    cash = models.FloatField(null=True, blank=True)
    held = models.PositiveIntegerField(null=True, blank=True)
    buys = models.PositiveIntegerField(null=True, blank=True)
    sells = models.PositiveIntegerField(null=True, blank=True)
    traded = models.FloatField(null=True, blank=True)
    ledger = models.JSONField(null=True, blank=True)
    backfilled = models.BooleanField(default=False)
    recorded_at = models.DateTimeField(default=timezone.now)

    class Meta:
        db_table = "technical_book_day"
        constraints = [
            models.CheckConstraint(
                condition=models.Q(book__in=TechnicalBook.values),
                name="technical_book_day_book_known",
            ),
            models.CheckConstraint(
                condition=models.Q(phase=BookPhase.LIST, status__in=LIST_STATUSES)
                | models.Q(phase=BookPhase.FILL, status__in=FILL_STATUSES),
                name="technical_book_day_status_of_phase",
            ),
            models.CheckConstraint(
                condition=models.Q(trade_date__gt=models.F("signal_date")),
                name="technical_book_day_trades_after_signal",
            ),
            models.CheckConstraint(
                condition=(
                    models.Q(phase=BookPhase.LIST)
                    & _all_set(*LIST_FIELDS)
                    & _all_empty(*FILL_FIELDS)
                )
                | (
                    models.Q(phase=BookPhase.FILL, platform_run_id="")
                    & _all_set(*FILL_FIELDS)
                    & _all_empty(*LIST_FIELDS)
                ),
                name="technical_book_day_phase_fields",
            ),
            models.CheckConstraint(
                condition=models.Q(phase=BookPhase.FILL)
                | (
                    models.Q(status=BookStatus.LISTED, scored_count__gte=1)
                    & models.Q(scored_count__lte=models.F("pool_count"))
                    & ~models.Q(platform_run_id="")
                )
                | models.Q(status=BookStatus.NO_PREDICTION, scored_count=0),
                name="technical_book_day_listed_when_scored",
            ),
            models.CheckConstraint(
                condition=finite("value", "cash", "traded"), name="technical_book_day_finite"
            ),
        ]

    def __str__(self) -> str:
        return f"{self.book} {self.signal_date} {self.phase}"

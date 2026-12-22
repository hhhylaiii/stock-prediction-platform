import django.db.models.deletion
import django.utils.timezone
from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("research", "0014_technical_model"),
    ]

    operations = [
        migrations.CreateModel(
            name="TechnicalSignal",
            fields=[
                (
                    "pk",
                    models.CompositePrimaryKey(
                        "date",
                        "stock_id",
                        blank=True,
                        editable=False,
                        primary_key=True,
                        serialize=False,
                    ),
                ),
                ("date", models.DateField()),
                ("stock_id", models.CharField(max_length=10)),
                ("tech_score", models.FloatField()),
                ("tech_pct", models.FloatField()),
                ("platform_pct", models.FloatField(blank=True, null=True)),
                ("platform_pct_universe", models.FloatField(blank=True, null=True)),
                ("pct_sum", models.FloatField(blank=True, null=True)),
                ("rank_pct", models.FloatField(blank=True, null=True)),
                ("buy_order", models.PositiveIntegerField(blank=True, null=True)),
                ("entry_ref", models.FloatField()),
                ("atr", models.FloatField(blank=True, null=True)),
                ("stop", models.FloatField(blank=True, null=True)),
                ("target_ref", models.FloatField(blank=True, null=True)),
                ("support", models.FloatField(blank=True, null=True)),
                ("support_date", models.DateField(blank=True, null=True)),
                ("resistance", models.FloatField(blank=True, null=True)),
                ("resistance_date", models.DateField(blank=True, null=True)),
                ("tags", models.JSONField(blank=True, default=list)),
            ],
            options={
                "db_table": "technical_signal",
                "indexes": [
                    models.Index(fields=["stock_id", "date"], name="technical_signal_stock_date")
                ],
                "constraints": [
                    models.UniqueConstraint(
                        fields=("date", "buy_order"), name="technical_signal_buy_order_unique"
                    ),
                    models.CheckConstraint(
                        condition=models.Q(
                            ("tech_score__gt", float("-inf")),
                            ("tech_score__lt", float("inf")),
                            ("entry_ref__gt", float("-inf")),
                            ("entry_ref__lt", float("inf")),
                            ("atr__gt", float("-inf")),
                            ("atr__lt", float("inf")),
                            ("stop__gt", float("-inf")),
                            ("stop__lt", float("inf")),
                            ("target_ref__gt", float("-inf")),
                            ("target_ref__lt", float("inf")),
                            ("support__gt", float("-inf")),
                            ("support__lt", float("inf")),
                            ("resistance__gt", float("-inf")),
                            ("resistance__lt", float("inf")),
                        ),
                        name="technical_signal_finite",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(
                            models.Q(
                                models.Q(("tech_pct__gte", 0), ("tech_pct__lte", 1)),
                                ("tech_pct__isnull", True),
                                _connector="OR",
                            ),
                            models.Q(
                                models.Q(("platform_pct__gte", 0), ("platform_pct__lte", 1)),
                                ("platform_pct__isnull", True),
                                _connector="OR",
                            ),
                            models.Q(
                                models.Q(
                                    ("platform_pct_universe__gte", 0),
                                    ("platform_pct_universe__lte", 1),
                                ),
                                ("platform_pct_universe__isnull", True),
                                _connector="OR",
                            ),
                            models.Q(
                                models.Q(("rank_pct__gte", 0), ("rank_pct__lte", 1)),
                                ("rank_pct__isnull", True),
                                _connector="OR",
                            ),
                        ),
                        name="technical_signal_unit_interval",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(
                            models.Q(("pct_sum__gte", 0), ("pct_sum__lte", 2)),
                            ("pct_sum__isnull", True),
                            _connector="OR",
                        ),
                        name="technical_signal_sum_range",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(
                            models.Q(
                                ("pct_sum__isnull", False),
                                ("platform_pct__isnull", False),
                                ("rank_pct__isnull", False),
                            ),
                            models.Q(
                                ("pct_sum__isnull", True),
                                ("platform_pct__isnull", True),
                                ("rank_pct__isnull", True),
                            ),
                            _connector="OR",
                        ),
                        name="technical_signal_rank_needs_platform",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(
                            models.Q(
                                ("atr__isnull", False),
                                ("stop__isnull", False),
                                ("target_ref__isnull", False),
                            ),
                            models.Q(
                                ("atr__isnull", True),
                                ("stop__isnull", True),
                                ("target_ref__isnull", True),
                            ),
                            _connector="OR",
                        ),
                        name="technical_signal_stop_needs_atr",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(
                            models.Q(
                                ("buy_order__gte", 1),
                                ("atr__isnull", False),
                                ("buy_order__isnull", False),
                                ("rank_pct__isnull", False),
                            ),
                            models.Q(
                                ("buy_order__isnull", True),
                                models.Q(
                                    ("rank_pct__isnull", True),
                                    ("atr__isnull", True),
                                    _connector="OR",
                                ),
                            ),
                            _connector="OR",
                        ),
                        name="technical_signal_buy_order_of_ranked",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(
                            models.Q(("support__isnull", True), ("support_date__isnull", True)),
                            models.Q(
                                ("support__isnull", False),
                                ("support_date__isnull", False),
                                ("support_date__lt", models.F("date")),
                            ),
                            _connector="OR",
                        ),
                        name="technical_signal_support_dated",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(
                            models.Q(
                                ("resistance__isnull", True), ("resistance_date__isnull", True)
                            ),
                            models.Q(
                                ("resistance__isnull", False),
                                ("resistance_date__isnull", False),
                                ("resistance_date__lt", models.F("date")),
                            ),
                            _connector="OR",
                        ),
                        name="technical_signal_resistance_dated",
                    ),
                ],
            },
        ),
        migrations.CreateModel(
            name="TechnicalTrade",
            fields=[
                (
                    "pk",
                    models.CompositePrimaryKey(
                        "signal_date",
                        "stock_id",
                        blank=True,
                        editable=False,
                        primary_key=True,
                        serialize=False,
                    ),
                ),
                ("signal_date", models.DateField()),
                ("stock_id", models.CharField(max_length=10)),
                ("entry_date", models.DateField()),
                ("entry_price", models.FloatField()),
                ("atr", models.FloatField()),
                ("stop", models.FloatField()),
                ("target_ref", models.FloatField()),
                ("spent_full", models.FloatField(blank=True, null=True)),
                ("spent_discounted", models.FloatField(blank=True, null=True)),
                ("exit_date", models.DateField(blank=True, null=True)),
                (
                    "exit_reason",
                    models.CharField(
                        blank=True,
                        choices=[
                            ("stop", "stop"),
                            ("gap", "gap"),
                            ("check", "check"),
                            ("cap", "cap"),
                            ("delisted", "delisted"),
                        ],
                        default="",
                        max_length=8,
                    ),
                ),
                ("waited", models.PositiveIntegerField(blank=True, null=True)),
                ("limit_down_open", models.BooleanField(blank=True, null=True)),
                ("exit_price", models.FloatField(blank=True, null=True)),
                ("net_full", models.FloatField(blank=True, null=True)),
                ("net_discounted", models.FloatField(blank=True, null=True)),
            ],
            options={
                "db_table": "technical_trade",
                "constraints": [
                    models.CheckConstraint(
                        condition=models.Q(
                            ("entry_price__gt", float("-inf")),
                            ("entry_price__lt", float("inf")),
                            ("atr__gt", float("-inf")),
                            ("atr__lt", float("inf")),
                            ("stop__gt", float("-inf")),
                            ("stop__lt", float("inf")),
                            ("target_ref__gt", float("-inf")),
                            ("target_ref__lt", float("inf")),
                            ("spent_full__gt", float("-inf")),
                            ("spent_full__lt", float("inf")),
                            ("spent_discounted__gt", float("-inf")),
                            ("spent_discounted__lt", float("inf")),
                            ("exit_price__gt", float("-inf")),
                            ("exit_price__lt", float("inf")),
                            ("net_full__gt", float("-inf")),
                            ("net_full__lt", float("inf")),
                            ("net_discounted__gt", float("-inf")),
                            ("net_discounted__lt", float("inf")),
                        ),
                        name="technical_trade_finite",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(
                            ("entry_date__gt", models.F("signal_date")),
                            models.Q(
                                ("exit_date__isnull", True),
                                ("exit_date__gte", models.F("entry_date")),
                                _connector="OR",
                            ),
                        ),
                        name="technical_trade_days_ordered",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(
                            ("spent_full__isnull", False),
                            ("spent_discounted__isnull", False),
                            _connector="OR",
                        ),
                        name="technical_trade_bought_by_a_book",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(
                            models.Q(
                                ("exit_date__isnull", False),
                                ("limit_down_open__isnull", False),
                                ("waited__isnull", False),
                                ("exit_reason__in", ["stop", "gap", "check", "cap", "delisted"]),
                            ),
                            models.Q(
                                ("exit_date__isnull", True),
                                ("limit_down_open__isnull", True),
                                ("waited__isnull", True),
                                ("exit_reason", ""),
                            ),
                            _connector="OR",
                        ),
                        name="technical_trade_exit_complete",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(
                            models.Q(
                                ("exit_price__isnull", False),
                                models.Q(("exit_reason__in", ["", "delisted"]), _negated=True),
                            ),
                            models.Q(
                                ("exit_price__isnull", True), ("exit_reason__in", ["", "delisted"])
                            ),
                            _connector="OR",
                        ),
                        name="technical_trade_priced_unless_delisted",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(
                            models.Q(
                                ("exit_date__isnull", False),
                                ("net_full__isnull", False),
                                ("spent_full__isnull", False),
                            ),
                            models.Q(
                                ("net_full__isnull", True),
                                models.Q(
                                    ("exit_date__isnull", True),
                                    ("spent_full__isnull", True),
                                    _connector="OR",
                                ),
                            ),
                            _connector="OR",
                        ),
                        name="technical_trade_net_full_of_exit",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(
                            models.Q(
                                ("exit_date__isnull", False),
                                ("net_discounted__isnull", False),
                                ("spent_discounted__isnull", False),
                            ),
                            models.Q(
                                ("net_discounted__isnull", True),
                                models.Q(
                                    ("exit_date__isnull", True),
                                    ("spent_discounted__isnull", True),
                                    _connector="OR",
                                ),
                            ),
                            _connector="OR",
                        ),
                        name="technical_trade_net_discounted_of_exit",
                    ),
                ],
            },
        ),
        migrations.CreateModel(
            name="TechnicalBookDay",
            fields=[
                (
                    "pk",
                    models.CompositePrimaryKey(
                        "book",
                        "signal_date",
                        "phase",
                        blank=True,
                        editable=False,
                        primary_key=True,
                        serialize=False,
                    ),
                ),
                (
                    "book",
                    models.CharField(
                        choices=[("tech-full", "全額"), ("tech-discounted", "折扣加滑價")],
                        max_length=32,
                    ),
                ),
                ("signal_date", models.DateField()),
                (
                    "phase",
                    models.CharField(choices=[("list", "名單"), ("fill", "成交")], max_length=4),
                ),
                ("trade_date", models.DateField()),
                (
                    "status",
                    models.CharField(
                        choices=[
                            ("listed", "有名單"),
                            ("no_prediction", "當天無預測"),
                            ("traded", "照名單結算"),
                            ("idle", "只估值"),
                        ],
                        max_length=16,
                    ),
                ),
                ("rule_version", models.CharField(max_length=32)),
                ("pool_count", models.PositiveIntegerField(blank=True, null=True)),
                ("scored_count", models.PositiveIntegerField(blank=True, null=True)),
                ("platform_run_id", models.CharField(blank=True, default="", max_length=128)),
                ("actions", models.JSONField(blank=True, null=True)),
                ("value", models.FloatField(blank=True, null=True)),
                ("cash", models.FloatField(blank=True, null=True)),
                ("held", models.PositiveIntegerField(blank=True, null=True)),
                ("buys", models.PositiveIntegerField(blank=True, null=True)),
                ("sells", models.PositiveIntegerField(blank=True, null=True)),
                ("traded", models.FloatField(blank=True, null=True)),
                ("ledger", models.JSONField(blank=True, null=True)),
                ("backfilled", models.BooleanField(default=False)),
                ("recorded_at", models.DateTimeField(default=django.utils.timezone.now)),
                (
                    "technical_run",
                    models.ForeignKey(
                        blank=True,
                        null=True,
                        on_delete=django.db.models.deletion.PROTECT,
                        related_name="book_days",
                        to="research.technicalmodel",
                    ),
                ),
            ],
            options={
                "db_table": "technical_book_day",
                "constraints": [
                    models.CheckConstraint(
                        condition=models.Q(("book__in", ["tech-full", "tech-discounted"])),
                        name="technical_book_day_book_known",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(
                            models.Q(
                                ("phase", "list"), ("status__in", ["listed", "no_prediction"])
                            ),
                            models.Q(("phase", "fill"), ("status__in", ["traded", "idle"])),
                            _connector="OR",
                        ),
                        name="technical_book_day_status_of_phase",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(("trade_date__gt", models.F("signal_date"))),
                        name="technical_book_day_trades_after_signal",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(
                            models.Q(
                                ("phase", "list"),
                                ("actions__isnull", False),
                                ("pool_count__isnull", False),
                                ("scored_count__isnull", False),
                                ("technical_run__isnull", False),
                                ("buys__isnull", True),
                                ("cash__isnull", True),
                                ("held__isnull", True),
                                ("ledger__isnull", True),
                                ("sells__isnull", True),
                                ("traded__isnull", True),
                                ("value__isnull", True),
                            ),
                            models.Q(
                                ("phase", "fill"),
                                ("platform_run_id", ""),
                                ("buys__isnull", False),
                                ("cash__isnull", False),
                                ("held__isnull", False),
                                ("ledger__isnull", False),
                                ("sells__isnull", False),
                                ("traded__isnull", False),
                                ("value__isnull", False),
                                ("actions__isnull", True),
                                ("pool_count__isnull", True),
                                ("scored_count__isnull", True),
                                ("technical_run__isnull", True),
                            ),
                            _connector="OR",
                        ),
                        name="technical_book_day_phase_fields",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(
                            ("phase", "fill"),
                            models.Q(
                                ("scored_count__gte", 1),
                                ("status", "listed"),
                                ("scored_count__lte", models.F("pool_count")),
                                models.Q(("platform_run_id", ""), _negated=True),
                            ),
                            models.Q(("scored_count", 0), ("status", "no_prediction")),
                            _connector="OR",
                        ),
                        name="technical_book_day_listed_when_scored",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(
                            ("value__gt", float("-inf")),
                            ("value__lt", float("inf")),
                            ("cash__gt", float("-inf")),
                            ("cash__lt", float("inf")),
                            ("traded__gt", float("-inf")),
                            ("traded__lt", float("inf")),
                        ),
                        name="technical_book_day_finite",
                    ),
                ],
            },
        ),
    ]

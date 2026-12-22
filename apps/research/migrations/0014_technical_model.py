import django.utils.timezone
from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("research", "0013_shadow_candidates"),
    ]

    operations = [
        migrations.CreateModel(
            name="TechnicalModel",
            fields=[
                ("run_id", models.CharField(max_length=64, primary_key=True, serialize=False)),
                ("as_of", models.DateField()),
                ("train_start", models.DateField()),
                ("train_end", models.DateField()),
                ("rows", models.PositiveIntegerField()),
                ("path", models.CharField(max_length=255)),
                ("sha256", models.CharField(max_length=64)),
                ("recipe", models.JSONField()),
                ("first_signal", models.DateField(unique=True)),
                ("frozen_at", models.DateTimeField(default=django.utils.timezone.now)),
            ],
            options={
                "db_table": "technical_model",
                "constraints": [
                    models.CheckConstraint(
                        condition=models.Q(("sha256__regex", "^[0-9a-f]{64}$")),
                        name="technical_model_sha256",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(("rows__gte", 1)), name="technical_model_rows"
                    ),
                    models.CheckConstraint(
                        condition=models.Q(
                            ("train_start__lt", models.F("train_end")),
                            ("train_end__lt", models.F("as_of")),
                        ),
                        name="technical_model_window",
                    ),
                    models.CheckConstraint(
                        condition=models.Q(("first_signal__gt", models.F("as_of"))),
                        name="technical_model_scores_after_as_of",
                    ),
                ],
            },
        ),
    ]

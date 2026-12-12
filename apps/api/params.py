"""Query-string validation; a bad value answers 400 with the failing fields."""

from typing import Any

from rest_framework import serializers
from rest_framework.request import Request

from apps.api.serving import DEFAULT_HORIZON
from apps.market.models import Market


def parse(query: type[serializers.Serializer[Any]], request: Request) -> dict[str, Any]:
    serializer = query(data=request.query_params)
    serializer.is_valid(raise_exception=True)
    return dict(serializer.validated_data)


class PriceQuery(serializers.Serializer[Any]):
    days = serializers.IntegerField(min_value=1, max_value=500, default=60)


class BarsQuery(serializers.Serializer[Any]):
    before = serializers.DateField(required=False)
    limit = serializers.IntegerField(min_value=1, max_value=1000, default=500)


class WindowQuery(serializers.Serializer[Any]):
    start = serializers.DateField()
    end = serializers.DateField()

    def validate(self, attrs: dict[str, Any]) -> dict[str, Any]:
        if attrs["start"] > attrs["end"]:
            raise serializers.ValidationError({"end": ["結束日不能早於開始日。"]})
        return attrs


class RunQuery(serializers.Serializer[Any]):
    date = serializers.DateField(required=False)
    scope = serializers.ChoiceField(choices=["day", "covering"], default="day")


class QualityQuery(serializers.Serializer[Any]):
    days = serializers.IntegerField(min_value=1, max_value=120, default=30)


ORDERINGS = (
    "rank",
    "-close",
    "close",
    "-ret_pred",
    "ret_pred",
    "-price_pred",
    "price_pred",
    "-prob_up_5pct",
    "prob_up_5pct",
    "-prev_rank",
    "prev_rank",
)


class PredictionQuery(serializers.Serializer[Any]):
    horizon = serializers.ChoiceField(choices=[5, 20], default=DEFAULT_HORIZON)
    date = serializers.DateField(required=False)
    market = serializers.ChoiceField(choices=Market.values, required=False)
    q = serializers.CharField(max_length=32, required=False, allow_blank=True)
    ordering = serializers.ChoiceField(choices=ORDERINGS, default="rank")


class StockSearchQuery(serializers.Serializer[Any]):
    q = serializers.CharField(max_length=32)


class DateQuery(serializers.Serializer[Any]):
    date = serializers.DateField(required=False)


class FeatureQuery(serializers.Serializer[Any]):
    horizon = serializers.ChoiceField(choices=[5, 20], default=DEFAULT_HORIZON)
    date = serializers.DateField(required=False)


class HistoryQuery(serializers.Serializer[Any]):
    horizon = serializers.ChoiceField(choices=[5, 20], default=DEFAULT_HORIZON)


class MonthlyIcQuery(serializers.Serializer[Any]):
    horizon = serializers.ChoiceField(choices=[5, 20], required=False)
    months = serializers.IntegerField(min_value=1, max_value=120, default=24)

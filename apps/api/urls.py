from django.urls import path, re_path

from apps.api.holding import HoldingView
from apps.api.index_closes import IndexClosesView
from apps.api.model_runs import ModelListView, MonthlyIcView
from apps.api.ops import CorrectionsView, DataQualityView, EtlRunListView, NotFoundView
from apps.api.predictions import PredictionListView
from apps.api.status import StatusView
from apps.api.stock_bars import StockBarsView
from apps.api.stock_chips import StockChipsView, StockEventsView, StockHoldersView
from apps.api.stock_features import StockFeaturesView
from apps.api.stock_history import StockHistoryView
from apps.api.stock_predictions import StockPredictionsView
from apps.api.stocks import StockDetailView, StockPricesView, StockSearchView
from apps.api.technical import StockTechnicalView, TechnicalSignalsView
from apps.api.technical_performance import TechnicalPerformanceView

app_name = "api"

STOCK = r"^stocks/(?P<stock_id>[0-9A-Za-z]{1,10})"

urlpatterns = [
    path("stocks", StockSearchView.as_view(), name="stock-search"),
    re_path(STOCK + r"$", StockDetailView.as_view(), name="stock-detail"),
    re_path(STOCK + r"/prices$", StockPricesView.as_view(), name="stock-prices"),
    re_path(STOCK + r"/bars$", StockBarsView.as_view(), name="stock-bars"),
    re_path(STOCK + r"/chips$", StockChipsView.as_view(), name="stock-chips"),
    re_path(STOCK + r"/holders$", StockHoldersView.as_view(), name="stock-holders"),
    re_path(STOCK + r"/events$", StockEventsView.as_view(), name="stock-events"),
    re_path(STOCK + r"/predictions$", StockPredictionsView.as_view(), name="stock-predictions"),
    re_path(STOCK + r"/features$", StockFeaturesView.as_view(), name="stock-features"),
    re_path(STOCK + r"/history$", StockHistoryView.as_view(), name="stock-history"),
    re_path(STOCK + r"/technical$", StockTechnicalView.as_view(), name="stock-technical"),
    re_path(
        r"^indices/(?P<index_id>[A-Z_]{1,16})/closes$",
        IndexClosesView.as_view(),
        name="index-closes",
    ),
    path("status", StatusView.as_view(), name="status"),
    path("predictions", PredictionListView.as_view(), name="predictions"),
    path("models", ModelListView.as_view(), name="models"),
    path("holding", HoldingView.as_view(), name="holding"),
    path("technical/signals", TechnicalSignalsView.as_view(), name="technical-signals"),
    path("technical/performance", TechnicalPerformanceView.as_view(), name="technical-performance"),
    path("models/ic-monthly", MonthlyIcView.as_view(), name="models-ic-monthly"),
    path("etl/runs", EtlRunListView.as_view(), name="etl-runs"),
    path("data-quality", DataQualityView.as_view(), name="data-quality"),
    path("data-quality/corrections", CorrectionsView.as_view(), name="data-quality-corrections"),
    re_path(r"", NotFoundView.as_view(), name="not-found"),
]

from pathlib import Path

import pytest
from django.contrib.staticfiles import finders
from django.test import Client

from apps.research.tasks import STEPS

VIEWS = ("view-today", "view-stock", "view-technical", "view-models")
ASSETS = (
    "web/app.css",
    "web/api.js",
    "web/app.js",
    "web/chart-chips.js",
    "web/chart-data.js",
    "web/chart-draw.js",
    "web/chart-forecast-view.js",
    "web/chart-forecast.js",
    "web/chart-indicators.js",
    "web/chart-plan.js",
    "web/chart-theme.js",
    "web/chart.js",
    "web/prefs.js",
    "web/technical-charts.js",
    "web/technical-next.js",
    "web/technical.js",
    "web/vendor/klinecharts-10.1.1.min.js",
)


def test_index_serves_the_four_hash_routed_views(client: Client) -> None:
    response = client.get("/")

    assert response.status_code == 200
    html = response.content.decode()
    assert html.count('<section class="view"') == len(VIEWS)
    for view in VIEWS:
        assert f'id="{view}"' in html


def test_index_loads_its_assets_from_static_only(client: Client) -> None:
    html = client.get("/").content.decode()

    for asset in ASSETS:
        assert f"/static/{asset}" in html
    assert "<style" not in html
    assert "<script>" not in html
    assert "googleapis" not in html


def test_index_carries_no_demo_numbers_or_prototype_copy(client: Client) -> None:
    html = client.get("/").content.decode()

    for demo in ("1,842", "0.041", "LightGBM 2026-10", "示意資料", "40 個特徵", "優於舊版"):
        assert demo not in html
    assert "四項健全性檢查" in html


@pytest.mark.parametrize("asset", ASSETS)
def test_assets_are_served_without_collectstatic(client: Client, asset: str) -> None:
    response = client.get(f"/static/{asset}")

    assert response.status_code == 200
    assert int(response["Content-Length"]) > 0


@pytest.mark.parametrize("method", ["post", "put", "delete"])
def test_index_only_answers_reads(client: Client, method: str) -> None:
    assert getattr(client, method)("/").status_code == 405


def test_prefs_load_blocking_in_the_head_before_any_other_script(client: Client) -> None:
    html = client.get("/").content.decode()
    head = html[: html.index("</head>")]
    tag = '<script src="/static/web/prefs.js"></script>'

    assert tag in head
    assert head.index("<script") == head.index(tag)
    assert head.index('rel="stylesheet"') < head.index(tag)


def test_the_technical_page_names_every_step_a_morning_can_stop_at() -> None:
    source = Path(str(finders.find("web/technical.js"))).read_text(encoding="utf-8")
    named = next(line for line in source.splitlines() if "const STEPS" in line)

    assert [step for step in STEPS if f" {step}: '" not in named] == []

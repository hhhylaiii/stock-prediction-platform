from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from playwright.sync_api import Page, expect
from pytest_django.live_server_helper import LiveServer

from apps.market.calendar import TradingDays
from apps.market.models import DailyPrice, IndexDaily
from apps.research.models import LabelDaily, ModelRun
from tests.api.conftest import add_bars, add_predictions, add_stock
from tests.e2e.conftest import Seed
from tests.e2e.test_stock_chart import chart, chart_box, open_tech

pytestmark = pytest.mark.e2e


def adjusted(page: Page) -> None:
    page.locator("#tech-basis [data-basis=adjusted]").click()
    expect(chart(page)).to_have_attribute("data-basis", "adjusted")
    expect(chart(page)).to_have_attribute("data-state", "ready")


def last_close(code: str) -> float:
    bar = DailyPrice.objects.filter(stock_id=code, close__isnull=False).latest("date")
    assert bar.close is not None
    return float(bar.close)


@pytest.fixture
def matured(predicted: Seed) -> Seed:
    """Two matured out-of-sample 20-day predictions of 2330."""
    sessions = predicted.sessions
    ModelRun.objects.filter(pk="quantile-h20").update(
        train_end=TradingDays.from_db().shift(sessions[-61], -20)
    )
    quantile = ModelRun.objects.get(pk="quantile-h20")
    band = {"q10": -0.05, "q50": 0.02, "q90": 0.12, "ret_pred": 0.02}
    for day, actual in ((sessions[-61], 0.2), (sessions[-41], 0.03)):
        add_predictions(quantile, day, 20, {"2330": band})
        LabelDaily.objects.create(
            stock_id="2330", date=day, horizon=20, fwd_ret=actual, fwd_ret_open=actual
        )
    return predicted


def test_the_fan_starts_at_the_last_close_on_adjusted_day_bars(
    page: Page, live_server: LiveServer, predicted: Seed
) -> None:
    open_tech(page, live_server, "2330")

    expect(chart(page)).to_have_attribute("data-fc-horizon", "20")
    expect(chart(page)).to_have_attribute("data-fan-marks", "0")
    expect(page.locator("#tech-fc-note")).to_contain_text("只在日 K、還原權息下顯示")
    adjusted(page)

    expect(chart(page)).to_have_attribute("data-fan-marks", "1")
    expect(chart(page)).to_have_attribute("data-fc-fan", "true")
    assert float(chart(page).get_attribute("data-fan-start") or "nan") == last_close("2330")
    expect(chart(page)).to_have_attribute("data-fan-day", predicted.last_session.isoformat())
    expect(page.locator("#tech-fc-note")).to_be_hidden()

    page.locator("#tech-fc-h [data-fc-h='5']").click()
    expect(chart(page)).to_have_attribute("data-fc-horizon", "5")
    expect(chart(page)).to_have_attribute("data-fan-marks", "1")
    page.locator("#tech-period [data-period=week]").click()
    expect(chart(page)).to_have_attribute("data-fan-marks", "0")
    page.locator("#tech-period [data-period=day]").click()
    expect(chart(page)).to_have_attribute("data-fan-marks", "1")
    page.locator("#tech-fc-bar [data-fc=fan]").uncheck()
    expect(chart(page)).to_have_attribute("data-fan-marks", "0")


def test_a_stock_without_predictions_says_so(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)

    expect(page.locator("#tech-fc-note")).to_contain_text("這檔目前沒有預測")
    expect(page.locator("#tech-fc-h [data-fc-h='20']")).to_be_disabled()
    expect(chart(page)).to_have_attribute("data-fc-horizon", "")


def test_past_predictions_mark_their_bars_and_name_both_returns(
    page: Page, live_server: LiveServer, matured: Seed
) -> None:
    open_tech(page, live_server, "2330")

    page.locator("#tech-fc-bar [data-fc=past]").check()

    expect(chart(page)).to_have_attribute("data-past-marks", "2")
    box = chart_box(page)
    found: list[str] = []
    for n in range(240):
        page.mouse.move(box["x"] + box["width"] * n / 240, box["y"] + box["height"] * 0.4)
        found = page.locator("#tech-info .tech-past").all_inner_texts()
        if found:
            break
    assert found in (["20 日預測 +2.00%，實際 +20.00%"], ["20 日預測 +2.00%，實際 +3.00%"])


def seed_taiex(sessions: tuple[date, ...]) -> dict[date, float]:
    closes = {day: 20000.0 + 25 * n for n, day in enumerate(sessions)}
    IndexDaily.objects.bulk_create(
        IndexDaily(index_id="TAIEX", date=day, close=Decimal(str(close)))
        for day, close in closes.items()
    )
    return closes


def percent(value: float) -> float:
    return round(value * 1e4) / 100


def test_compare_with_the_taiex_starts_both_at_zero_percent(
    page: Page, live_server: LiveServer, predicted: Seed
) -> None:
    closes = seed_taiex(predicted.sessions)
    open_tech(page, live_server, "2330")

    page.locator("#tech-compare").select_option("TAIEX")

    expect(chart(page)).to_have_attribute("data-compare", "加權指數")
    expect(chart(page)).to_have_attribute("data-axis", "percentage")
    expect(chart(page)).to_have_attribute("data-compare-first", "0")
    first = date.fromisoformat(chart(page).get_attribute("data-from") or "")
    expected = percent(closes[predicted.last_session] / closes[first] - 1)
    assert float(chart(page).get_attribute("data-compare-last") or "nan") == expected
    expect(page.locator('#tech-legend [data-legend="compare"]')).to_contain_text("加權指數")

    page.locator("#tech-compare").select_option("")
    expect(chart(page)).to_have_attribute("data-compare", "")
    expect(chart(page)).to_have_attribute("data-axis", "normal")


def test_compare_with_another_stock_follows_its_closes(
    page: Page, live_server: LiveServer, predicted: Seed
) -> None:
    add_stock(stock_id="2317", name="鴻海", industry="其他電子業")
    other = {day: 80.0 + n for n, day in enumerate(predicted.sessions)}
    add_bars("2317", list(other), list(other.values()))
    open_tech(page, live_server, "2330")

    page.locator("#tech-compare").select_option("stock")
    page.locator("#tech-compare-code").fill("2317")
    page.locator("#tech-compare-code").dispatch_event("change")

    expect(chart(page)).to_have_attribute("data-compare", "2317")
    expect(chart(page)).to_have_attribute("data-compare-first", "0")
    first = date.fromisoformat(chart(page).get_attribute("data-from") or "")
    expected = percent(other[predicted.last_session] / other[first] - 1)
    assert float(chart(page).get_attribute("data-compare-last") or "nan") == expected

    page.locator("#tech-compare-code").fill("0000")
    page.locator("#tech-compare-code").dispatch_event("change")
    expect(page.locator("#tech-fc-note")).to_contain_text("找不到 0000")
    expect(chart(page)).to_have_attribute("data-compare", "")


def test_a_snapshot_downloads_a_png(
    page: Page, live_server: LiveServer, predicted: Seed, tmp_path: Path
) -> None:
    open_tech(page, live_server, "2330")

    with page.expect_download() as download:
        page.locator("#tech-fc-bar [data-fc-act=shot]").click()

    path = tmp_path / "shot.png"
    download.value.save_as(path)
    assert download.value.suggested_filename.startswith("twp-2330-")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_fullscreen_takes_the_chart_pane(
    page: Page, live_server: LiveServer, predicted: Seed
) -> None:
    open_tech(page, live_server, "2330")

    page.locator("#tech-fc-bar [data-fc-act=full]").click()

    expect(page.locator("#tech-fc-bar [data-fc-act=full]")).to_have_text("離開全螢幕")
    assert page.evaluate("document.fullscreenElement && document.fullscreenElement.id") == (
        "tech-pane"
    )
    page.locator("#tech-fc-bar [data-fc-act=full]").click()
    expect(page.locator("#tech-fc-bar [data-fc-act=full]")).to_have_text("全螢幕")

import json
import re
from datetime import date

import pytest
from playwright.sync_api import Locator, Page, expect
from pytest_django.live_server_helper import LiveServer

from tests.e2e.test_stock_chart import chart, open_tech
from tests.e2e.test_stock_chart_drawings import line_at

pytestmark = pytest.mark.e2e

KEY = "twp-prefs"
RED = "rgb(244, 0, 0)"
GREEN = "rgb(0, 208, 0)"
RED_UP_VOLUME = "rgba(244,0,0,0.7) rgba(0,208,0,0.7)"
GREEN_UP_VOLUME = "rgba(0,208,0,0.7) rgba(244,0,0,0.7)"


ALPHAS = "[TwpPrefs.alpha('up', 0.7), TwpPrefs.alpha('down', 0.18)]"


def change(page: Page) -> Locator:
    return page.locator("#view-stock .price .chg")


def pick(page: Page, label: str) -> None:
    page.get_by_role("button", name="設定").click()
    page.locator("#prefs-panel").get_by_role("button", name=label, exact=True).click()


def stored(page: Page) -> object:
    return json.loads(page.evaluate(f"localStorage.getItem('{KEY}')") or "null")


def test_red_up_is_the_default_and_keeps_the_current_colors(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)

    expect(page.locator("html")).to_have_attribute("data-updown", "red-up")
    expect(chart(page)).to_have_attribute("data-up-color", "#F40000")
    expect(chart(page)).to_have_attribute("data-down-color", "#00D000")
    expect(chart(page)).to_have_attribute("data-volume-colors", RED_UP_VOLUME)
    expect(change(page)).to_have_text(re.compile(r"^\+"))
    expect(change(page)).to_have_css("color", RED)
    expect(page.locator("#prefs-panel")).to_be_hidden()
    assert stored(page) is None
    assert page.evaluate(ALPHAS) == ["rgba(244,0,0,0.7)", "rgba(0,208,0,0.18)"]


def test_green_up_swaps_candles_and_numbers_keeps_the_chart_and_survives_a_reload(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)
    line_at(page, (0.4, 0.3), (0.7, 0.2))
    expect(chart(page)).to_have_attribute("data-drawings", "1")
    before = {
        name: chart(page).get_attribute(name)
        for name in ("data-from", "data-to", "data-bars", "data-indicators", "data-drawings")
    }

    pick(page, "綠漲紅跌")

    expect(page.locator("html")).to_have_attribute("data-updown", "green-up")
    expect(chart(page)).to_have_attribute("data-up-color", "#00D000")
    expect(chart(page)).to_have_attribute("data-down-color", "#F40000")
    expect(chart(page)).to_have_attribute("data-volume-colors", GREEN_UP_VOLUME)
    expect(change(page)).to_have_css("color", GREEN)
    expect(page.locator("[data-value='green-up']")).to_have_attribute("aria-pressed", "true")
    assert page.evaluate(ALPHAS) == ["rgba(0,208,0,0.7)", "rgba(244,0,0,0.18)"]
    assert {name: chart(page).get_attribute(name) for name in before} == before
    assert stored(page) == {"updown": "green-up", "theme": "dark"}

    page.reload()
    expect(page.locator("html")).to_have_attribute("data-updown", "green-up")
    expect(change(page)).to_have_css("color", GREEN)
    page.get_by_role("tab", name="技術線圖").click()
    expect(chart(page)).to_have_attribute("data-up-color", "#00D000")
    expect(chart(page)).to_have_attribute("data-drawings-shown", "1")

    pick(page, "紅漲綠跌")
    expect(chart(page)).to_have_attribute("data-up-color", "#F40000")
    expect(change(page)).to_have_css("color", RED)
    assert stored(page) == {"updown": "red-up", "theme": "dark"}


@pytest.mark.parametrize(
    "text", ["not json", '{"updown": "purple"}', '["green-up"]', "null", '{"updown": 1}']
)
def test_a_damaged_preference_falls_back_to_red_up(
    page: Page, live_server: LiveServer, history: list[date], text: str
) -> None:
    page.goto(f"{live_server.url}/#stock-2317")
    page.evaluate("([key, text]) => localStorage.setItem(key, text)", [KEY, text])
    page.reload()

    expect(page.locator("html")).to_have_attribute("data-updown", "red-up")
    expect(change(page)).to_have_css("color", RED)
    expect(page.locator("[data-value='red-up']")).to_have_attribute("aria-pressed", "true")


def test_the_panel_fits_a_phone_and_closes_on_escape_or_an_outside_tap(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    page.set_viewport_size({"width": 375, "height": 740})
    page.goto(f"{live_server.url}/#stock-2317")
    toggle = page.get_by_role("button", name="設定")
    panel = page.locator("#prefs-panel")

    toggle.click()
    expect(panel).to_be_visible()
    expect(toggle).to_have_attribute("aria-expanded", "true")
    box = panel.bounding_box()
    assert box is not None
    assert box["x"] >= 0
    assert box["x"] + box["width"] <= 375

    panel.get_by_role("button", name="綠漲紅跌", exact=True).click()
    expect(panel).to_be_visible()
    expect(change(page)).to_have_css("color", GREEN)

    page.keyboard.press("Escape")
    expect(panel).to_be_hidden()
    expect(toggle).to_be_focused()

    toggle.click()
    page.locator("footer").click()
    expect(panel).to_be_hidden()
    expect(toggle).to_have_attribute("aria-expanded", "false")


def test_the_forecast_chart_hover_dot_follows_the_choice(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    page.goto(f"{live_server.url}/#stock-2317")
    pick(page, "綠漲紅跌")
    page.keyboard.press("Escape")
    overlay = page.locator("#price-chart .overlay")
    box = overlay.bounding_box()
    assert box is not None

    overlay.hover(position={"x": box["width"] / 3, "y": box["height"] / 2})

    dot = page.locator("#price-chart .hc")
    expect(dot).to_be_visible()
    fill = dot.get_attribute("fill")
    assert fill in ("var(--up)", "var(--down)")
    expect(dot).to_have_css("fill", GREEN if fill == "var(--up)" else RED)

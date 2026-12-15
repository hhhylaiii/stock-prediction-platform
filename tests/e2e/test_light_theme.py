import json
from datetime import date

import pytest
from playwright.sync_api import Page, expect
from pytest_django.live_server_helper import LiveServer

from tests.e2e.test_display_prefs import change, stored
from tests.e2e.test_stock_chart import chart, open_tech
from tests.e2e.test_stock_chart_drawings import line_at

pytestmark = pytest.mark.e2e

KEY = "twp-prefs"
DARK = {
    "bg": "rgb(27, 27, 26)",
    "ink": "rgb(236, 234, 228)",
    "axis": "#A3A19A",
    "grid": "rgb(42, 42, 40)",
}
LIGHT = {
    "bg": "rgb(251, 251, 249)",
    "ink": "rgb(27, 27, 26)",
    "axis": "#57564F",
    "grid": "rgb(230, 228, 222)",
}
DARK_LINES = "#D6B25E #B48EAD #C9C7C0 #8FBF9F #E3A2C2"
LIGHT_LINES = "#8C6A1D #8A5A86 #6B6A63 #3C7D52 #B5487F"
DARK_EMA = "EMA:#E3A2C2/#6FC2C9"
LIGHT_EMA = "EMA:#B5487F/#1D7E87"
DARK_AREA = "rgba(127,166,214,0.02) rgba(127,166,214,0.26)"
LIGHT_AREA = "rgba(62,111,168,0.02) rgba(62,111,168,0.26)"
RGB = {
    "#F40000": "rgb(244, 0, 0)",
    "#00D000": "rgb(0, 208, 0)",
    "#D60000": "rgb(214, 0, 0)",
    "#007A00": "rgb(0, 122, 0)",
}
COMBOS = [
    ("dark", "red-up", "#F40000", "#00D000"),
    ("dark", "green-up", "#00D000", "#F40000"),
    ("light", "red-up", "#D60000", "#007A00"),
    ("light", "green-up", "#007A00", "#D60000"),
]


def preset(page: Page, prefs: object) -> None:
    """Put the preferences in storage before any page script runs, on every load."""
    page.add_init_script(f"localStorage.setItem('{KEY}', {json.dumps(json.dumps(prefs))})")


def choose(page: Page, *labels: str) -> None:
    page.get_by_role("button", name="設定").click()
    for label in labels:
        page.locator("#prefs-panel").get_by_role("button", name=label, exact=True).click()


def rgba(hex_color: str, opacity: float) -> str:
    n = int(hex_color[1:], 16)
    return f"rgba({n >> 16},{(n >> 8) & 255},{n & 255},{opacity})"


def test_dark_is_the_default_and_keeps_the_current_palette(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    page.goto(f"{live_server.url}/#stock-2317")

    expect(page.locator("html")).to_have_attribute("data-theme", "dark")
    expect(page.locator("body")).to_have_css("background-color", DARK["bg"])
    expect(page.locator("body")).to_have_css("color", DARK["ink"])
    expect(page.locator("#price-chart svg line").first).to_have_css("stroke", DARK["grid"])
    expect(page.locator("[data-value='dark']")).to_have_attribute("aria-pressed", "true")
    page.get_by_role("tab", name="技術線圖").click()
    expect(chart(page)).to_have_attribute("data-state", "ready")
    expect(chart(page)).to_have_attribute("data-axis-color", DARK["axis"])
    expect(chart(page)).to_have_attribute("data-line-colors", DARK_LINES)


@pytest.mark.parametrize(("theme", "updown", "up", "down"), COMBOS)
def test_each_theme_and_color_order_paints_its_own_colors(
    page: Page,
    live_server: LiveServer,
    history: list[date],
    theme: str,
    updown: str,
    up: str,
    down: str,
) -> None:
    preset(page, {"theme": theme, "updown": updown})
    palette = LIGHT if theme == "light" else DARK
    page.goto(f"{live_server.url}/#stock-2317")

    expect(page.locator("html")).to_have_attribute("data-theme", theme)
    expect(page.locator("html")).to_have_attribute("data-updown", updown)
    expect(page.locator("body")).to_have_css("background-color", palette["bg"])
    expect(page.locator("#price-chart svg line").first).to_have_css("stroke", palette["grid"])
    expect(change(page)).to_have_css("color", RGB[up])
    page.get_by_role("tab", name="技術線圖").click()
    expect(chart(page)).to_have_attribute("data-state", "ready")
    expect(chart(page)).to_have_attribute("data-up-color", up)
    expect(chart(page)).to_have_attribute("data-down-color", down)
    expect(chart(page)).to_have_attribute(
        "data-volume-colors", rgba(up, 0.7) + " " + rgba(down, 0.7)
    )
    expect(chart(page)).to_have_attribute("data-axis-color", palette["axis"])


def test_switching_to_light_restyles_in_place_and_survives_a_reload(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)
    page.locator("#tech-ind summary").click()
    page.locator("#tech-ind [data-ind=EMA]").click()
    page.locator("#tech-ind summary").click()
    page.locator("#tech-kind [data-kind=area]").click()
    expect(chart(page)).to_have_attribute("data-palette-colors", DARK_EMA)
    expect(chart(page)).to_have_attribute("data-area-fill", DARK_AREA)
    expect(chart(page)).to_have_attribute("data-draw-color", "#D6B25E")
    line_at(page, (0.4, 0.3), (0.7, 0.2))
    expect(chart(page)).to_have_attribute("data-drawings", "1")
    before = {
        name: chart(page).get_attribute(name)
        for name in ("data-from", "data-to", "data-bars", "data-indicators", "data-drawings")
    }

    choose(page, "淺色")

    expect(page.locator("html")).to_have_attribute("data-theme", "light")
    expect(page.locator("body")).to_have_css("background-color", LIGHT["bg"])
    expect(page.locator("body")).to_have_css("color", LIGHT["ink"])
    expect(chart(page)).to_have_attribute("data-axis-color", LIGHT["axis"])
    expect(chart(page)).to_have_attribute("data-line-colors", LIGHT_LINES)
    expect(chart(page)).to_have_attribute("data-up-color", "#D60000")
    expect(chart(page)).to_have_attribute("data-palette-colors", LIGHT_EMA)
    expect(chart(page)).to_have_attribute("data-area-fill", LIGHT_AREA)
    expect(chart(page)).to_have_attribute("data-draw-color", "#8C6A1D")
    expect(chart(page)).to_have_attribute("data-kind", "area")
    assert {name: chart(page).get_attribute(name) for name in before} == before
    assert stored(page) == {"updown": "red-up", "theme": "light"}

    page.reload()
    expect(page.locator("html")).to_have_attribute("data-theme", "light")
    expect(page.locator("body")).to_have_css("background-color", LIGHT["bg"])
    page.get_by_role("tab", name="技術線圖").click()
    expect(chart(page)).to_have_attribute("data-axis-color", LIGHT["axis"])
    expect(chart(page)).to_have_attribute("data-drawings-shown", "1")

    choose(page, "深色")
    expect(page.locator("body")).to_have_css("background-color", DARK["bg"])
    expect(chart(page)).to_have_attribute("data-axis-color", DARK["axis"])
    expect(chart(page)).to_have_attribute("data-line-colors", DARK_LINES)


def test_the_theme_is_on_the_html_element_before_the_body_is_parsed(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    preset(page, {"theme": "light"})
    page.add_init_script(
        "new MutationObserver((records, observer) => { if (!document.body) return;"
        " observer.disconnect(); window.atBody = {"
        " theme: document.documentElement.getAttribute('data-theme'),"
        " bg: getComputedStyle(document.documentElement).backgroundColor }; })"
        ".observe(document, { childList: true, subtree: true })"
    )

    page.goto(f"{live_server.url}/#today")

    assert page.evaluate("window.atBody") == {"theme": "light", "bg": LIGHT["bg"]}


@pytest.mark.parametrize("theme", ["neon", 1, None, ["light"]])
def test_an_unknown_theme_falls_back_to_dark_and_keeps_the_color_order(
    page: Page, live_server: LiveServer, history: list[date], theme: object
) -> None:
    preset(page, {"theme": theme, "updown": "green-up"})
    page.goto(f"{live_server.url}/#stock-2317")

    expect(page.locator("html")).to_have_attribute("data-theme", "dark")
    expect(page.locator("html")).to_have_attribute("data-updown", "green-up")
    expect(page.locator("body")).to_have_css("background-color", DARK["bg"])

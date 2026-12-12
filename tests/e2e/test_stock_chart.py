from datetime import date, timedelta
from typing import Any

import pytest
from playwright.sync_api import FloatRect, Locator, Page, Route, expect
from pytest_django.live_server_helper import LiveServer

from tests.api.conftest import add_bars, add_stock
from tests.e2e.conftest import Seed

pytestmark = pytest.mark.e2e

TOTAL = 1250
PAGE = 1000
SPLIT = 600


@pytest.fixture
def history(seeded: Seed) -> list[date]:
    """1,250 weekday bars of a second stock, halved by a factor before bar 600."""
    days: list[date] = []
    day = seeded.last_session
    while len(days) < TOTAL:
        if day.weekday() < 5:
            days.append(day)
        day -= timedelta(days=1)
    days.reverse()
    add_stock(stock_id="2317", name="鴻海", industry="其他電子業")
    closes = [50.0 + n % 40 for n in range(TOTAL)]
    add_bars("2317", days, closes, factors=[0.5 if n < SPLIT else 1.0 for n in range(TOTAL)])
    return days


def chart(page: Page) -> Locator:
    return page.locator("#tech-chart")


def chart_box(page: Page) -> FloatRect:
    """The chart's box after scrolling it into view, so the mouse can reach it."""
    chart(page).scroll_into_view_if_needed()
    box = chart(page).bounding_box()
    assert box is not None
    return box


def open_tech(page: Page, live_server: LiveServer, code: str = "2317") -> None:
    page.goto(f"{live_server.url}/#stock-{code}")
    page.get_by_role("tab", name="技術線圖").click()
    expect(chart(page)).to_have_attribute("data-state", "ready")


def grouped(days: list[date], key: Any, more: bool) -> list[date]:
    """First day of each period, without the oldest one while older bars are still unloaded."""
    firsts: list[date] = []
    for day in days:
        if not firsts or key(firsts[-1]) != key(day):
            firsts.append(day)
    return firsts[1:] if more else firsts


def week(day: date) -> date:
    return day - timedelta(days=day.weekday())


def month(day: date) -> tuple[int, int]:
    return day.year, day.month


def row(
    day: str, prices: tuple[float | None, ...], volume: int, turnover: int, factor: float
) -> dict[str, Any]:
    keys = ("open", "high", "low", "close")
    return {
        "date": day,
        **dict(zip(keys, prices, strict=True)),
        "volume": volume,
        "turnover": turnover,
        "adj_factor": factor,
    }


def drag_right(page: Page, distance: int = 600) -> None:
    box = chart_box(page)
    x, y = box["x"] + box["width"] / 3, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + distance, y, steps=6)
    page.mouse.up()


def test_the_stock_page_opens_on_the_forecast_chart_and_remembers_the_tab(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    page.goto(f"{live_server.url}/#stock-2317")
    expect(page.locator("#price-chart")).to_be_visible()
    expect(page.locator("#tech-pane")).to_be_hidden()
    expect(page.get_by_role("tab", name="預測圖")).to_have_attribute("aria-selected", "true")

    page.get_by_role("tab", name="技術線圖").click()

    expect(chart(page)).to_have_attribute("data-state", "ready")
    expect(page.locator("#price-chart")).to_be_hidden()
    expect(chart(page)).to_have_attribute("data-bars", str(PAGE))
    expect(chart(page)).to_have_attribute("data-period", "day")
    expect(chart(page)).to_have_attribute("data-basis", "raw")
    expect(chart(page)).to_have_attribute("data-first", history[-PAGE].isoformat())
    expect(page.locator("#tech-info")).to_contain_text(history[-1].isoformat())

    page.reload()

    expect(page.get_by_role("tab", name="技術線圖")).to_have_attribute("aria-selected", "true")
    expect(chart(page)).to_have_attribute("data-state", "ready")
    page.get_by_role("tab", name="預測圖").click()
    expect(page.locator("#price-chart")).to_be_visible()
    expect(page.locator("#tech-pane")).to_be_hidden()


def test_dragging_to_the_left_edge_loads_older_bars_down_to_the_first(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)
    first = history[0].isoformat()

    for _ in range(60):
        if chart(page).get_attribute("data-first") == first:
            break
        drag_right(page)

    expect(chart(page)).to_have_attribute("data-first", first)
    expect(chart(page)).to_have_attribute("data-bars", str(TOTAL))
    expect(page.locator("#tech-status")).to_be_hidden()


def test_week_and_month_bars_cover_every_loaded_day(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)

    page.locator("#tech-period [data-period=month]").click()

    months = grouped(history, month, more=False)
    expect(chart(page)).to_have_attribute("data-period", "month")
    expect(chart(page)).to_have_attribute("data-first", history[0].isoformat())
    expect(chart(page)).to_have_attribute("data-bars", str(len(months)))

    page.locator("#tech-period [data-period=week]").click()

    weeks = grouped(history, week, more=False)
    expect(chart(page)).to_have_attribute("data-period", "week")
    expect(chart(page)).to_have_attribute("data-bars", str(len(weeks)))
    expect(chart(page)).to_have_attribute("data-to", history[-1].isoformat())

    page.locator("#tech-period [data-period=day]").click()

    expect(chart(page)).to_have_attribute("data-bars", str(TOTAL))


def test_the_page_builds_adjusted_week_bars_from_raw_days(
    page: Page, live_server: LiveServer, seeded: Seed
) -> None:
    page.goto(f"{live_server.url}/#stock-2330")
    rows = [
        row("2026-11-02", (9, 12, 8, 10), 2000, 20000, 0.5),
        row("2026-11-03", (None, None, None, 11), 1500, 16500, 0.5),
        row("2026-11-09", (6, 7, 5, 6), 1000, 6000, 1.0),
    ]

    bars = page.evaluate(
        "rows => TwpChart.series(rows, {basis: 'adjusted', anchor: 1, period: 'week', more: false})"
        ".map(b => [b.date, b.last, b.open, b.high, b.low, b.close, b.volume, b.turnover])",
        rows,
    )
    raw = page.evaluate(
        "rows => TwpChart.series(rows, {basis: 'raw', anchor: 1.0, period: 'day', more: true})"
        ".map(b => [b.date, b.open, b.high, b.low, b.close])",
        rows,
    )
    partial = page.evaluate(
        "rows => TwpChart.series(rows, {basis: 'raw', anchor: 1, period: 'week', more: true})"
        ".map(b => b.date)",
        rows,
    )

    assert bars == [
        ["2026-11-02", "2026-11-03", 4.5, 6, 4, 5.5, 3.5, 36500],
        ["2026-11-09", "2026-11-09", 6, 7, 5, 6, 1, 6000],
    ]
    assert raw[1] == ["2026-11-03", 11, 11, 11, 11]
    assert partial == ["2026-11-09"]


def test_the_change_is_measured_from_the_close_carried_across_an_ex_date(
    page: Page, live_server: LiveServer, seeded: Seed
) -> None:
    page.goto(f"{live_server.url}/#stock-2330")
    rows = [
        row("2026-11-02", (88, 90, 87, 89), 1000, 89000, 0.5),
        row("2026-11-03", (49, 51, 48, 50), 1000, 50000, 1.0),
    ]
    script = (
        "([rows, basis]) => { const b = TwpChart.series(rows, "
        "{basis: basis, anchor: 1, period: 'day', more: false}); "
        "return TwpChart.infoHtml(b[1], b[0], 'day', basis); }"
    )

    raw = page.evaluate(script, [rows, "raw"])
    adjusted = page.evaluate(script, [rows, "adjusted"])

    assert "+5.50（+12.36%）" in raw
    assert "+5.50（+12.36%）" in adjusted


def test_the_adjusted_basis_names_its_anchor_day(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)
    expect(page.locator("#tech-basis-note")).to_contain_text("原始成交價")
    first = TOTAL - PAGE
    raw_close = 50 + first % 40
    assert first < SPLIT
    expect(chart(page)).to_have_attribute("data-first-close", str(raw_close))

    page.locator("#tech-basis [data-basis=adjusted]").click()

    expect(chart(page)).to_have_attribute("data-basis", "adjusted")
    expect(chart(page)).to_have_attribute("data-first-close", str(raw_close // 2))
    expect(chart(page)).to_have_attribute("data-bars", str(PAGE))
    anchor = f"以 {history[-1].isoformat()} 的還原因子"
    expect(page.locator("#tech-basis-note")).to_contain_text(anchor)
    expect(page.locator("#tech-basis [data-basis=adjusted]")).to_have_attribute(
        "aria-pressed", "true"
    )


def test_range_buttons_frame_the_latest_bars_and_all_loads_everything(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)
    last = history[-1].isoformat()

    page.locator("#tech-range [data-range='3m']").click()

    expect(chart(page)).to_have_attribute("data-range", "3m")
    expect(chart(page)).to_have_attribute("data-to", last)
    start = page.evaluate(f"TwpChart.rangeStart('3m', '{last}', null)")
    index = next(n for n, day in enumerate(history) if day.isoformat() >= start)
    shown = chart(page).get_attribute("data-from")
    assert shown in {day.isoformat() for day in history[index - 2 : index + 3]}

    page.locator("#tech-period [data-period=month]").click()
    page.locator("#tech-range [data-range='3m']").click()

    expect(chart(page)).to_have_attribute("data-period", "day")
    expect(chart(page)).to_have_attribute("data-to", last)

    page.locator("#tech-range [data-range='all']").click()

    expect(chart(page)).to_have_attribute("data-range", "all")
    expect(chart(page)).to_have_attribute("data-first", history[0].isoformat())
    expect(chart(page)).to_have_attribute("data-from", history[0].isoformat())
    expect(chart(page)).to_have_attribute("data-to", last)
    assert chart(page).get_attribute("data-period") in {"week", "month"}

    drag_right(page, 300)
    expect(chart(page)).not_to_have_attribute("data-to", last)
    page.locator("#tech-latest").click()

    expect(chart(page)).to_have_attribute("data-to", last)


def test_chart_types_and_the_log_scale_switch(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)

    drawn = {
        "hollow": "candle_up_stroke",
        "ohlc": "ohlc",
        "line": "area",
        "area": "area",
        "candle": "candle_solid",
    }
    for kind, candle in drawn.items():
        page.locator(f"#tech-kind [data-kind={kind}]").click()
        expect(chart(page)).to_have_attribute("data-kind", kind)
        expect(chart(page)).to_have_attribute("data-candle", candle)
        expect(page.locator(f"#tech-kind [data-kind={kind}]")).to_have_attribute(
            "aria-pressed", "true"
        )
    page.locator("#tech-log").click()

    expect(chart(page)).to_have_attribute("data-log", "true")
    expect(chart(page)).to_have_attribute("data-axis", "logarithm")
    expect(chart(page)).to_have_attribute("data-bars", str(PAGE))
    page.locator("#tech-log").click()
    expect(chart(page)).to_have_attribute("data-axis", "normal")


def test_a_failed_load_shows_an_error_and_leaves_the_forecast_chart_alone(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    page.route("**/api/stocks/2317/bars*", lambda route: route.fulfill(status=500, body="down"))
    page.goto(f"{live_server.url}/#stock-2317")

    page.get_by_role("tab", name="技術線圖").click()

    expect(chart(page)).to_have_attribute("data-state", "error")
    expect(page.locator("#tech-status")).to_contain_text("K 棒載入失敗")
    page.get_by_role("tab", name="預測圖").click()
    expect(page.locator("#price-chart")).to_be_visible()


def test_a_retry_after_a_failed_load_draws_the_bars(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    failing = {"on": True}

    def flaky(route: Route) -> None:
        if failing["on"]:
            route.fulfill(status=500, body="down")
        else:
            route.continue_()

    page.route("**/api/stocks/2317/bars*", flaky)
    page.goto(f"{live_server.url}/#stock-2317")
    page.get_by_role("tab", name="技術線圖").click()
    expect(chart(page)).to_have_attribute("data-state", "error")

    failing["on"] = False
    page.locator("#tech-range [data-range='1y']").click()

    expect(chart(page)).to_have_attribute("data-state", "ready")
    expect(chart(page)).to_have_attribute("data-bars", str(PAGE))


def test_another_stock_gets_its_own_chart(
    page: Page, live_server: LiveServer, history: list[date], seeded: Seed
) -> None:
    open_tech(page, live_server)

    page.goto(f"{live_server.url}/#stock-2330")

    expect(page.locator("#stock-name")).to_have_text("台積電")
    expect(chart(page)).to_have_attribute("data-state", "ready")
    expect(chart(page)).to_have_attribute("data-bars", str(len(seeded.sessions) - 1))
    expect(chart(page)).to_have_attribute("data-first", seeded.sessions[0].isoformat())


def test_the_info_row_follows_the_crosshair_and_returns_to_the_latest_bar(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)
    day = page.locator("#tech-info .tech-day")
    expect(day).to_have_text(history[-1].isoformat())
    box = chart_box(page)

    page.mouse.move(box["x"] + box["width"] / 3, box["y"] + box["height"] / 2)

    expect(day).not_to_have_text(history[-1].isoformat())
    assert day.inner_text() in {d.isoformat() for d in history}
    page.mouse.move(box["x"] + box["width"] / 3, box["y"] - 40)
    expect(day).to_have_text(history[-1].isoformat())


def test_range_starts_clamp_to_the_end_of_a_shorter_month(
    page: Page, live_server: LiveServer, seeded: Seed
) -> None:
    page.goto(f"{live_server.url}/#stock-2330")
    cases = {
        ("1m", "2026-03-31"): "2026-03-01",
        ("1m", "2026-10-31"): "2026-10-01",
        ("3m", "2026-11-30"): "2026-08-31",
        ("6m", "2026-08-31"): "2026-03-01",
        ("1y", "2028-02-29"): "2027-03-01",
        ("5y", "2026-12-11"): "2021-12-12",
        ("ytd", "2026-12-11"): "2026-01-01",
    }

    starts = {
        key: page.evaluate("([r, last]) => TwpChart.rangeStart(r, last, null)", list(key))
        for key in cases
    }

    assert starts == cases


def test_switching_period_while_a_range_loads_never_repeats_bars(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    held: list[Route] = []
    released = {"on": False}

    def hold(route: Route) -> None:
        if released["on"] or "before=" not in route.request.url:
            route.continue_()
        else:
            held.append(route)

    page.route("**/api/stocks/2317/bars*", hold)
    open_tech(page, live_server)
    page.locator("#tech-range [data-range='all']").click()
    for _ in range(100):
        if held:
            break
        page.wait_for_timeout(20)
    assert len(held) == 1

    page.locator("#tech-period [data-period=week]").click()
    expect(chart(page)).to_have_attribute("data-period", "week")
    released["on"] = True
    held.pop().continue_()
    for _ in range(40):
        if chart(page).get_attribute("data-first") == history[0].isoformat():
            break
        drag_right(page)

    weeks = grouped(history, week, more=False)
    expect(chart(page)).to_have_attribute("data-first", history[0].isoformat())
    expect(chart(page)).to_have_attribute("data-bars", str(len(weeks)))
    page.locator("#tech-period [data-period=day]").click()
    expect(chart(page)).to_have_attribute("data-bars", str(TOTAL))


def test_a_page_with_a_newer_factor_reloads_the_chart_from_the_latest_bars(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    fresh: list[str] = []
    changed = {"done": False}

    def newer(route: Route) -> None:
        if "before=" not in route.request.url:
            fresh.append(route.request.url)
            route.continue_()
            return
        response = route.fetch()
        body = response.json()
        if not changed["done"]:
            changed["done"] = True
            body["meta"]["anchor_factor"] = 2.0
        route.fulfill(response=response, json=body)

    page.route("**/api/stocks/2317/bars*", newer)
    open_tech(page, live_server)

    for _ in range(60):
        if changed["done"] and len(fresh) == 2:
            break
        drag_right(page)

    assert len(fresh) == 2
    expect(chart(page)).to_have_attribute("data-state", "ready")
    bars = int(chart(page).get_attribute("data-bars") or 0)
    assert bars in (PAGE, TOTAL)
    expect(chart(page)).to_have_attribute("data-first", history[-bars].isoformat())


def test_a_load_under_a_still_pointer_keeps_the_hovered_bar(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    held: list[Route] = []
    released = {"on": False}

    def hold(route: Route) -> None:
        if released["on"] or "before=" not in route.request.url:
            route.continue_()
        else:
            held.append(route)

    page.route("**/api/stocks/2317/bars*", hold)
    open_tech(page, live_server)
    for _ in range(60):
        if held:
            break
        drag_right(page)
    assert len(held) == 1
    day = page.locator("#tech-info .tech-day")
    before = day.inner_text()
    assert before in {d.isoformat() for d in history}

    released["on"] = True
    held.pop().continue_()

    expect(chart(page)).to_have_attribute("data-bars", str(TOTAL))
    page.wait_for_timeout(100)
    expect(day).to_have_text(before)

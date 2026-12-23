import json
from datetime import date, timedelta
from itertools import pairwise
from typing import Any

import pytest
from django.utils import timezone
from playwright.sync_api import Page, Route, expect
from pytest_django.live_server_helper import LiveServer

from apps.market.models import DailyPrice, TradingCalendar
from tests.api.conftest import add_bars, add_stock
from tests.e2e.conftest import Seed
from tests.e2e.test_holding_page import after
from tests.e2e.test_light_theme import COMBOS, preset
from tests.e2e.test_stock_chart import chart, chart_box, drag_right
from tests.technical_rows import add_lists, add_model, add_signal, add_trade, keep

pytestmark = pytest.mark.e2e

CODE = "2395"
EX_FACTOR = 0.95
CAPTURE = """() => {
  const init = klinecharts.init;
  const lib = Object.assign({}, klinecharts, {init: (...a) => (window.__chart = init(...a))});
  Object.defineProperty(window, 'klinecharts', {value: lib, configurable: true});
}"""
DRAWN = """() => {
  const chart = window.__chart;
  const overlay = chart.getOverlays({groupId: 'twp-plan'})[0];
  const size = chart.getSize('candle_pane', 'main');
  const at = p => chart.convertToPixel([p], {paneId: 'candle_pane'})[0];
  return TwpPlan.figures(overlay.extendData, {
    width: size.width, height: size.height, half: chart.getBarSpace().bar / 2,
    measure: klinecharts.utils.calcTextWidth,
    x: i => at({dataIndex: i, value: 1}).x, y: v => at({dataIndex: 0, value: v}).y});
}"""
PAINTED = """async color => {
  const chart = window.__chart;
  const frame = () => new Promise(requestAnimationFrame);
  await frame();
  await frame();
  const url = chart.getConvertPictureUrl(true, 'png', '#808080');
  const line = (DRAWN)().find(f => f.type === 'line' && f.styles.color === color);
  const bar = chart.getDataList().findIndex(b => b.date === chart.__mark);
  const at = chart.convertToPixel([{dataIndex: bar, value: 88}], {paneId: 'candle_pane'})[0];
  const width = chart.getSize().width;
  const points = line.attrs.coordinates;
  const end = points[points.length - 1];
  const image = new Image();
  image.src = url;
  await image.decode();
  const canvas = document.createElement('canvas');
  canvas.width = image.width; canvas.height = image.height;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(image, 0, 0);
  const scale = image.width / width;
  const from = Math.max(0, end.x - 400);
  const data = ctx.getImageData(from * scale, (end.y - 2) * scale,
    Math.max(1, Math.round((end.x - from) * scale)), 4 * scale).data;
  const want = [1, 3, 5].map(n => parseInt(color.slice(n, n + 2), 16));
  let hits = 0;
  for (let i = 0; i < data.length; i += 4) {
    if (want.every((c, n) => Math.abs(c - data[i + n]) < 40)) hits += 1;
  }
  return {start: [points[0].x, points[0].y], at: [at.x, at.y], hits: hits};
}""".replace("DRAWN", DRAWN)


@pytest.fixture
def paid(seeded: Seed) -> tuple[date, ...]:
    """70 bars closing at 100, whose dividend takes five percent on the third day from the end."""
    add_stock(stock_id=CODE, name="研華", industry="電腦及週邊設備業")
    days = seeded.sessions
    closes = [100.0] * (len(days) - 3) + [95.0] * 3
    add_bars(CODE, days, closes, factors=[EX_FACTOR] * (len(days) - 3) + [1.0] * 3)
    return days


def signal_of(days: tuple[date, ...], listed: bool = True) -> dict[str, Any]:
    """Raw 100, 88, 124, 90 and 110 on the day before the dividend, shown as of the last day."""
    return {
        "listed": listed,
        "base_date": days[-4].isoformat(),
        "base_factor": EX_FACTOR,
        "latest_factor": 1.0,
        "entry_ref": 95.0,
        "stop": 83.6,
        "stop_pct": -0.12,
        "target_ref": 117.8,
        "target_pct": 0.24,
        "support": 85.5,
        "support_date": days[-30].isoformat(),
        "resistance": 104.5,
        "resistance_date": days[-20].isoformat(),
    }


def position_of(days: tuple[date, ...]) -> dict[str, Any]:
    """Bought at a raw 99 three days before the dividend with its stop at 87 and target at 123."""
    return {
        "base_date": days[-6].isoformat(),
        "base_factor": EX_FACTOR,
        "latest_factor": 1.0,
        "signal_date": days[-7].isoformat(),
        "entry_date": days[-6].isoformat(),
        "entry_price": 94.05,
        "stop": 82.65,
        "target_ref": 116.85,
    }


def answer(days: tuple[date, ...], **given: Any) -> dict[str, Any]:
    empty = {"state": "ok", "in_pool": True, "signal": None, "position": None, "trades": []}
    return {**empty, "signal_date": days[-4].isoformat(), **given}


def serve(page: Page, data: dict[str, Any], code: str = CODE) -> None:
    body = json.dumps({"success": True, "data": data, "error": None, "meta": {}})
    page.route(
        f"**/api/stocks/{code}/technical",
        lambda route: route.fulfill(content_type="application/json", body=body),
    )


def open_plan(page: Page, live_server: LiveServer, code: str = CODE) -> None:
    """The technical chart with the chart object kept on the window, so tests can read it."""
    page.goto(f"{live_server.url}/#stock-{code}")
    expect(page.locator("#price-chart")).to_be_visible()
    page.evaluate(CAPTURE)
    page.get_by_role("tab", name="技術線圖").click()
    expect(chart(page)).to_have_attribute("data-state", "ready")


def steps(page: Page) -> dict[str, dict[str, float]]:
    """Each line's days and prices, one for every stretch between two dividends."""
    text = chart(page).get_attribute("data-plan-steps") or ""
    lines = (part.split(":") for part in text.split(" ") if part)
    return {
        key: {day: float(value) for day, value in (step.split("=") for step in rest.split(","))}
        for key, rest in lines
    }


def labels(page: Page) -> list[str]:
    found = page.evaluate(DRAWN)
    return [figure["attrs"]["text"] for figure in found if figure["type"] == "text"]


def test_a_listed_stock_steps_over_the_dividend_on_raw_bars_and_stays_flat_on_adjusted(
    page: Page, live_server: LiveServer, paid: tuple[date, ...]
) -> None:
    serve(page, answer(paid, signal=signal_of(paid)))
    open_plan(page, live_server)
    before, after = paid[-4].isoformat(), paid[-3].isoformat()
    support, resistance = paid[-30].isoformat(), paid[-20].isoformat()

    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")
    expect(chart(page)).to_have_attribute("data-plan-mark", before)
    assert steps(page) == {
        "entry": {before: 100.0, after: 95.0},
        "stop": {before: 88.0, after: 83.6},
        "target": {before: 124.0, after: 117.8},
        "support": {support: 90.0, after: 85.5},
        "resistance": {resistance: 110.0, after: 104.5},
    }

    page.locator("#tech-basis [data-basis=adjusted]").click()
    expect(chart(page)).to_have_attribute("data-basis", "adjusted")

    assert steps(page) == {
        "entry": {before: 95.0},
        "stop": {before: 83.6},
        "target": {before: 117.8},
        "support": {support: 85.5},
        "resistance": {resistance: 104.5},
    }
    assert labels(page) == [
        "停利參考 117.80（+24.0%）",
        "壓力 104.50",
        "進場 95.00",
        "支撐 85.50",
        "停損 83.60（−12.0%）",
        "訊號日",
    ]


def test_a_held_stock_uses_its_entry_day_and_todays_levels(
    page: Page, live_server: LiveServer, paid: tuple[date, ...]
) -> None:
    serve(page, answer(paid, signal=signal_of(paid), position=position_of(paid)))
    open_plan(page, live_server)
    entered, after = paid[-6].isoformat(), paid[-3].isoformat()

    expect(chart(page)).to_have_attribute("data-plan-kind", "held")
    expect(chart(page)).to_have_attribute("data-plan-mark", paid[-7].isoformat())
    found = steps(page)
    assert found["entry"] == {entered: 99.0, after: 94.05}
    assert found["stop"] == {entered: 87.0, after: 82.65}
    assert found["target"] == {entered: 123.0, after: 116.85}
    assert found["support"][after] == 85.5
    expect(page.locator("#tech-plan-note")).to_contain_text(
        f"持有中（折扣加滑價那本帳），{entered}"
    )
    assert labels(page) == [
        "停利參考 116.85（+24.2%）",
        "壓力 104.50",
        "進場 94.05",
        "支撐 85.50",
        "停損 82.65（−12.1%）",
        "訊號日",
    ]


def test_a_pool_stock_off_the_list_only_gets_its_levels(
    page: Page, live_server: LiveServer, paid: tuple[date, ...]
) -> None:
    signal = {**signal_of(paid, listed=False), "resistance": None, "resistance_date": None}
    serve(page, answer(paid, signal=signal))
    open_plan(page, live_server)

    expect(chart(page)).to_have_attribute("data-plan-kind", "levels")
    expect(chart(page)).to_have_attribute("data-plan-mark", "")
    assert list(steps(page)) == ["support"]
    expect(page.locator("#tech-plan-note")).to_contain_text(
        "折扣加滑價那本帳也沒有持有，只畫支撐與壓力"
    )


def test_a_listed_stock_without_an_atr_keeps_its_entry_line(
    page: Page, live_server: LiveServer, paid: tuple[date, ...]
) -> None:
    empty = dict.fromkeys(("stop", "stop_pct", "target_ref", "target_pct"))
    serve(page, answer(paid, signal={**signal_of(paid), **empty}))
    open_plan(page, live_server)

    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")
    assert list(steps(page)) == ["entry", "support", "resistance"]


@pytest.mark.parametrize("case", ["none", "exited", "not_started", "failed", "html"])
def test_the_chart_stands_without_a_plan(
    page: Page, live_server: LiveServer, paid: tuple[date, ...], case: str
) -> None:
    exited = [{"exit_date": paid[-2].isoformat(), "exit_reason": "check"}]
    answers = {
        "none": answer(paid, in_pool=False),
        "exited": answer(paid, in_pool=False, trades=exited),
        "not_started": answer(paid, state="not_started", signal_date=None),
    }
    words = {
        "none": "目前沒有進出場標示。",
        "exited": f"最近一筆在 {paid[-2].isoformat()} 已出場。",
        "not_started": "目前沒有進出場標示。",
        "failed": "進出場標示載入失敗：",
        "html": "進出場標示載入失敗：",
    }
    if case in answers:
        serve(page, answers[case])
    else:
        status = 500 if case == "failed" else 200
        page.route(
            "**/technical", lambda route: route.fulfill(status=status, body="<html>down</html>")
        )
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    open_plan(page, live_server)

    expect(page.locator("#tech-plan-note")).to_contain_text(words[case])
    expect(chart(page)).to_have_attribute("data-bars", str(len(paid)))
    expect(chart(page)).to_have_attribute("data-plan-steps", "")
    page.locator("#tech-basis [data-basis=adjusted]").click()
    page.locator("#tech-range [data-range='1m']").click()
    expect(chart(page)).to_have_attribute("data-range", "1m")
    expect(chart(page)).to_have_attribute("data-state", "ready")
    assert errors == []


def test_an_old_list_names_its_day(
    page: Page, live_server: LiveServer, paid: tuple[date, ...]
) -> None:
    serve(page, answer(paid, state="failed", signal=signal_of(paid)))
    open_plan(page, live_server)

    note = page.locator("#tech-plan-note")
    expect(note).to_contain_text(f"清單這次沒有產生，這是 {paid[-4].isoformat()} 那一份。")
    expect(note).to_contain_text("不會自動賣")


def test_prices_on_another_factor_are_not_drawn(
    page: Page, live_server: LiveServer, paid: tuple[date, ...]
) -> None:
    serve(page, answer(paid, signal={**signal_of(paid), "base_factor": 0.9}))
    open_plan(page, live_server)

    expect(page.locator("#tech-plan-note")).to_contain_text("和圖上的 K 棒對不上")
    expect(chart(page)).to_have_attribute("data-plan-steps", "")


def test_the_plan_hides_on_week_bars_and_when_switched_off(
    page: Page, live_server: LiveServer, paid: tuple[date, ...]
) -> None:
    monday = max(day for day in paid[:-3] if day.weekday() == 0).isoformat()
    signal = {**signal_of(paid), "base_date": monday}
    serve(page, answer(paid, signal=signal, signal_date=monday))
    open_plan(page, live_server)
    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")

    page.locator("#tech-period [data-period=week]").click()
    expect(chart(page)).to_have_attribute("data-plan-kind", "")
    expect(page.locator("#tech-plan-note")).to_have_text("進出場標示只在日 K 顯示。")
    page.locator("#tech-period [data-period=day]").click()
    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")

    page.locator("[data-plan=show]").uncheck()
    expect(chart(page)).to_have_attribute("data-plan-kind", "")
    expect(page.locator("#tech-plan-note")).to_be_hidden()
    assert page.evaluate("__chart.getOffsetRightDistance()") == 16
    page.locator("[data-plan=show]").check()
    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")


def test_a_failed_load_is_tried_again_when_switched_back_on(
    page: Page, live_server: LiveServer, paid: tuple[date, ...]
) -> None:
    down = [True]
    body = json.dumps({"success": True, "data": answer(paid, signal=signal_of(paid)), "meta": {}})

    def flaky(route: Route) -> None:
        if down[0]:
            route.fulfill(status=500, body="down")
        else:
            route.fulfill(content_type="application/json", body=body)

    page.route("**/technical", flaky)
    open_plan(page, live_server)
    expect(page.locator("#tech-plan-note")).to_contain_text("載入失敗")

    down[0] = False
    page.locator("[data-plan=show]").uncheck()
    page.locator("[data-plan=show]").check()

    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")


def assert_painted(page: Page, color: str) -> None:
    """The stop starts on the signal bar at its raw 88 and its pixels are on the picture."""
    mark = chart(page).get_attribute("data-plan-mark")
    page.evaluate("mark => { window.__chart.__mark = mark; }", mark)
    found = page.evaluate(PAINTED, color)
    assert found["start"] == pytest.approx(found["at"], abs=1)
    assert found["hits"] > 10


def test_the_lines_stay_on_their_bars_after_dragging_and_zooming(
    page: Page, live_server: LiveServer, paid: tuple[date, ...]
) -> None:
    serve(page, answer(paid, signal=signal_of(paid)))
    open_plan(page, live_server)
    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")
    assert_painted(page, "#00D000")
    space = page.evaluate("__chart.getBarSpace().bar")

    drag_right(page, 60)
    assert_painted(page, "#00D000")
    box = chart_box(page)
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + 200)
    page.mouse.wheel(0, -300)
    page.wait_for_function("space => __chart.getBarSpace().bar !== space", arg=space)
    assert_painted(page, "#00D000")


@pytest.mark.parametrize(("theme", "updown", "up", "down"), COMBOS)
def test_the_zones_follow_the_theme_and_the_color_order(
    page: Page,
    live_server: LiveServer,
    paid: tuple[date, ...],
    theme: str,
    updown: str,
    up: str,
    down: str,
) -> None:
    preset(page, {"theme": theme, "updown": updown})
    serve(page, answer(paid, signal=signal_of(paid)))
    open_plan(page, live_server)
    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")

    assert_painted(page, down)
    texts = [f for f in page.evaluate(DRAWN) if f["type"] == "text"]
    colors = {f["attrs"]["text"].split(" ")[0]: f["styles"]["color"] for f in texts}
    assert (colors["停利參考"], colors["停損"]) == (up, down)


def test_the_zones_run_from_the_entry_to_the_stop_and_the_target(
    page: Page, live_server: LiveServer, paid: tuple[date, ...]
) -> None:
    serve(page, answer(paid, signal=signal_of(paid)))
    open_plan(page, live_server)
    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")

    drawn = page.evaluate(DRAWN)
    zones = [f["attrs"] | {"color": f["styles"]["color"]} for f in drawn if f["type"] == "rect"]
    lines = {f["styles"]["color"]: f["attrs"]["coordinates"] for f in drawn if f["type"] == "line"}
    entry = lines[page.evaluate("TwpChartTheme.color('model')")]

    assert len(zones) == 4
    for token, zone_pair in (("down", zones[:2]), ("up", zones[2:])):
        edge = lines[page.evaluate(f"TwpChartTheme.color('{token}')")]
        for n, zone in enumerate(zone_pair):
            left, right = edge[2 * n], edge[2 * n + 1]
            assert zone["color"] == page.evaluate(f"TwpChartTheme.alpha('{token}', 0.1)")
            assert zone["x"] == pytest.approx(left["x"])
            assert zone["x"] + zone["width"] == pytest.approx(right["x"])
            ends = sorted((left["y"], entry[2 * n]["y"]))
            assert [zone["y"], zone["y"] + zone["height"]] == pytest.approx(ends)
            assert zone["height"] > 5


def assert_labels_beside_the_bars(page: Page) -> None:
    """The room right of the last bar holds the widest label and hardly more."""
    room = page.evaluate("__chart.getOffsetRightDistance()")
    texts = [f["attrs"]["text"] for f in page.evaluate(DRAWN) if f["type"] == "text"]
    widest = page.evaluate(
        "texts => Math.max(...texts.map(t => klinecharts.utils.calcTextWidth(t, 12)))", texts
    )
    assert widest + 8 <= room <= widest + 12


@pytest.mark.parametrize(("width", "price"), [(390, 95.0), (1280, 95.0), (1280, 1460.0)])
def test_the_room_fits_the_labels(
    page: Page, live_server: LiveServer, paid: tuple[date, ...], width: int, price: float
) -> None:
    page.set_viewport_size({"width": width, "height": 844})
    signal = {**signal_of(paid), "target_ref": price * 1.24, "stop": price * 0.88}
    serve(page, answer(paid, signal={**signal, "entry_ref": price}))
    open_plan(page, live_server)

    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")
    assert_labels_beside_the_bars(page)


def test_turning_a_phone_makes_room_for_the_longer_labels(
    page: Page, live_server: LiveServer, paid: tuple[date, ...]
) -> None:
    page.set_viewport_size({"width": 390, "height": 844})
    serve(page, answer(paid, signal=signal_of(paid)))
    open_plan(page, live_server)
    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")
    narrow = page.evaluate("__chart.getOffsetRightDistance()")

    page.set_viewport_size({"width": 844, "height": 390})

    page.wait_for_function("room => __chart.getOffsetRightDistance() > room", arg=narrow)
    assert_labels_beside_the_bars(page)


@pytest.fixture
def long_history(paid: tuple[date, ...]) -> tuple[date, ...]:
    """A stock with 260 weekday bars, enough to fill a phone at one pixel a bar."""
    return weekday_bars(paid[-1], 364)


def weekday_bars(last: date, span: int) -> tuple[date, ...]:
    """Bars at 100 on every weekday of the span, all open in the calendar."""
    days = sorted(last - timedelta(days=n) for n in range(span))
    days = [day for day in days if day.weekday() < 5]
    known = set(TradingCalendar.objects.values_list("date", flat=True))
    TradingCalendar.objects.bulk_create(
        TradingCalendar(date=day, is_trading_day=True) for day in days if day not in known
    )
    add_stock(LONG)
    add_bars(LONG, days, [100.0] * len(days))
    return tuple(days)


LONG = "9906"


@pytest.mark.parametrize("listed", [True, False])
def test_a_year_on_a_phone_stays_on_day_bars_with_its_plan(
    page: Page, live_server: LiveServer, long_history: tuple[date, ...], listed: bool
) -> None:
    days = long_history
    page.set_viewport_size({"width": 390, "height": 844})
    signal = {**signal_of(days, listed), "base_factor": 1.0}
    serve(page, answer(days, signal=signal), LONG)
    open_plan(page, live_server, LONG)
    expect(chart(page)).to_have_attribute("data-plan-kind", "listed" if listed else "levels")

    page.locator("#tech-range [data-range='1y']").click()

    expect(chart(page)).to_have_attribute("data-range", "1y")
    expect(chart(page)).to_have_attribute("data-period", "day")
    expect(chart(page)).to_have_attribute("data-plan-kind", "listed" if listed else "levels")
    start = page.evaluate(f"TwpChart.rangeStart('1y', '{days[-1].isoformat()}', null)")
    index = next(n for n, day in enumerate(days) if day.isoformat() >= start)
    shown = date.fromisoformat(chart(page).get_attribute("data-shown-from") or "")
    assert abs(days.index(shown) - index) <= 2


def boxes(page: Page) -> dict[str, tuple[float, float, float, float]]:
    """Left, right, top and bottom of each text as the chart paints it."""
    texts = [f for f in page.evaluate(DRAWN) if f["type"] == "text"]
    found = {}
    for attrs in (f["attrs"] for f in texts):
        wide = 6 + page.evaluate("t => klinecharts.utils.calcTextWidth(t, 12)", attrs["text"])
        left = attrs["x"] - (wide if attrs["align"] == "right" else wide / 2)
        found[attrs["text"]] = (left, left + wide, attrs["y"] - 7, attrs["y"] + 7)
    return found


@pytest.mark.parametrize("resistance", [103.0, 104.5, 106.0, 108.0])
def test_the_signal_day_never_covers_a_price_on_a_phone_year(
    page: Page, live_server: LiveServer, long_history: tuple[date, ...], resistance: float
) -> None:
    days = long_history
    page.set_viewport_size({"width": 390, "height": 844})
    signal = {**signal_of(days), "base_factor": 1.0, "resistance": resistance}
    serve(page, answer(days, signal=signal), LONG)
    open_plan(page, live_server, LONG)
    page.locator("#tech-range [data-range='1y']").click()
    expect(chart(page)).to_have_attribute("data-range", "1y")
    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")

    found = boxes(page)
    left, right, top, bottom = found.pop("訊號日")

    assert len(found) == 5
    beside = [box for box in found.values() if box[0] < right and left < box[1]]
    assert beside
    assert all(box[3] <= top or bottom <= box[2] for box in beside)


@pytest.mark.parametrize(
    ("heights", "at", "expected"),
    [
        ([200, 300, 60, 260, 100], 590, 82),
        ([200, 300, 58, 260, 95], 590, 77),
        ([200, 300, 60, 260, 95], 590, 42),
        ([200, 300, 82, 260, 100], 590, 64),
        ([200, 300, 60, 260, 100], 475, 82),
        ([200, 300, 60, 260, 100], 300, 100),
        ([200, 300, 60, 260, 130], 590, 100),
        ([200, 300, 9, 260, 27], 590, None),
    ],
)
def test_the_signal_day_moves_up_or_goes_when_a_label_is_in_its_place(
    page: Page,
    live_server: LiveServer,
    paid: tuple[date, ...],
    heights: list[int],
    at: int,
    expected: int | None,
) -> None:
    page.goto(f"{live_server.url}/#stock-{CODE}")
    script = """([heights, at, high]) => {
      const steps = value => [{i: 0, date: '2026-12-01', factor: 1, value: value}];
      const keys = ['entry', 'stop', 'target', 'support', 'resistance'];
      const lines = keys.map((key, n) => (
        {key: key, value: heights[n], pct: null, steps: steps(heights[n])}));
      const area = {
        width: 600, height: 400, half: 4, x: () => at, y: v => v, measure: t => 12 * t.length};
      const found = TwpPlan.figures({lines: lines, mark: {i: 1, high: high}}, area)
        .find(f => f.type === 'text' && f.attrs.text === '訊號日');
      return found ? found.attrs.y : null;
    }"""

    high = 40 if expected is None else 124

    assert page.evaluate(script, [heights, at, high]) == expected


def test_a_picked_range_keeps_its_first_day_when_the_plan_comes_and_goes(
    page: Page, live_server: LiveServer, paid: tuple[date, ...]
) -> None:
    serve(page, answer(paid, signal=signal_of(paid)))
    open_plan(page, live_server)
    page.locator("[data-plan=show]").uncheck()
    page.locator("#tech-range [data-range='3m']").click()
    expect(chart(page)).to_have_attribute("data-range", "3m")
    first = chart(page).get_attribute("data-shown-from") or ""

    for action in ("check", "uncheck"):
        getattr(page.locator("[data-plan=show]"), action)()
        expect(chart(page)).to_have_attribute(
            "data-plan-kind", "listed" if action == "check" else ""
        )
        shown = chart(page).get_attribute("data-shown-from") or ""
        apart = paid.index(date.fromisoformat(shown)) - paid.index(date.fromisoformat(first))
        assert abs(apart) <= 1, action


def test_switching_off_while_scrolled_back_holds_the_view_and_frees_the_room_later(
    page: Page, live_server: LiveServer, long_history: tuple[date, ...]
) -> None:
    signal = {**signal_of(long_history), "base_factor": 1.0}
    serve(page, answer(long_history, signal=signal), LONG)
    open_plan(page, live_server, LONG)
    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")
    drag_right(page, 400)
    page.wait_for_function("__chart.getVisibleRange().to < __chart.getDataList().length")
    before = page.evaluate("__chart.getVisibleRange()")

    page.locator("[data-plan=show]").uncheck()

    expect(chart(page)).to_have_attribute("data-plan-kind", "")
    assert page.evaluate("__chart.getVisibleRange()") == before
    page.locator("#tech-period [data-period=week]").click()
    expect(chart(page)).to_have_attribute("data-period", "week")
    expect(chart(page)).to_have_attribute("data-state", "ready")
    page.wait_for_function("__chart.getOffsetRightDistance() === 16")


def test_the_room_comes_back_when_the_plan_was_off_on_the_way_to_the_latest_bar(
    page: Page, live_server: LiveServer, long_history: tuple[date, ...]
) -> None:
    signal = {**signal_of(long_history), "base_factor": 1.0}
    serve(page, answer(long_history, signal=signal), LONG)
    open_plan(page, live_server, LONG)
    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")
    drag_right(page, 400)
    page.wait_for_function("__chart.getVisibleRange().to < __chart.getDataList().length")

    page.locator("[data-plan=show]").uncheck()
    page.locator("#tech-latest").click()
    page.wait_for_function("__chart.getVisibleRange().to >= __chart.getDataList().length")
    page.locator("[data-plan=show]").check()

    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")
    assert_labels_beside_the_bars(page)


def test_the_room_comes_back_when_a_phone_leaves_its_year(
    page: Page, live_server: LiveServer, long_history: tuple[date, ...]
) -> None:
    page.set_viewport_size({"width": 390, "height": 844})
    signal = {**signal_of(long_history), "base_factor": 1.0}
    serve(page, answer(long_history, signal=signal), LONG)
    open_plan(page, live_server, LONG)
    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")
    full = page.evaluate("__chart.getOffsetRightDistance()")
    page.locator("#tech-range [data-range='1y']").click()
    expect(chart(page)).to_have_attribute("data-range", "1y")
    assert page.evaluate("__chart.getOffsetRightDistance()") < full

    page.locator("#tech-basis [data-basis=adjusted]").click()

    expect(chart(page)).to_have_attribute("data-basis", "adjusted")
    page.wait_for_function("room => __chart.getOffsetRightDistance() === room", arg=full)
    assert_labels_beside_the_bars(page)


def pay_dividend(days: tuple[date, ...]) -> None:
    DailyPrice.objects.filter(stock_id=LONG, date__lt=days[-3]).update(adj_factor=EX_FACTOR)


def test_the_lines_stay_on_their_bars_after_older_bars_load(
    page: Page, live_server: LiveServer, paid: tuple[date, ...]
) -> None:
    days = weekday_bars(paid[-1], 1600)
    pay_dividend(days)
    serve(page, answer(days, signal=signal_of(days)), LONG)
    open_plan(page, live_server, LONG)
    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")
    first = page.evaluate("__chart.getDataList().length")
    assert first < len(days)

    page.evaluate("__chart.scrollToDataIndex(0)")
    page.wait_for_function("count => __chart.getDataList().length > count", arg=first)
    expect(chart(page)).to_have_attribute("data-state", "ready")
    page.locator("#tech-latest").click()
    page.wait_for_function("__chart.getVisibleRange().to >= __chart.getDataList().length")

    assert_painted(page, "#00D000")


def test_a_label_drops_its_price_while_the_newest_stretch_is_out_of_view(
    page: Page, live_server: LiveServer, long_history: tuple[date, ...]
) -> None:
    pay_dividend(long_history)
    signal = {**signal_of(long_history), "base_date": long_history[-12].isoformat()}
    data = answer(long_history, signal=signal, signal_date=long_history[-12].isoformat())
    serve(page, data, LONG)
    open_plan(page, live_server, LONG)
    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")
    assert "進場 95.00" in labels(page)

    page.evaluate("__chart.scrollToDataIndex(__chart.getDataList().length - 5)")
    page.wait_for_function("__chart.getVisibleRange().realTo <= __chart.getDataList().length - 3")

    assert labels(page) == ["停利參考", "壓力", "進場", "支撐", "停損", "訊號日"]


def test_an_answer_after_leaving_the_page_draws_nothing(
    page: Page, live_server: LiveServer, paid: tuple[date, ...]
) -> None:
    held: list[Route] = []
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.route("**/technical", lambda route: held.append(route))
    open_plan(page, live_server)
    page.evaluate("""() => {
      window.__drawn = 0;
      for (const name of ['removeOverlay', 'createOverlay', 'getDataList']) {
        const real = __chart[name];
        __chart[name] = (...given) => { window.__drawn += 1; return real.apply(__chart, given); };
      }
    }""")
    page.goto(f"{live_server.url}/#stock-0000")
    expect(page.locator("#price-chart")).to_have_count(0)
    page.evaluate("window.__drawn = 0")

    body = json.dumps({"success": True, "data": answer(paid, signal=signal_of(paid)), "meta": {}})
    assert held
    for route in held:
        with page.expect_response("**/technical"):
            route.fulfill(content_type="application/json", body=body)
    page.wait_for_timeout(200)

    assert page.evaluate("window.__drawn") == 0
    assert errors == []


def test_a_holding_on_another_factor_is_not_drawn(
    page: Page, live_server: LiveServer, paid: tuple[date, ...]
) -> None:
    held = {**position_of(paid), "base_factor": 0.9}
    serve(page, answer(paid, signal=signal_of(paid), position=held))
    open_plan(page, live_server)

    expect(page.locator("#tech-plan-note")).to_contain_text("和圖上的 K 棒對不上")
    expect(chart(page)).to_have_attribute("data-plan-steps", "")


def test_labels_never_overlap_and_fit_a_phone(
    page: Page, live_server: LiveServer, paid: tuple[date, ...]
) -> None:
    page.set_viewport_size({"width": 390, "height": 844})
    signal = {**signal_of(paid), "support": 83.8, "resistance": 95.2}
    serve(page, answer(paid, signal=signal))
    open_plan(page, live_server)
    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")

    figures = [f for f in page.evaluate(DRAWN) if f["type"] == "text"][:-1]
    heights = [f["attrs"]["y"] for f in figures]
    assert len(heights) == 5
    assert all(low - high >= 18 for high, low in pairwise(heights))
    assert next(f["attrs"]["text"] for f in figures) == "停利參考 117.80"
    assert_labels_beside_the_bars(page)


def test_labels_near_an_edge_stay_inside_and_apart(
    page: Page, live_server: LiveServer, paid: tuple[date, ...]
) -> None:
    page.goto(f"{live_server.url}/#stock-{CODE}")
    script = """([prices, height]) => {
      const steps = value => [{i: 0, date: '2026-12-01', factor: 1, value: value}];
      const keys = ['entry', 'stop', 'target', 'support', 'resistance'];
      const lines = keys.map((key, n) => (
        {key: key, value: prices[n], pct: null, steps: steps(prices[n])}));
      const area = {
        width: 600, height: height, half: 4, x: () => 100, y: v => v, measure: t => 12 * t.length};
      return TwpPlan.figures({lines: lines, mark: null}, area)
        .filter(f => f.type === 'text').map(f => f.attrs.y);
    }"""

    top = page.evaluate(script, [[2, 3, 4, 5, 6], 400])
    bottom = page.evaluate(script, [[394, 395, 396, 397, 398], 400])

    assert top == [9, 27, 45, 63, 81]
    assert bottom == [319, 337, 355, 373, 391]


@pytest.fixture
def stored(paid: tuple[date, ...]) -> tuple[date, ...]:
    """Five stocks through the same dividend, in every part the list can give one of them."""
    past = tuple(day for day in paid if day < timezone.localdate())
    for stock in FIVE.values():
        add_stock(stock)
        closes = [103.0] * (len(paid) - 3) + [97.85] * 3
        add_bars(stock, paid, closes, factors=[EX_FACTOR] * (len(paid) - 3) + [1.0] * 3)
    day, trade = past[-1], after(past[-1])
    before = paid[-6]
    add_model(before)
    held = [keep(FIVE["held"], after(trade)), keep(FIVE["both"], after(trade))]
    add_lists(day, trade, held)
    levels = {
        "support": 90.07,
        "support_date": paid[-30],
        "resistance": 111.03,
        "resistance_date": paid[-20],
    }
    prices = {"entry_ref": 97.85, "stop": 91.33, "target_ref": 110.89}
    add_signal(day, FIVE["listed"], 1, **prices, **levels)
    add_signal(day, FIVE["both"], 2, **prices, **levels)
    add_signal(day, FIVE["levels"], 11, **prices, **levels)
    for name in ("held", "both"):
        add_trade(
            paid[-7], before, FIVE[name], entry_price=102.5, stop=93.37, target_ref=120.76, atr=3.04
        )
    return paid


FIVE = {"listed": "9901", "held": "9902", "both": "9903", "levels": "9904", "none": "9905"}
KINDS = {"listed": "listed", "held": "held", "both": "held", "levels": "levels", "none": ""}
FIELDS = {"stop": "stop", "target": "target_ref", "support": "support", "resistance": "resistance"}


def expected_steps(
    data: dict[str, Any], days: tuple[date, ...], adjusted: bool
) -> dict[str, dict[str, float]]:
    """The endpoint's own prices put on each bar's basis: raw before the dividend, or adjusted."""
    position, signal = data["position"], data["signal"]
    own = position or (signal if signal and signal["listed"] else None)
    start = position["entry_date"] if position else data["signal_date"]
    found: dict[str, tuple[float, str]] = {}
    if own:
        found["entry"] = (own["entry_price"] if position else own["entry_ref"], start)
        found |= {key: (own[FIELDS[key]], start) for key in ("stop", "target")}
    if signal:
        found |= {key: (signal[key], signal[f"{key}_date"]) for key in ("support", "resistance")}
    paid_on = days[-3].isoformat()
    out = {}
    for key, (price, since) in found.items():
        if since < paid_on and not adjusted:
            out[key] = {since: round(price / EX_FACTOR, 4), paid_on: price}
        else:
            out[key] = {since: price}
    return out


@pytest.mark.parametrize("name", list(FIVE))
def test_the_lines_are_the_endpoint_s_prices(
    page: Page, live_server: LiveServer, stored: tuple[date, ...], name: str
) -> None:
    code = FIVE[name]
    data = page.request.get(f"{live_server.url}/api/stocks/{code}/technical").json()["data"]
    assert data["state"] == "ok"
    open_plan(page, live_server, code)

    note = page.locator("#tech-plan-note")
    expect(note).to_be_visible()
    expect(chart(page)).to_have_attribute("data-plan-kind", KINDS[name])
    assert steps(page) == expected_steps(data, stored, adjusted=False)
    page.locator("#tech-basis [data-basis=adjusted]").click()
    expect(chart(page)).to_have_attribute("data-basis", "adjusted")
    assert steps(page) == expected_steps(data, stored, adjusted=True)
    if name == "none":
        expect(note).to_have_text("目前沒有進出場標示。")
        return
    shown = {text.split("（")[0] for text in labels(page)}
    names = {"entry": "進場", "stop": "停損", "target": "停利參考"}
    names |= {"support": "支撐", "resistance": "壓力"}
    latest = {key: list(found.values())[-1] for key, found in steps(page).items()}
    assert shown - {"訊號日"} == {f"{names[key]} {value:.2f}" for key, value in latest.items()}


def test_a_list_from_before_the_dividend_is_named_and_stepped(
    page: Page, live_server: LiveServer, paid: tuple[date, ...]
) -> None:
    add_model(paid[-4])
    add_lists(paid[-4], paid[-3])
    add_signal(paid[-4], CODE, 1, entry_ref=100.0, stop=88.0, target_ref=124.0)

    open_plan(page, live_server)

    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")
    before, after_ = paid[-4].isoformat(), paid[-3].isoformat()
    assert steps(page)["stop"] == {before: 88.0, after_: 83.6}
    expect(page.locator("#tech-plan-note")).to_contain_text(f"這是 {before} 那一份。")


def test_the_plan_keeps_its_room_after_picking_a_range(
    page: Page, live_server: LiveServer, paid: tuple[date, ...]
) -> None:
    serve(page, answer(paid, signal=signal_of(paid)))
    open_plan(page, live_server)
    expect(chart(page)).to_have_attribute("data-plan-kind", "listed")

    page.locator("#tech-range [data-range='3m']").click()

    expect(chart(page)).to_have_attribute("data-range", "3m")
    assert_labels_beside_the_bars(page)
    start = page.evaluate(f"TwpChart.rangeStart('3m', '{paid[-1].isoformat()}', null)")
    index = next(n for n, day in enumerate(paid) if day.isoformat() >= start)
    shown = date.fromisoformat(chart(page).get_attribute("data-shown-from") or "")
    assert abs(paid.index(shown) - index) <= 2

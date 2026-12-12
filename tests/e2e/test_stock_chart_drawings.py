import json
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from playwright.sync_api import Locator, Page, expect
from pytest_django.live_server_helper import LiveServer

from apps.market.models import DailyPrice
from tests.e2e.test_stock_chart import chart, chart_box, drag_right, open_tech

pytestmark = pytest.mark.e2e

KEY = "twp-draw-2317"
TAIPEI = ZoneInfo("Asia/Taipei")


def tool(page: Page, label: str) -> Locator:
    return page.locator("#tech-draw-tools").get_by_role("button", name=label, exact=True)


def action(page: Page, label: str) -> Locator:
    return page.locator("#tech-draw-bar").get_by_role("button", name=label, exact=True)


def stored(page: Page) -> Any:
    return json.loads(page.evaluate(f"localStorage.getItem('{KEY}')") or "null")


def seed(page: Page, live_server: LiveServer, value: Any) -> None:
    """Put drawings in storage before the chart opens."""
    page.goto(f"{live_server.url}/#stock-2317")
    text = value if isinstance(value, str) else json.dumps(value)
    page.evaluate("([key, text]) => localStorage.setItem(key, text)", [KEY, text])
    page.reload()
    page.get_by_role("tab", name="技術線圖").click()
    expect(chart(page)).to_have_attribute("data-state", "ready")


def line_at(page: Page, start: tuple[float, float], end: tuple[float, float]) -> None:
    """Draw a trend line by clicking its two ends, given as fractions of the chart box."""
    box = chart_box(page)
    tool(page, "趨勢線").click()
    expect(chart(page)).to_have_attribute("data-draw-tool", "segment")
    points = [
        (box["x"] + box["width"] * fx, box["y"] + box["height"] * fy) for fx, fy in (start, end)
    ]
    page.mouse.move(*points[0])
    page.mouse.click(*points[0])
    page.mouse.move(*points[1], steps=8)
    page.mouse.click(*points[1])


def item(key: str, basis: str = "raw", **extra: Any) -> dict[str, Any]:
    return {
        "id": key,
        "tool": "horizontal",
        "basis": basis,
        "lib": "10.1.1",
        "points": [{"t": 1_700_000_000_000, "v": 60.5}],
        **extra,
    }


def test_a_drawn_trend_line_survives_a_reload_and_undo_takes_it_back(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)

    line_at(page, (0.4, 0.3), (0.7, 0.2))

    expect(chart(page)).to_have_attribute("data-drawings", "1")
    expect(chart(page)).to_have_attribute("data-draw-tool", "")
    (saved,) = stored(page)["items"]
    assert (saved["tool"], saved["basis"], saved["lib"], len(saved["points"])) == (
        "segment",
        "raw",
        "10.1.1",
        2,
    )
    first, second = saved["points"]
    assert first["t"] < second["t"]
    assert first["v"] < second["v"]

    action(page, "復原").click()
    expect(chart(page)).to_have_attribute("data-drawings", "0")
    assert stored(page)["items"] == []
    action(page, "重做").click()
    expect(chart(page)).to_have_attribute("data-drawings", "1")

    page.reload()
    page.get_by_role("tab", name="技術線圖").click()

    expect(chart(page)).to_have_attribute("data-drawings-shown", "1")
    assert [entry["id"] for entry in stored(page)["items"]] == [saved["id"]]
    expect(action(page, "復原")).to_be_disabled()


def test_export_then_import_gives_back_the_same_drawings(
    page: Page, live_server: LiveServer, history: list[date], tmp_path: Path
) -> None:
    open_tech(page, live_server)
    line_at(page, (0.4, 0.3), (0.7, 0.2))
    expect(chart(page)).to_have_attribute("data-drawings", "1")
    before = stored(page)["items"]

    with page.expect_download() as download:
        action(page, "匯出").click()
    path = tmp_path / download.value.suggested_filename
    download.value.save_as(path)
    assert path.name == "twp-draw-2317.json"
    action(page, "全部刪除").click()
    expect(chart(page)).to_have_attribute("data-drawings", "0")

    page.locator("#tech-draw-file").set_input_files(path)

    expect(chart(page)).to_have_attribute("data-drawings", "1")
    expect(page.locator("#tech-draw-note")).to_contain_text("匯入 1 條畫線")
    assert stored(page)["items"] == before


def test_a_file_for_another_stock_is_refused(
    page: Page, live_server: LiveServer, history: list[date], tmp_path: Path
) -> None:
    path = tmp_path / "other.json"
    path.write_text(
        json.dumps({"format": "twp-draw", "v": 1, "code": "2330", "items": [item("a")]})
    )
    open_tech(page, live_server)

    page.locator("#tech-draw-file").set_input_files(path)

    expect(page.locator("#tech-draw-note")).to_contain_text("這個檔案是 2330 的畫線")
    expect(chart(page)).to_have_attribute("data-drawings", "0")


def test_unreadable_storage_starts_empty_with_a_note(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    seed(page, live_server, "{not json")

    expect(page.locator("#tech-draw-note")).to_contain_text("畫線資料損壞")
    expect(chart(page)).to_have_attribute("data-drawings", "0")
    expect(chart(page)).to_have_attribute("data-bars", "1000")


def test_damaged_entries_are_skipped_and_the_rest_drawn(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    broken = [
        {"tool": "segment"},
        item("b", tool="nope"),
        item("c", points=[{"t": "x", "v": 1}]),
        item("d", basis="other"),
        "text",
    ]
    seed(page, live_server, {"v": 1, "items": [item("a"), *broken, item("a")]})

    expect(chart(page)).to_have_attribute("data-drawings-shown", "1")
    expect(page.locator("#tech-draw-note")).to_contain_text("有 6 條畫線資料損壞，已略過")


def test_drawings_of_the_other_basis_wait_for_their_basis(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    seed(page, live_server, {"v": 1, "items": [item("a"), item("b", basis="adjusted")]})

    expect(chart(page)).to_have_attribute("data-drawings-shown", "1")
    expect(page.locator("#tech-draw-note")).to_contain_text("另有 1 條畫線畫在「還原權息」")
    page.locator("#tech-basis [data-basis=adjusted]").click()

    expect(chart(page)).to_have_attribute("data-drawings-shown", "1")
    expect(page.locator("#tech-draw-note")).to_contain_text("另有 1 條畫線畫在「原始成交價」")
    action(page, "全部刪除").click()
    assert [entry["id"] for entry in stored(page)["items"]] == ["a"]


def test_hide_and_lock_are_kept_and_clicking_a_tool_again_cancels_it(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    seed(page, live_server, {"v": 1, "items": [item("a")]})

    action(page, "隱藏").click()
    action(page, "鎖定").click()
    action(page, "磁吸").click()

    expect(chart(page)).to_have_attribute("data-drawings-shown", "0")
    expect(action(page, "磁吸")).to_have_attribute("aria-pressed", "true")
    page.reload()
    page.get_by_role("tab", name="技術線圖").click()
    expect(chart(page)).to_have_attribute("data-draw-hidden", "true")
    expect(chart(page)).to_have_attribute("data-draw-locked", "true")
    expect(chart(page)).to_have_attribute("data-draw-magnet", "false")
    expect(chart(page)).to_have_attribute("data-drawings-shown", "0")

    tool(page, "矩形").click()
    expect(chart(page)).to_have_attribute("data-draw-tool", "rect")
    tool(page, "矩形").click()
    expect(chart(page)).to_have_attribute("data-draw-tool", "")


def test_a_note_keeps_its_text_and_the_measure_reads_change_and_bars(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)
    box = chart_box(page)
    page.locator("#tech-draw-text").fill("突破")
    tool(page, "文字註記").click()
    page.mouse.click(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.4)

    expect(chart(page)).to_have_attribute("data-drawings", "1")
    assert stored(page)["items"][0]["text"] == "突破"
    assert page.evaluate("TwpDraw.measureText(100, 110, 5)") == "+10.00（+10.00%）5 根"
    assert page.evaluate("TwpDraw.measureText(100, 95.5, 12)") == "-4.50（-4.50%）12 根"


def test_phones_keep_the_tools_behind_a_menu(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    page.set_viewport_size({"width": 390, "height": 844})
    open_tech(page, live_server)

    expect(page.locator("#tech-draw-tools")).to_be_hidden()
    page.locator("#tech-draw-menu").click()

    expect(tool(page, "趨勢線")).to_be_visible()
    expect(page.locator("#tech-draw-menu")).to_have_attribute("aria-expanded", "true")


def test_dragging_a_line_moves_it_and_undo_puts_it_back(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)
    line_at(page, (0.3, 0.5), (0.7, 0.5))
    expect(chart(page)).to_have_attribute("data-drawings", "1")
    drawn = stored(page)["items"][0]["points"]
    box = chart_box(page)
    x, y = box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5

    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x, y - 80, steps=8)
    page.mouse.up()

    expect(action(page, "復原")).to_be_enabled()
    moved = stored(page)["items"][0]["points"]
    assert [p["t"] for p in moved] == [p["t"] for p in drawn]
    assert all(after["v"] > before["v"] for before, after in zip(drawn, moved, strict=True))
    action(page, "復原").click()
    expect(action(page, "重做")).to_be_enabled()
    assert stored(page)["items"][0]["points"] == drawn


def drag(page: Page, fx: float, fy: float, dy: float) -> None:
    box = chart_box(page)
    x, y = box["x"] + box["width"] * fx, box["y"] + box["height"] * fy
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x, y + dy, steps=8)
    page.mouse.up()


def test_a_selected_line_can_be_deleted_even_after_it_was_dragged(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)
    line_at(page, (0.3, 0.5), (0.7, 0.5))
    expect(action(page, "刪除選取")).to_be_disabled()
    box = chart_box(page)

    page.mouse.click(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
    expect(action(page, "刪除選取")).to_be_enabled()
    drag(page, 0.5, 0.5, -60)
    expect(action(page, "復原")).to_be_enabled()
    expect(action(page, "刪除選取")).to_be_enabled()
    action(page, "刪除選取").click()

    expect(chart(page)).to_have_attribute("data-drawings", "0")
    action(page, "復原").click()
    expect(chart(page)).to_have_attribute("data-drawings", "1")


def test_locked_drawings_do_not_move_and_magnet_applies_to_them(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)
    line_at(page, (0.3, 0.5), (0.7, 0.5))
    expect(chart(page)).to_have_attribute("data-drawings", "1")
    drawn = stored(page)["items"][0]["points"]

    action(page, "鎖定").click()
    action(page, "磁吸").click()
    expect(chart(page)).to_have_attribute("data-drawings-locked", "1")
    expect(chart(page)).to_have_attribute("data-drawings-magnet", "1")
    drag(page, 0.5, 0.5, -80)

    expect(action(page, "復原")).to_be_enabled()
    assert stored(page)["items"][0]["points"] == drawn
    action(page, "復原").click()
    expect(chart(page)).to_have_attribute("data-drawings", "0")


def test_week_bars_show_drawings_locked(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    seed(page, live_server, {"v": 1, "items": [item("a")]})
    expect(chart(page)).to_have_attribute("data-drawings-locked", "0")

    page.locator("#tech-period [data-period=week]").click()

    expect(chart(page)).to_have_attribute("data-period", "week")
    expect(chart(page)).to_have_attribute("data-drawings-locked", "1")
    page.locator("#tech-period [data-period=day]").click()
    expect(chart(page)).to_have_attribute("data-drawings-locked", "0")


@pytest.mark.parametrize(("label", "key"), [("矩形", "rect"), ("區間量測", "measure")])
def test_the_rectangle_and_the_measure_are_saved_with_two_points(
    page: Page, live_server: LiveServer, history: list[date], label: str, key: str
) -> None:
    open_tech(page, live_server)
    box = chart_box(page)
    tool(page, label).click()
    for fx, fy in ((0.4, 0.6), (0.6, 0.3)):
        x, y = box["x"] + box["width"] * fx, box["y"] + box["height"] * fy
        page.mouse.move(x, y, steps=4)
        page.mouse.click(x, y)

    expect(chart(page)).to_have_attribute("data-drawings-shown", "1")
    (saved,) = stored(page)["items"]
    assert (saved["tool"], len(saved["points"])) == (key, 2)


def test_picking_a_tool_while_hidden_shows_the_drawings_again(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    seed(page, live_server, {"v": 1, "items": [item("a")]})
    action(page, "隱藏").click()
    expect(action(page, "全部刪除")).to_be_disabled()

    tool(page, "趨勢線").click()

    expect(chart(page)).to_have_attribute("data-draw-hidden", "false")
    expect(chart(page)).to_have_attribute("data-drawings-shown", "1")
    expect(chart(page)).to_have_attribute("data-draw-tool", "segment")


def test_a_change_in_another_tab_reloads_the_drawings(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    seed(page, live_server, {"v": 1, "items": [item("a")]})
    other = page.context.new_page()
    other.goto(f"{live_server.url}/#stock-2317")

    other.evaluate(
        "([key, text]) => localStorage.setItem(key, text)",
        [KEY, json.dumps({"v": 1, "items": [item("a"), item("b")]})],
    )

    expect(chart(page)).to_have_attribute("data-drawings", "2")
    expect(page.locator("#tech-draw-note")).to_contain_text("另一個分頁改了這檔的畫線")


def test_a_long_brush_stroke_is_thinned_to_the_point_limit(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)

    lengths = page.evaluate(
        "[10, 2000, 2001, 7000].map(n => TwpDraw.thin(Array.from({length: n}, (_, i) => i)))"
        ".map(p => [p.length, p[0], p[p.length - 1]])"
    )

    assert [length <= 2000 for length, _, _ in lengths] == [True] * 4
    assert lengths[0] == [10, 0, 9]
    assert [last for _, _, last in lengths] == [9, 1999, 2000, 6999]
    assert (
        page.evaluate("new Set(TwpDraw.thin(Array.from({length: 2001}, (_, i) => i))).size") == 1001
    )


CLICKS = {
    "趨勢線": ("segment", 2),
    "射線": ("ray", 2),
    "延長線": ("extended", 2),
    "水平線": ("horizontal", 1),
    "垂直線": ("vertical", 1),
    "平行通道": ("channel", 3),
    "費波納契": ("fibonacci", 2),
    "價格線": ("price", 1),
    "文字註記": ("note", 1),
}


@pytest.mark.parametrize("label", list(CLICKS))
def test_every_click_tool_draws_on_the_price_pane(
    page: Page, live_server: LiveServer, history: list[date], label: str
) -> None:
    key, count = CLICKS[label]
    open_tech(page, live_server)
    box = chart_box(page)
    tool(page, label).click()

    for n in range(count):
        x, y = (
            box["x"] + box["width"] * (0.3 + 0.15 * n),
            box["y"] + box["height"] * (0.5 - 0.1 * n),
        )
        page.mouse.move(x, y, steps=4)
        page.mouse.click(x, y)

    expect(chart(page)).to_have_attribute("data-drawings-shown", "1")
    (saved,) = stored(page)["items"]
    assert (saved["tool"], len(saved["points"])) == (key, count)


def test_a_brush_stroke_is_drawn_by_dragging(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)
    tool(page, "筆刷").click()

    drag(page, 0.4, 0.5, -60)

    expect(chart(page)).to_have_attribute("data-drawings-shown", "1")
    (saved,) = stored(page)["items"]
    assert saved["tool"] == "brush"
    assert len(saved["points"]) >= 2


def test_a_line_started_on_a_lower_pane_is_not_kept(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)
    box = chart_box(page)
    tool(page, "水平線").click()

    x, y = box["x"] + box["width"] * 0.5, box["y"] + box["height"] - 50
    page.mouse.move(x, y, steps=4)
    page.mouse.click(x, y)

    expect(page.locator("#tech-draw-note")).to_contain_text("畫線只能畫在價格圖上")
    expect(chart(page)).to_have_attribute("data-drawings", "0")
    expect(chart(page)).to_have_attribute("data-draw-tool", "")


def test_a_right_click_leaves_a_drawing_alone(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)
    line_at(page, (0.3, 0.5), (0.7, 0.5))
    expect(chart(page)).to_have_attribute("data-drawings-shown", "1")
    box = chart_box(page)

    x, y = box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5
    page.mouse.move(x, y)
    page.mouse.click(x, y, button="right")
    drag_right(page, 40)

    expect(chart(page)).to_have_attribute("data-drawings-shown", "1")
    assert len(stored(page)["items"]) == 1


def test_the_magnet_snaps_new_points_to_the_bar(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    open_tech(page, live_server)
    action(page, "磁吸").click()

    line_at(page, (0.4, 0.45), (0.6, 0.35))

    expect(chart(page)).to_have_attribute("data-drawings", "1")
    for point in stored(page)["items"][0]["points"]:
        day = datetime.fromtimestamp(point["t"] / 1000, TAIPEI).date()
        bar = DailyPrice.objects.get(stock_id="2317", date=day)
        assert point["v"] in {
            float(v) for v in (bar.open, bar.high, bar.low, bar.close) if v is not None
        }


def test_the_drawing_limit_refuses_one_more(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    seed(page, live_server, {"v": 1, "items": [item(f"i{n}") for n in range(501)]})
    expect(page.locator("#tech-draw-note")).to_contain_text("最舊的 1 條沒有載入")
    expect(chart(page)).to_have_attribute("data-drawings", "500")

    line_at(page, (0.3, 0.5), (0.7, 0.4))

    expect(page.locator("#tech-draw-note")).to_contain_text("已有 500 條畫線")
    expect(chart(page)).to_have_attribute("data-drawings", "500")


def test_adjusted_drawings_from_an_older_anchor_carry_a_note(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    old = item("a", basis="adjusted", adjustedTo="2020-01-02")
    seed(page, live_server, {"v": 1, "items": [old]})
    page.locator("#tech-basis [data-basis=adjusted]").click()

    expect(page.locator("#tech-draw-note")).to_contain_text("1 條還原權息畫線畫在")
    expect(page.locator("#tech-draw-note")).to_contain_text("位置可能偏移")
    action(page, "全部刪除").click()
    line_at(page, (0.3, 0.5), (0.7, 0.4))
    expect(chart(page)).to_have_attribute("data-drawings", "1")
    (saved,) = stored(page)["items"]
    assert saved["adjustedTo"] == history[-1].isoformat()
    expect(page.locator("#tech-draw-note")).to_be_hidden()

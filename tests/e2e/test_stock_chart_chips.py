import json
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

import pytest
from playwright.sync_api import Locator, Page, expect
from pytest_django.live_server_helper import LiveServer

from apps.market.models import (
    DailyChip,
    DailyValuation,
    DividendEvent,
    MonthlyRevenue,
    WeeklyHolding,
)
from tests.api.conftest import add_bars, add_stock
from tests.e2e.conftest import Seed
from tests.e2e.test_stock_chart import chart, drag_right, open_tech

pytestmark = pytest.mark.e2e

COUNT = 80


@dataclass(frozen=True)
class Chips:
    days: list[date]
    flows: list[int]


@pytest.fixture
def chips(seeded: Seed) -> Chips:
    """80 weekday bars of 2317 with foreign flows every day and a few other columns at the end."""
    days: list[date] = []
    day = seeded.last_session
    while len(days) < COUNT:
        if day.weekday() < 5:
            days.append(day)
        day -= timedelta(days=1)
    days.reverse()
    add_stock(stock_id="2317", name="鴻海", industry="其他電子業")
    add_bars("2317", days, [100.0] * COUNT)
    flows = [(n % 7 - 3) * 1_000_000 + 234_000 for n in range(COUNT)]
    DailyChip.objects.bulk_create(
        DailyChip(stock_id="2317", date=day, fi_net=flow)
        for day, flow in zip(days, flows, strict=True)
    )
    DailyChip.objects.filter(stock_id="2317", date=days[-1]).update(
        fi_net=-1_234_000, dealer_self_net=2_000, margin_balance=5_000_000
    )
    return Chips(days=days, flows=[*flows[:-1], -1_234_000])


def legend_value(page: Page, pane: str, label: str) -> Locator:
    return page.locator(f'#tech-legend [data-legend="chip-{pane}"] [data-key="{label}"] b')


def settings(page: Page) -> None:
    page.locator("#tech-ind summary").click()


def chip(page: Page, key: str) -> Locator:
    return page.locator(f"#tech-ind [data-chip={key}]")


def test_at_most_three_chip_panes_open_and_the_choice_is_kept(
    page: Page, live_server: LiveServer, chips: Chips
) -> None:
    open_tech(page, live_server)
    settings(page)

    for key in ("inst", "margin", "sbl"):
        chip(page, key).click()
    chip(page, "fi_pct").click()

    expect(chart(page)).to_have_attribute("data-chip-panes", "inst,margin,sbl")
    expect(chip(page, "fi_pct")).not_to_be_checked()
    expect(page.locator("#tech-chip-note")).to_contain_text("最多同時開 3 個")

    chip(page, "sbl").click()
    chip(page, "fi_pct").click()

    expect(chart(page)).to_have_attribute("data-chip-panes", "fi_pct,inst,margin")
    expect(page.locator("#tech-chip-note")).to_be_hidden()
    saved = json.loads(page.evaluate("localStorage.getItem('twp-chart-ind')"))
    assert [key for key, on in saved["chips"].items() if on] == ["inst", "margin", "fi_pct"]
    page.reload()
    expect(chart(page)).to_have_attribute("data-chip-panes", "fi_pct,inst,margin")


def test_the_legend_shows_lots_and_a_dash_for_missing_values(
    page: Page, live_server: LiveServer, chips: Chips
) -> None:
    open_tech(page, live_server)
    settings(page)

    chip(page, "inst").click()
    chip(page, "margin").click()

    expect(legend_value(page, "inst", "外資")).to_have_text("-1,234 張")
    expect(legend_value(page, "inst", "投信")).to_have_text("—")
    expect(legend_value(page, "inst", "自營商")).to_have_text("—")
    expect(legend_value(page, "margin", "融資")).to_have_text("5,000 張")
    expect(legend_value(page, "margin", "融券")).to_have_text("—")

    DailyChip.objects.filter(stock_id="2317", date=chips.days[-1]).update(
        dealer_hedge_net=-500_000, it_net=-400
    )
    page.reload()

    expect(legend_value(page, "inst", "自營商")).to_have_text("-498 張")
    expect(legend_value(page, "inst", "投信")).to_have_text("0 張")


def test_period_folds_sum_whole_flows_and_keep_the_last_balance(
    page: Page, live_server: LiveServer, chips: Chips
) -> None:
    page.goto(f"{live_server.url}/#stock-2317")
    folded = page.evaluate(
        """() => {
          const store = {chips: new Map([
            ['2026-11-02', {fi_net: 1000, margin_balance: 9000}],
            ['2026-11-04', {fi_net: 3000, margin_balance: 5000}],
            ['2026-11-05', {fi_net: null, margin_balance: null}],
          ]), holders: []};
          const pane = key => TwpChips.PANES.find(p => p.key === key);
          const days = ['2026-11-02', '2026-11-03', '2026-11-04', '2026-11-05'];
          return [
            TwpChips.paneValues(pane('inst'), ['2026-11-02', '2026-11-04'], store).fi,
            TwpChips.paneValues(pane('inst'), days, store).fi,
            TwpChips.paneValues(pane('margin'), days, store).margin,
          ];
        }"""
    )

    assert folded == [4, None, 5]


def test_chip_windows_are_cut_into_three_year_pieces(
    page: Page, live_server: LiveServer, chips: Chips
) -> None:
    page.goto(f"{live_server.url}/#stock-2317")

    pieces = page.evaluate("TwpChips.chunks('2014-02-28', '2021-06-30')")

    assert pieces == [
        ["2014-02-28", "2017-02-27"],
        ["2017-02-28", "2020-02-27"],
        ["2020-02-28", "2021-06-30"],
    ]


def test_the_dividend_yield_is_shown_as_a_percentage(
    page: Page, live_server: LiveServer, chips: Chips
) -> None:
    DailyValuation.objects.create(
        stock_id="2317", date=chips.days[-1], pe=15.25, pb=1.8, dividend_yield=0.035
    )
    open_tech(page, live_server)
    settings(page)

    for key in ("pe", "pb", "yield"):
        chip(page, key).click()

    expect(legend_value(page, "yield", "殖利率")).to_have_text("3.50%")
    expect(legend_value(page, "pe", "本益比")).to_have_text("15.25")
    expect(legend_value(page, "pb", "淨值比")).to_have_text("1.80")


def test_week_bars_add_up_the_daily_flows(
    page: Page, live_server: LiveServer, chips: Chips
) -> None:
    open_tech(page, live_server)
    settings(page)
    chip(page, "inst").click()

    page.locator("#tech-period [data-period=week]").click()

    monday = chips.days[-1] - timedelta(days=chips.days[-1].weekday())
    week = [flow for day, flow in zip(chips.days, chips.flows, strict=True) if day >= monday]
    expect(chart(page)).to_have_attribute("data-period", "week")
    expect(legend_value(page, "inst", "外資")).to_have_text(f"{round(sum(week) / 1000):,} 張")


def test_big_holder_shares_carry_their_week_and_publish_date(
    page: Page, live_server: LiveServer, chips: Chips
) -> None:
    data_date = chips.days[-6]
    publish = chips.days[-5]
    for level, pct in ((1, 18.0), (12, 2.0), (15, 80.0)):
        WeeklyHolding.objects.create(
            stock_id="2317",
            data_date=data_date,
            level=level,
            holders=10,
            shares=1,
            pct=pct,
            publish_date=publish,
        )
    open_tech(page, live_server)
    settings(page)

    chip(page, "holders").click()

    expect(legend_value(page, "holders", "400 張以上")).to_have_text("82.00%")
    expect(legend_value(page, "holders", "1,000 張以上")).to_have_text("80.00%")
    expect(page.locator('#tech-legend [data-legend="chip-holders"]')).to_contain_text(
        f"集保 {data_date.isoformat()}，{publish.isoformat()} 公布"
    )


def test_event_marks_follow_their_toggles_and_the_info_row_names_them(
    page: Page, live_server: LiveServer, chips: Chips
) -> None:
    DividendEvent.objects.create(
        stock_id="2317", ex_date=chips.days[-1], cash_dividend=Decimal("4.5"), adj_factor=0.96
    )
    saturday = chips.days[-3] - timedelta(days=(chips.days[-3].weekday() + 2) % 7)
    MonthlyRevenue.objects.create(
        stock_id="2317", period="2026-11", revenue=1, announce_date=saturday
    )
    open_tech(page, live_server)

    expect(chart(page)).to_have_attribute("data-event-marks", "1")
    expect(page.locator("#tech-info [data-event-kind=ex_dividend]")).to_have_text(
        "除息 現金 4.5 元"
    )
    settings(page)
    page.locator("#tech-ind [data-event=revenue]").click()
    expect(chart(page)).to_have_attribute("data-event-marks", "2")
    monday = saturday + timedelta(days=2)
    expect(chart(page)).to_have_attribute(
        "data-event-dates", f"{monday.isoformat()},{chips.days[-1].isoformat()}"
    )
    page.locator("#tech-ind [data-event=ex_dividend]").click()
    expect(chart(page)).to_have_attribute("data-event-marks", "1")
    expect(page.locator("#tech-info [data-event-kind]")).to_have_count(0)


def test_a_failed_chip_load_says_so_outside_the_settings_and_keeps_the_price_chart(
    page: Page, live_server: LiveServer, chips: Chips
) -> None:
    page.route("**/api/stocks/2317/chips*", lambda route: route.fulfill(status=500, body="down"))
    page.goto(f"{live_server.url}/#stock-2317")
    page.evaluate("localStorage.setItem('twp-chart-ind', JSON.stringify({chips: {inst: true}}))")
    page.reload()

    page.get_by_role("tab", name="技術線圖").click()

    expect(page.locator("#tech-chip-note")).to_be_visible()
    expect(page.locator("#tech-chip-note")).to_contain_text("籌碼與事件資料載入失敗")
    expect(page.locator("#tech-ind")).not_to_have_attribute("open", "")
    expect(chart(page)).to_have_attribute("data-bars", str(COUNT))
    expect(legend_value(page, "inst", "外資")).to_have_text("—")


def test_ex_rights_tags_and_texts_follow_the_amounts(
    page: Page, live_server: LiveServer, chips: Chips
) -> None:
    for n, cash, stock in ((-20, "3", "0"), (-15, "0", "1"), (-10, "2", "0.5"), (-5, "0", "0")):
        DividendEvent.objects.create(
            stock_id="2317",
            ex_date=chips.days[n],
            cash_dividend=Decimal(cash),
            stock_dividend=Decimal(stock),
            adj_factor=0.95,
        )
    open_tech(page, live_server)

    expect(chart(page)).to_have_attribute("data-event-tags", "息,權,權,權")
    texts = page.evaluate(
        "[[3, 0], [0, 1], [2, 0.5], [0, 0]].map(([c, s]) => TwpChips.eventText("
        "{kind: 'ex_dividend', cash_dividend: c, stock_dividend: s}))"
    )
    assert texts == [
        "除息 現金 3 元",
        "除權 股票 1 元",
        "除權息 現金 2 元、股票 0.5 元",
        "除權（減資或分割）",
    ]


def test_reset_brings_back_the_ex_dividend_marks_without_a_reload(
    page: Page, live_server: LiveServer, chips: Chips
) -> None:
    DividendEvent.objects.create(
        stock_id="2317", ex_date=chips.days[-1], cash_dividend=Decimal("1"), adj_factor=0.99
    )
    page.goto(f"{live_server.url}/#stock-2317")
    page.evaluate(
        "localStorage.setItem('twp-chart-ind', JSON.stringify({events: {ex_dividend: false}}))"
    )
    page.reload()
    page.get_by_role("tab", name="技術線圖").click()
    expect(chart(page)).to_have_attribute("data-state", "ready")
    expect(chart(page)).to_have_attribute("data-event-marks", "0")
    settings(page)

    page.locator("#tech-ind-reset").click()

    expect(chart(page)).to_have_attribute("data-event-marks", "1")


def test_loading_older_bars_fetches_their_chips_too(
    page: Page, live_server: LiveServer, history: list[date]
) -> None:
    page.goto(f"{live_server.url}/#stock-2317")
    page.evaluate("localStorage.setItem('twp-chart-ind', JSON.stringify({chips: {inst: true}}))")
    page.reload()
    page.get_by_role("tab", name="技術線圖").click()
    expect(chart(page)).to_have_attribute("data-chips-from", history[-1000].isoformat())

    for _ in range(60):
        if chart(page).get_attribute("data-first") == history[0].isoformat():
            break
        drag_right(page)

    expect(chart(page)).to_have_attribute("data-chips-from", history[0].isoformat())

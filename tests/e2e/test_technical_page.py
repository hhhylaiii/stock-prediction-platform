import json
from datetime import date, timedelta

import pytest
from django.utils import timezone
from playwright.sync_api import Page, Route, expect
from pytest_django.live_server_helper import LiveServer

from apps.api import technical_plan
from apps.etl.models import DataQualityLog
from apps.market.calendar import TradingDays
from apps.market.models import IndexDaily, TradingCalendar
from apps.research.technical.daybook import opening
from apps.research.technical.tasks import FIT_CHECK, LIST_CHECK
from tests.api.conftest import add_bars, add_stock
from tests.e2e.conftest import XSS_NAME, Seed
from tests.e2e.test_holding_page import after, md
from tests.holding_books import add_closes
from tests.technical_rows import (
    add_fills,
    add_lists,
    add_model,
    add_signal,
    add_trade,
    keep,
    left,
    sell,
)

pytestmark = pytest.mark.e2e

LATER = "2999-01-01T08:00:00+08:00"
CHECK_NAMES = {LIST_CHECK: "技術選股清單", FIT_CHECK: "技術分數模型重訓"}
NAMES = {"9901": "甲一", "9902": "乙二", "9903": "丙三", "9904": XSS_NAME}


@pytest.fixture
def days(seeded: Seed, monkeypatch: pytest.MonkeyPatch) -> list[date]:
    """The sessions before today; the last one is the day the page expects a list for.

    Its open is always still ahead, whatever the hour the tests run at.
    """
    ahead = timezone.now() + timedelta(hours=1)
    monkeypatch.setattr(
        technical_plan,
        "opening",
        lambda day: opening(day) if day < timezone.localdate() else ahead,
    )
    past = [day for day in seeded.sessions if day < timezone.localdate()]
    for stock, name in NAMES.items():
        add_stock(stock, name)
        add_bars(stock, past, [100.0] * (len(past) - 1) + [110.0])
    return past


def full_day(days: list[date]) -> None:
    """Three candidates, one of them held; four holdings of which two are sold at the open."""
    day, trade = days[-1], after(days[-1])
    add_model(days[-3])
    add_lists(days[-3], days[-2])
    add_lists(days[-2], day)
    actions = [
        keep("9901", after(trade)),
        keep("9902", after(trade), check_deferred=True),
        sell("9903", "stop", since=day),
        sell("9904", "cap"),
    ]
    add_lists(day, trade, actions, full=[actions[0], keep("9905", trade)])
    for stock in NAMES:
        add_trade(days[-3], days[-2], stock)
    levels = {"support": 95.0, "support_date": days[-20], "tags": ["long_black"]}
    add_signal(day, "9901", 1, entry_ref=110.0, stop=104.0, target_ref=122.0, **levels)
    add_signal(day, "9905", 2)
    add_fills(days[-3], days[-2], main=0.98, full=0.97, traded=0.5)
    add_fills(days[-2], day, main=1.05, full=1.03, traded=0.2)
    add_closes({days[-3]: 20000.0, days[-2]: 20200.0, day: 19000.0})


def visit(page: Page, live_server: LiveServer) -> None:
    page.goto(f"{live_server.url}/#technical")
    expect(page.locator("#view-technical")).to_be_visible()
    expect(page.locator("#technical-live")).not_to_contain_text("載入中…")


def test_the_page_leads_with_the_record_then_the_holdings_then_the_candidates(
    page: Page, live_server: LiveServer, days: list[date]
) -> None:
    full_day(days)

    visit(page, live_server)

    view = page.locator("#view-technical")
    expect(view.locator("h1")).to_have_text("技術選股")
    expect(view.locator(".lead")).to_contain_text("研究紀錄，不是投資建議")
    day, trade = md(days[-1]), md(after(days[-1]))
    expect(view.locator(".section > h2")).to_have_text(
        [f"下一個交易日：{day} 收盤的資料，{trade} 開盤用", "成績", "持有中", "候選清單"]
    )
    expect(page.locator('[data-nav="technical"]')).to_have_attribute("aria-current", "page")
    expect(page.locator(".t-banner, .backfilled, .error")).to_have_count(0)
    expect(page.locator(".t-list-day")).to_have_text(
        f"{days[-1]} 收盤後的清單，{md(after(days[-1]))} 開盤用。候選池 500 檔，"
        "有綜合分數 480 檔；技術分數模型訓練到 2026-09-15。"
    )
    for text in (
        "隔天停牌或開盤漲停的會跳過",
        "以成交紀錄為準",
        "不會自動賣",
        "還沒扣成本",
        "收盤資料進來前還是除權息前的價位",
    ):
        expect(view).to_contain_text(text)


def test_the_record_shows_both_books_the_index_and_how_far_it_is(
    page: Page, live_server: LiveServer, days: list[date]
) -> None:
    full_day(days)
    add_trade(days[-4], days[-3], "9905", **left(days[-2], "stop", net_discounted=-0.0312))

    visit(page, live_server)

    live = page.locator("#technical-live")
    expect(live.locator(".t-progress")).to_have_text(
        f"第 3／60 個訊號日，從 {days[-3]} 起。還不到 60 天，數字不能下結論。"
    )
    table = live.locator(".t-results")
    expect(table.locator("thead th")).to_have_text(["", "折扣加滑價", "全額", "大盤含息"])
    expect(table.locator("tbody tr").nth(0).locator("td")).to_have_text(["+5.0%", "+3.0%", "−5.0%"])
    expect(table.locator("tbody tr").nth(1).locator("td")).to_have_text(["−2.0%", "−3.0%", "−5.9%"])
    more = live.locator("#technical-live-more")
    expect(more.locator(".t-more")).to_be_hidden()
    more.locator("> summary").click()
    expect(more.locator(".t-more")).to_contain_text("1／4 檔")
    expect(more.locator(".t-more")).to_contain_text("−3.12%")
    for line in ("discounted", "full", "index"):
        expect(live.locator(f"path.line-{line}")).to_have_count(1)
    more.locator("details summary").click()
    expect(more.locator("details tbody tr").first).to_have_text(f"{days[-1]}1.05001.03000.9500")


def test_an_index_close_that_is_not_in_yet_is_said_and_not_compared(
    page: Page, live_server: LiveServer, days: list[date]
) -> None:
    full_day(days)
    IndexDaily.objects.filter(date=days[-1]).delete()

    visit(page, live_server)

    live = page.locator("#technical-live")
    expect(live.locator(".t-results tbody tr").nth(0).locator("td")).to_have_text(
        ["+5.0%", "+3.0%", "—"]
    )
    expect(live.locator(".t-index-note")).to_have_text(
        f"大盤含息 {md(days[-1])} 的收盤還沒進來，報酬與回撤先不顯示，免得和帳本比到不同天。"
    )


def test_an_index_without_its_first_close_says_why_the_column_is_blank(
    page: Page, live_server: LiveServer, days: list[date]
) -> None:
    full_day(days)
    IndexDaily.objects.filter(date=days[-3]).delete()

    visit(page, live_server)

    expect(page.locator("#technical-live .t-index-note")).to_have_text(
        f"大盤含息在 {md(days[-3])} 沒有收盤，沒有起點可以比，這一欄先不顯示。"
    )


def test_past_the_sample_the_record_says_it_is_full(
    page: Page, live_server: LiveServer, days: list[date]
) -> None:
    full_day(days)

    def later(route: Route) -> None:
        body = route.fetch().json()
        body["data"]["live"]["signal_days"] = 61
        route.fulfill(status=200, content_type="application/json", body=json.dumps(body))

    page.route("**/api/technical/performance*", later)

    visit(page, live_server)

    expect(page.locator("#technical-live .t-progress")).to_have_text(
        f"已滿 60 個訊號日，目前第 61 個，從 {days[-3]} 起。"
    )


def test_the_backtest_stands_apart_with_both_runs_and_its_warnings(
    page: Page, live_server: LiveServer, days: list[date]
) -> None:
    visit(page, live_server)

    view = page.locator("#view-technical")
    block = page.locator("#technical-backtest")
    expect(block.locator(".t-headline")).to_have_text(
        "折扣加滑價那本年化 +26.4%，最大回撤 −29.2%；同期大盤含息 +16.6%，最大回撤 −28.6%；"
        "2019、2023、2024 年輸給大盤。（第一次，兩次裡年化較低的那次）"
    )
    expect(view.locator(".t-warning")).to_be_visible()
    for part in ("runs", "tags", "sources"):
        expect(page.locator(f"#technical-{part}")).not_to_have_attribute("open", "")
        page.locator(f"#technical-{part} > summary").click()
    table = block.locator(".t-backtest")
    expect(table.locator("tbody tr").nth(0).locator("td")).to_have_text(
        ["+26.4%", "+34.6%", "+30.1%", "+38.5%", "+16.6%"]
    )
    expect(table.locator("tbody tr").nth(5).locator("td")).to_have_text(
        ["+16.0%輸", "+22.9%輸", "+23.4%輸", "+30.6%", "+28.9%"]
    )
    tag = block.locator(".t-tagstats tbody tr").first
    expect(tag).to_have_text("急跌長黑3,64674955.7%+1.27%+1.38%+0.79%")
    for text in (
        "這段期間就是挑規則用的期間",
        "約 4,400 種組合",
        "不能當成上線後的預期報酬",
        "同一段行情，不是兩份獨立的證據",
        "不能說平台的分數比較好",
        "才是標籤自己的貢獻",
        "不是清單或帳本的成績",
    ):
        expect(view).to_contain_text(text)
    expect(page.locator("#technical-live")).not_to_contain_text("26.4%")


def test_each_holding_says_what_the_next_open_does(
    page: Page, live_server: LiveServer, days: list[date]
) -> None:
    full_day(days)
    trade = md(after(days[-1]))
    check = md(after(after(days[-1])))

    visit(page, live_server)

    holdings = page.locator("#technical-holdings")
    expect(holdings.locator(".t-next")).to_have_text(
        [
            f"續抱，下次檢查 {check}",
            f"續抱，下次檢查最早 {check}",
            f"{trade} 開盤賣：碰到停損但當天賣不掉，{md(days[-1])} 起待賣",
            f"{trade} 開盤賣：滿 20 日",
        ]
    )
    expect(holdings.locator(".t-card").nth(0)).to_contain_text("+10.0%")
    expect(holdings.locator(".t-card").nth(0).locator(".only")).to_have_count(0)
    expect(holdings.locator(".t-card").nth(1).locator(".only")).to_have_text("全額那本沒有")
    expect(holdings.locator(".full-only")).to_have_text("全額那本另外持有：9905 —。")
    expect(holdings.locator(".t-card").nth(0)).to_contain_text("最晚")
    expect(holdings.locator(".t-card").nth(0)).to_contain_text(f"{md(days[-1])} 收盤 110.00")
    expect(holdings.locator(".t-card").nth(3)).not_to_contain_text("最晚")
    expect(holdings.locator(".t-card").nth(0).locator("svg.t-candles .bar")).to_have_count(30)
    expect(holdings.locator(".t-card").nth(0).locator("line.lv-entry_price")).to_have_count(1)
    assert page.evaluate("window.__xss") is None


def test_each_candidate_shows_its_levels_and_which_pool_ranked_it(
    page: Page, live_server: LiveServer, days: list[date]
) -> None:
    full_day(days)

    visit(page, live_server)

    first = page.locator("#technical-candidates .t-card").first
    expect(first).to_contain_text("候補 1")
    expect(first.locator(".held")).to_have_text("持有中")
    expect(first).to_contain_text("急跌長黑")
    expect(first.locator(".t-score")).to_have_text("綜合分數 95.0")
    expect(first.locator(".t-levels")).to_contain_text("104.00 −5.5%")
    expect(first.locator(".t-levels")).to_contain_text("122.00 +10.9%")
    expect(first.locator(".t-levels")).to_contain_text(f"95.00 {md(days[-20])}")
    expect(first).to_contain_text("平台在全部可交易股票內 97.0%")
    trade = after(days[-1])
    check = TradingDays.from_db().shift(trade, 5)
    expect(first).not_to_contain_text("買進的話")
    second = page.locator("#technical-candidates .t-card").nth(1)
    expect(second).to_contain_text(f"{md(trade)} 買進的話，第一次檢查 {md(check)}。")
    expect(second).to_contain_text("沒有 K 線資料")
    expect(page.locator("#view-technical")).not_to_contain_text("風險報酬")


def test_a_trade_day_closed_after_the_list_is_not_named_as_the_open(
    page: Page, live_server: LiveServer, days: list[date]
) -> None:
    full_day(days)
    listed = after(days[-1])
    TradingCalendar.objects.filter(date=listed).update(is_trading_day=False)
    actual = after(listed)

    visit(page, live_server)

    expect(page.locator(".t-list-day")).to_contain_text(f"{md(actual)} 開盤用")
    expect(page.locator("#technical-holdings .t-next.sell").first).to_contain_text(
        f"{md(actual)} 開盤賣"
    )
    expect(page.locator("#technical-candidates .t-card").nth(1)).to_contain_text(
        f"{md(actual)} 買進的話"
    )


@pytest.mark.parametrize("width", [390, 1360])
def test_the_jumps_bring_each_list_into_view_and_keep_the_page(
    page: Page, live_server: LiveServer, days: list[date], width: int
) -> None:
    full_day(days)
    page.set_viewport_size({"width": width, "height": 600})
    visit(page, live_server)
    jumps = page.get_by_role("navigation", name="跳到")
    expect(jumps).to_be_in_viewport()

    for name in ("持有中", "候選清單"):
        heading = page.locator("#view-technical").get_by_role("heading", name=name)
        page.evaluate("window.scrollTo(0, 0)")
        expect(heading).not_to_be_in_viewport()

        jumps.get_by_role("button", name=name).click()

        expect(heading).to_be_in_viewport()
        expect(heading).to_be_focused()
        assert page.url.endswith("#technical")


def test_picking_a_day_shows_that_day_and_latest_returns(
    page: Page, live_server: LiveServer, days: list[date]
) -> None:
    full_day(days)
    visit(page, live_server)
    gone = days[-10]

    page.locator("#technical-date").fill(days[-2].isoformat())
    expect(page.locator(".t-list-day")).to_contain_text(days[-2].isoformat())
    expect(page.locator("#technical-holdings")).to_contain_text("目前沒有持有的股票")

    page.locator("#technical-date").fill(gone.isoformat())
    expect(page.locator(".t-banner")).to_have_text(f"{md(gone)} 沒有清單。")

    page.locator("#technical-latest").click()
    expect(page.locator(".t-list-day")).to_contain_text(days[-1].isoformat())
    expect(page.locator(".t-banner")).to_have_count(0)


def test_before_the_first_signal_day_the_page_says_it_has_not_started(
    page: Page, live_server: LiveServer, days: list[date]
) -> None:
    visit(page, live_server)

    expect(page.locator(".t-banner")).to_have_text("還沒上線：技術分數的模型還沒建立。")
    expect(page.locator("#technical-live")).to_contain_text("還沒有上線後的成績")

    first = after(after(days[-1]))
    add_model(first)
    page.reload()
    expect(page.locator(".t-banner")).to_contain_text(f"第一個訊號日是 {first}")


def test_a_failed_morning_keeps_the_last_list_and_never_prints_the_raw_error(
    page: Page, live_server: LiveServer, days: list[date]
) -> None:
    add_model(days[-3])
    add_lists(days[-2], days[-1], [keep("9901", after(days[-1]))])
    add_trade(days[-4], days[-3], "9901")
    for check in (LIST_CHECK, FIT_CHECK):
        DataQualityLog.objects.create(
            date=days[-1],
            check_name=check,
            severity="warning",
            detail={"reason": "timeout", "failed": days[-2].isoformat(), "error": "at /srv/x.py"},
        )

    visit(page, live_server)

    expect(page.locator(".t-banner.failed")).to_have_text(
        f"{md(days[-1])} 的清單沒有寫成：跑太久，超過時間上限。"
        f"補跑停在 {md(days[-2])}，那天寫成後才會接著寫後面的日子。"
        "下一個早上會再試。下面是上一份成功的清單"
        f"（{md(days[-2])} 收盤後，{md(days[-1])} 開盤用）。"
    )
    expect(page.locator("#technical-holdings .t-card")).to_have_count(1)
    page.goto(f"{live_server.url}/#models")
    expect(page.locator("#model-checks")).to_contain_text("技術選股清單")
    expect(page.locator("#model-checks")).to_contain_text("技術分數模型重訓")
    expect(page.locator("body")).not_to_contain_text("/srv/x.py")


@pytest.mark.parametrize(
    ("check", "severity", "detail", "dot", "text"),
    [
        (LIST_CHECK, "warning", {"reason": "started", "ends_by": LATER}, "idle", "執行中"),
        (FIT_CHECK, "warning", {"reason": "started", "ends_by": LATER}, "idle", "執行中"),
        (
            LIST_CHECK,
            "warning",
            {"reason": "started", "ends_by": "2026-01-01T08:00:00+08:00", "alerted": True},
            "warn",
            "執行中斷，沒有記下結果。清單有沒有寫成，看技術選股頁；下一次執行會更新這筆紀錄。",
        ),
        (
            FIT_CHECK,
            "warning",
            {"reason": "started", "ends_by": "2026-01-01T08:00:00+08:00"},
            "warn",
            "執行中斷，沒有記下結果。新模型有沒有換上，看技術選股頁的模型訓練日。",
        ),
        (
            LIST_CHECK,
            "warning",
            {"reason": "error", "failed": "2026-01-05", "error": "at /srv/x.py"},
            "warn",
            "沒有完成：發生未預期的錯誤。補跑停在 1/5，那天寫成後才會接著寫後面的日子。"
            "下一個早上會再試。",
        ),
        (
            LIST_CHECK,
            "warning",
            {
                "reason": "prices_incomplete",
                "failed": "2026-01-05",
                "missing": ["tpex.daily_price", "tpex.dividend_event", "else"],
            },
            "warn",
            "沒有完成：那天的行情還沒到齊（上櫃日行情、上櫃除權息）。"
            "補跑停在 1/5，那天寫成後才會接著寫後面的日子。下一個早上會再試。",
        ),
        (
            LIST_CHECK,
            "info",
            {"notes": [{"pool": 1500, "scored": 1480}], "backfilled": True, "seconds": None},
            "",
            "完成，候選池 1,500 檔，有綜合分數 1,480 檔，開盤後才補記",
        ),
        (
            LIST_CHECK,
            "info",
            {"notes": [{"pool": 500, "scored": 480}], "backfilled": False, "seconds": 41.26},
            "",
            "完成，候選池 500 檔，有綜合分數 480 檔，41.3 秒",
        ),
        (
            FIT_CHECK,
            "info",
            {"first_signal": "2026-11-03", "seconds": 60.0},
            "",
            "完成，新模型從 2026-11-03 起使用，60.0 秒",
        ),
        (
            FIT_CHECK,
            "warning",
            {"reason": "refused", "failed": "2026-01-05"},
            "warn",
            "新模型沒通過機械檢查，當月不再試，沿用舊模型。",
        ),
        (
            FIT_CHECK,
            "warning",
            {"reason": "lock_busy", "failed": "2026-01-05"},
            "warn",
            "沒有完成：其他研究工作正在跑，這次讓開。"
            "沿用舊模型；還在當月前 5 個交易日內的話，下一個早上會再試。",
        ),
        (
            FIT_CHECK,
            "warning",
            {"reason": "skipped", "failed": "2026-01-05"},
            "warn",
            "當月前 5 個交易日都沒完成，當月不再試，沿用舊模型。",
        ),
    ],
)
def test_the_model_page_says_how_a_technical_run_went(
    page: Page,
    live_server: LiveServer,
    seeded: Seed,
    check: str,
    severity: str,
    detail: dict[str, object],
    dot: str,
    text: str,
) -> None:
    DataQualityLog.objects.create(
        date=seeded.last_session, check_name=check, severity=severity, detail=detail
    )

    page.goto(f"{live_server.url}/#models")

    row = page.locator("#model-checks .check", has_text=CHECK_NAMES[check])
    expect(row.locator(".muted.small")).to_have_text(text)
    expect(row.locator("i")).to_have_class(dot)
    expect(row).not_to_contain_text("/srv/x.py")


def test_the_model_page_shows_the_newest_list_day_and_not_the_last_row_written(
    page: Page, live_server: LiveServer, seeded: Seed
) -> None:
    for day, severity, detail in (
        (seeded.sessions[-1], "warning", {"reason": "started", "ends_by": LATER}),
        (seeded.sessions[-2], "info", {"notes": [], "backfilled": True, "seconds": 5.0}),
    ):
        DataQualityLog.objects.create(
            date=day, check_name=LIST_CHECK, severity=severity, detail=detail
        )

    page.goto(f"{live_server.url}/#models")

    row = page.locator("#model-checks .check", has_text=CHECK_NAMES[LIST_CHECK])
    expect(row).to_have_count(1)
    expect(row.locator(".muted.small")).to_have_text("執行中")


def answer(page: Page, **data: object) -> None:
    """Serve the signals endpoint from the given fields over an empty not-started day."""
    base: dict[str, object] = {
        "state": "ok",
        "reason": None,
        "failed_on": None,
        "failed_step": None,
        "expected_date": "2026-10-30",
        "starts_on": "2026-10-01",
        "signal_date": None,
        "trade_date": None,
        "pool_count": None,
        "scored_count": None,
        "backfilled": None,
        "model": None,
        "plan": None,
        "compared": None,
        "candidates": [],
        "holdings": [],
        "full_only": [],
    }

    def fulfil(route: Route) -> None:
        body = {"success": True, "data": {**base, **data}, "error": None, "meta": {}}
        route.fulfill(status=200, content_type="application/json", body=json.dumps(body))

    page.route("**/api/technical/signals*", fulfil)


LISTED = {
    "signal_date": "2026-10-30",
    "trade_date": "2026-11-02",
    "pool_count": 570,
    "scored_count": 0,
    "backfilled": False,
}


@pytest.mark.parametrize(
    ("data", "text"),
    [
        (
            {"state": "empty", **LISTED},
            "10/30 平台沒有 5 日預測，11/2 不買也不檢查；停損與滿 20 日照常。",
        ),
        (
            {"state": "empty", **LISTED, "pool_count": 0},
            "10/30 沒有符合條件的候選股，11/2 不買也不檢查；停損與滿 20 日照常。",
        ),
        (
            {"state": "running", "reason": "started"},
            "10/30 的清單正在產生，完成後會更新。還沒有任何一份清單。",
        ),
        (
            {"state": "running"},
            "10/30 的清單還沒開始寫，等今天早上的工作跑到這一步。還沒有任何一份清單。",
        ),
        (
            {"state": "failed", "reason": "morning", "failed_step": "predict"},
            "10/30 的清單沒有寫成：早上流程沒跑完，停在「產出預測」。"
            "下一個早上會再試。還沒有任何一份清單。",
        ),
        (
            {"state": "failed", "reason": "late", "failed_on": "2026-10-30"},
            "10/30 的清單沒有寫成：輪到時已經太晚，沒有開始。"
            "下一個早上會再試。還沒有任何一份清單。",
        ),
        (
            {
                "state": "failed",
                "reason": "prices_incomplete",
                "failed_on": "2026-10-28",
                "missing": ["missing_values.daily_price"],
            },
            "10/30 的清單沒有寫成：那天的行情還沒到齊（有一個市場過半股票沒有價格）。"
            "補跑停在 10/28，那天寫成後才會接著寫後面的日子。"
            "下一個早上會再試。還沒有任何一份清單。",
        ),
        (
            {"state": "failed", "reason": "never_seen"},
            "10/30 的清單沒有寫成：發生未預期的錯誤。下一個早上會再試。還沒有任何一份清單。",
        ),
        (
            {"state": "stale"},
            "10/30 的清單過期未寫入，也沒有執行紀錄。還沒有任何一份清單。",
        ),
        (
            {"state": "stale", "reason": "list_missing"},
            "10/30 有完成紀錄，但找不到清單。還沒有任何一份清單。",
        ),
    ],
)
def test_each_state_says_its_own_words(
    page: Page, live_server: LiveServer, seeded: Seed, data: dict[str, object], text: str
) -> None:
    answer(page, **data)

    visit(page, live_server)

    expect(page.locator(".t-banner")).to_have_text(text)


def test_a_backfilled_list_says_so(page: Page, live_server: LiveServer, seeded: Seed) -> None:
    answer(page, **{**LISTED, "backfilled": True, "scored_count": 480})

    visit(page, live_server)

    expect(page.locator(".backfilled")).to_have_text("這份清單過了原訂的開盤時間才補記，算法相同。")


def test_a_failed_read_shows_an_error_and_keeps_the_record(
    page: Page, live_server: LiveServer, days: list[date]
) -> None:
    full_day(days)
    page.route("**/api/technical/signals*", lambda route: route.abort())

    visit(page, live_server)

    expect(page.locator("#technical-state .error")).to_have_text("無法連線到伺服器。")
    expect(page.locator("#technical-live .t-table").first).to_be_visible()


def test_the_page_fits_a_phone_without_a_sideways_scroll(
    page: Page, live_server: LiveServer, days: list[date]
) -> None:
    full_day(days)
    page.set_viewport_size({"width": 390, "height": 844})

    visit(page, live_server)

    expect(page.locator("#technical-holdings .t-card")).to_have_count(4)
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def test_the_stock_page_tells_the_holding_and_how_each_past_trade_left(
    page: Page, live_server: LiveServer, days: list[date]
) -> None:
    full_day(days)
    net = {"net_discounted": -0.0712, "net_full": None}
    add_trade(
        days[-9], days[-8], "9901", spent_full=None, **left(days[-6], "stop", waited=2, **net)
    )
    add_trade(days[-15], days[-14], "9901", **left(days[-12], "delisted", exit_price=None))

    page.goto(f"{live_server.url}/#stock-9901")

    block = page.locator("#stock-technical")
    trade = after(days[-1])
    expect(block.locator(".t-stock-now")).to_have_text(
        f"折扣加滑價那本持有中（{md(days[-2])} 進場，未扣成本報酬 +10.0%）："
        f"續抱，下次檢查 {md(after(trade))}。"
        f"在 {md(days[-1])} 的候選清單，候補 1，綜合分數 95.0。"
    )
    rows = block.locator("tbody tr")
    expect(rows).to_have_count(2)
    expect(rows.nth(0)).to_contain_text(
        "待賣 2 個交易日後賣出（原因：停損），用當天開盤價，不是停損價"
    )
    expect(rows.nth(0).locator("td").nth(4)).to_have_text("−7.12%")
    expect(rows.nth(0).locator("td").nth(5)).to_have_text("沒有買")
    expect(rows.nth(1)).to_contain_text("下市，依最後收盤價結算，沒有出場價")
    expect(rows.nth(1).locator("td").nth(2)).to_have_text("—")
    expect(block).to_contain_text("不能直接相除")


def test_a_stock_the_list_never_touched_has_no_block(
    page: Page, live_server: LiveServer, days: list[date]
) -> None:
    with page.expect_response("**/api/stocks/9902/technical"):
        page.goto(f"{live_server.url}/#stock-9902")

    expect(page.locator("#history")).to_be_visible()
    expect(page.locator("#stock-technical")).to_be_hidden()

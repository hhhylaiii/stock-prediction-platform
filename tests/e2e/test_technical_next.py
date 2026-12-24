"""The block on top of the technical page: the next open's actions and the first eight."""

from datetime import date

import pytest
from playwright.sync_api import Locator, Page, expect
from pytest_django.live_server_helper import LiveServer

from apps.etl.models import DataQualityLog
from apps.research.technical.tasks import LIST_CHECK
from tests.api.conftest import add_bars, add_stock
from tests.e2e.conftest import XSS_NAME
from tests.e2e.test_holding_page import after, md
from tests.e2e.test_technical_page import days as days
from tests.e2e.test_technical_page import visit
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

POOL = [str(9910 + n) for n in range(12)]
HELD = [str(9940 + n) for n in range(10)]


@pytest.fixture
def pool(days: list[date]) -> list[date]:
    """Twelve candidates and ten more names, the first of them with a hostile name."""
    for stock in (*POOL, *HELD):
        add_stock(stock, XSS_NAME if stock == POOL[0] else f"名{stock}")
        add_bars(stock, days[-3:], [100.0] * 3)
    add_model(days[-3])
    return days


def rank(day: date, stocks: list[str]) -> None:
    for order, stock in enumerate(stocks, start=1):
        add_signal(day, stock, order)


def hold(day: date, entry: date, *stocks: str) -> None:
    for stock in stocks:
        add_trade(day, entry, stock)


def two_days(days: list[date], kept: list[str], sold: list[str]) -> None:
    """Two lists: yesterday's first eight, then today's one place on, with the given holdings."""
    day, trade = days[-1], after(days[-1])
    add_lists(days[-2], day)
    rank(days[-2], [*POOL[1:9], POOL[0]])
    actions = [*(keep(s, after(trade)) for s in kept), *(sell(s, "cap") for s in sold)]
    add_lists(day, trade, actions)
    rank(day, POOL)
    hold(days[-3], days[-2], *kept, *sold)


def said(page: Page, name: str) -> Locator:
    return page.locator(f"#technical-next .t-do.{name} dd")


def marks(page: Page) -> list[str]:
    rows = page.locator("#technical-next .t-top li").all()
    return [" ".join(row.locator(".t-mark").all_inner_texts()) for row in rows]


def cards(page: Page) -> Locator:
    return page.locator("#technical-candidates .t-card")


def test_the_top_block_says_who_is_bought_sold_and_next_in_line(
    page: Page, live_server: LiveServer, pool: list[date]
) -> None:
    """One slot is free after the sale; the sold stock leads the list and is bought back."""
    two_days(pool, kept=[*HELD[:8], POOL[2]], sold=[POOL[0]])

    visit(page, live_server)

    block = page.locator("#technical-next")
    day, trade = md(pool[-1]), md(after(pool[-1]))
    expect(block.locator("h2")).to_have_text(f"下一個交易日：{day} 收盤的資料，{trade} 開盤用")
    expect(block.locator(".t-do.buys dt")).to_have_text("預計買進空位 1 個")
    expect(said(page, "buys")).to_contain_text("候補 1，賣出後同一天買回")
    expect(said(page, "sells").locator("li")).to_have_count(1)
    expect(said(page, "sells")).to_contain_text("滿 20 日")
    expect(said(page, "backups").locator(".t-name .muted")).to_have_text([POOL[1], *POOL[3:10]])
    expect(said(page, "backups")).not_to_contain_text("前面要有")
    expect(block.locator(".t-caveat")).to_contain_text("可能多買，每天仍最多 2 檔")
    expect(block.locator(".t-caveat")).to_contain_text("盤中碰到停損也會賣")
    assert marks(page) == ["新進榜 預計買進 持有中", "遞補", "持有中", *["遞補"] * 5]
    expect(block.locator(".t-full-plan, .t-filled, .t-unbooked, .t-late, .t-old")).to_have_count(0)
    assert page.evaluate("window.__xss") is None


def test_a_full_book_buys_nothing_and_the_first_eight_still_show(
    page: Page, live_server: LiveServer, pool: list[date]
) -> None:
    two_days(pool, kept=HELD, sold=[])

    visit(page, live_server)

    expect(said(page, "buys")).to_have_text("不買，10 個部位已滿")
    expect(said(page, "sells")).to_have_text("沒有")
    expect(page.locator("#technical-next .t-do.backups")).to_have_count(0)
    assert marks(page) == ["新進榜 這次不買", *["這次不買"] * 7]
    expect(page.locator(".t-compared")).to_contain_text("前 8 名每天都會有，不代表每天都該買")
    expect(page.locator(".t-compared")).to_contain_text(f"和 {md(pool[-2])} 收盤的前 8 名比，")


def test_a_backup_behind_a_holding_says_how_many_must_fail(
    page: Page, live_server: LiveServer, pool: list[date]
) -> None:
    two_days(pool, kept=[*POOL[:6], POOL[8]], sold=[])

    visit(page, live_server)

    expect(said(page, "backups").locator("li")).to_have_count(1)
    expect(said(page, "backups")).to_contain_text("候補 10，前面要有 2 檔不能買")


def test_the_filters_narrow_the_cards_and_a_new_day_clears_them(
    page: Page, live_server: LiveServer, pool: list[date]
) -> None:
    two_days(pool, kept=HELD[:8], sold=[])
    visit(page, live_server)
    expect(cards(page)).to_have_count(10)
    chosen = page.locator('.t-filter [aria-pressed="true"]')

    page.get_by_role("button", name="預計買進").click()
    expect(cards(page).locator(".t-name .muted")).to_have_text(POOL[:2])
    expect(chosen).to_be_focused()

    page.get_by_role("button", name="新進榜").click()
    expect(cards(page).locator(".t-name .muted")).to_have_text(POOL[:1])
    expect(cards(page).locator(".t-mark")).to_have_text(["新進榜", "預計買進"])

    page.locator("#technical-date").fill(pool[-2].isoformat())
    expect(page.locator(".t-list-day")).to_contain_text(pool[-2].isoformat())
    expect(chosen).to_have_text("全部")
    expect(cards(page)).to_have_count(9)
    page.get_by_role("button", name="新進榜").click()
    expect(page.locator("#technical-candidates .placeholder")).to_have_text(
        "這是第一份有分數的清單，不標新進榜。"
    )


def test_a_filter_without_a_buy_says_why(
    page: Page, live_server: LiveServer, pool: list[date]
) -> None:
    two_days(pool, kept=HELD, sold=[])
    visit(page, live_server)

    page.get_by_role("button", name="預計買進").click()

    expect(cards(page)).to_have_count(0)
    expect(page.locator("#technical-candidates .placeholder")).to_have_text("不買，10 個部位已滿。")


def test_a_booked_day_adds_what_was_done(
    page: Page, live_server: LiveServer, pool: list[date]
) -> None:
    """The first list has no day before it; every way out has its own words."""
    day, trade = pool[-2], pool[-1]
    add_lists(day, trade, [keep(stock, after(trade)) for stock in HELD[:4]])
    rank(day, POOL)
    add_fills(day, trade, 1.0, 1.0)
    ways: list[tuple[str, dict[str, object]]] = [
        ("stop", {}),
        ("gap", {}),
        ("stop", {"waited": 2}),
        ("delisted", {"waited": 4, "exit_price": None}),
    ]
    for stock, (reason, changes) in zip(HELD, ways, strict=False):
        add_trade(pool[-3], day, stock, **left(trade, reason, **changes))
    add_trade(day, trade, POOL[0])
    add_trade(day, trade, POOL[2])

    visit(page, live_server)
    page.locator("#technical-date").fill(day.isoformat())

    block = page.locator("#technical-next")
    expect(block.locator("h2")).to_have_text(
        f"{md(day)} 收盤的資料，{md(trade)} 開盤用（這個開盤已經過了）"
    )
    expect(block.locator(".t-do.bought dt")).to_have_text(f"實際買進{md(trade)} 已記帳")
    expect(said(page, "bought").locator(".t-name .muted")).to_have_text([POOL[0], POOL[2]])
    expect(said(page, "sold").locator("li .faint")).to_have_text(
        [
            "盤中碰到停損",
            "開盤跌破停損",
            "待賣 2 個交易日後在開盤賣出，原因：碰到停損",
            "下市，依最後收盤價結算",
        ]
    )
    expect(block.locator(".t-do.buys dt")).to_have_text("預計買進空位 6 個，每天最多買 2 檔")
    expect(block.locator(".t-compared")).to_contain_text("這是第一份有分數的清單，沒有更早的可以比")


def test_an_open_that_passed_is_not_booked_until_the_next_morning(
    page: Page, live_server: LiveServer, pool: list[date]
) -> None:
    add_lists(pool[-2], pool[-1])
    rank(pool[-2], POOL)

    visit(page, live_server)
    page.locator("#technical-date").fill(pool[-2].isoformat())

    expect(page.locator(".t-unbooked")).to_have_text(
        "這個開盤已經過了，實際買賣要等下一個早上記帳。"
    )
    expect(page.locator(".t-filled")).to_have_count(0)


def test_a_day_without_scores_buys_nothing_and_still_sells(
    page: Page, live_server: LiveServer, pool: list[date]
) -> None:
    trade = after(pool[-1])
    add_lists(pool[-1], trade, [sell(HELD[0], "stop", pool[-1])], scored=0, backfilled=True)
    hold(pool[-3], pool[-2], HELD[0])

    visit(page, live_server)

    expect(said(page, "buys")).to_have_text("不買，這天沒有分數")
    expect(said(page, "sells")).to_contain_text(
        f"等待賣出，碰到停損但賣不掉，{md(pool[-1])} 起待賣"
    )
    expect(page.locator("#technical-next")).to_contain_text("這天沒有分數，沒有前 8 名")
    expect(page.locator(".t-late")).to_have_text("這是補記的清單，開盤前沒有這份清單。")


def test_the_two_books_apart_are_told_apart(
    page: Page, live_server: LiveServer, pool: list[date]
) -> None:
    trade = after(pool[-1])
    main = [keep(stock, after(trade)) for stock in HELD]
    add_lists(pool[-1], trade, main, [*main[:9], sell(HELD[9], "stop", pool[-1])])
    rank(pool[-1], POOL[1:])
    hold(pool[-3], pool[-2], *HELD)

    visit(page, live_server)

    expect(page.locator(".t-full-plan")).to_have_text(
        f"全額那本預計不同：買進 {POOL[1]} 名{POOL[1]}；賣出 {HELD[9]} 名{HELD[9]}。"
    )


def test_an_old_list_is_never_told_as_the_next_open(
    page: Page, live_server: LiveServer, pool: list[date]
) -> None:
    add_lists(pool[-2], pool[-1], [sell(HELD[0], "cap")])
    rank(pool[-2], POOL)
    hold(pool[-4], pool[-3], HELD[0])
    DataQualityLog.objects.create(
        date=pool[-1], check_name=LIST_CHECK, severity="warning", detail={"reason": "timeout"}
    )

    visit(page, live_server)

    block, day = page.locator("#technical-next"), md(pool[-1])
    expect(block.locator("h2")).to_have_text(f"{day} 收盤的清單還沒有寫好")
    expect(block.locator(".t-none")).to_have_text(f"{day} 的清單還沒有寫好，還不知道會買賣什麼。")
    expect(block.locator(".t-old")).to_have_text(
        f"下面是舊的：{md(pool[-2])} 收盤的資料，{day} 開盤用。"
    )
    expect(block.locator(".t-plan")).to_have_count(0)
    expect(block.locator(".t-top li")).to_have_count(8)
    assert marks(page) == [""] * 8
    expect(page.locator(".t-filter button")).to_have_text(["全部", "新進榜"])


def test_without_a_list_the_block_says_so(
    page: Page, live_server: LiveServer, days: list[date]
) -> None:
    visit(page, live_server)
    block = page.locator("#technical-next")
    expect(block).to_contain_text("第一份清單寫好後會列在這裡")

    page.locator("#technical-date").fill(days[-10].isoformat())
    expect(block).to_contain_text("這天沒有清單，沒有動作可以列")
    expect(block.locator(".t-top, .t-plan")).to_have_count(0)


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_the_block_fits_a_small_phone_in_both_themes(
    page: Page, live_server: LiveServer, pool: list[date], theme: str
) -> None:
    two_days(pool, kept=[*HELD[:8], POOL[2]], sold=[POOL[0]])
    page.set_viewport_size({"width": 375, "height": 812})
    page.add_init_script(f"localStorage.setItem('twp-prefs', JSON.stringify({{theme: '{theme}'}}))")

    visit(page, live_server)

    expect(page.locator("#technical-next .t-top li")).to_have_count(8)
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")

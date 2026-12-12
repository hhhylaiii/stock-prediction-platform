import itertools
import json
import math
from datetime import date, timedelta

import pytest
from playwright.sync_api import Locator, Page, expect
from pytest_django.live_server_helper import LiveServer

from tests.api.conftest import add_bars, add_stock
from tests.e2e.conftest import Seed
from tests.e2e.test_stock_chart import chart, chart_box, open_tech

pytestmark = pytest.mark.e2e

COUNT = 80
SPREAD = 2.0
TOLERANCE = 0.0051


def wave(n: int) -> float:
    """A drifting swing with a faster ripple, so the last bars both rise and fall."""
    return 100 + 8 * math.sin(n / 4) + 3 * math.sin(n * 1.7) + n * 0.15


@pytest.fixture
def closes(seeded: Seed) -> list[float]:
    """80 weekday bars of 2317 on a fixed wave; highs and lows sit 2 away."""
    days: list[date] = []
    day = seeded.last_session
    while len(days) < COUNT:
        if day.weekday() < 5:
            days.append(day)
        day -= timedelta(days=1)
    days.reverse()
    values = [round(wave(n), 2) for n in range(COUNT)]
    add_stock(stock_id="2317", name="鴻海", industry="其他電子業")
    add_bars("2317", days, values)
    return values


def moving_average(values: list[float], n: int) -> float:
    return sum(values[-n:]) / n


def stochastic(
    values: list[float], n: int = 9, k_span: int = 3, d_span: int = 3
) -> tuple[float, float]:
    """K and D seeded at 50 and smoothed by 1/3, with highs and lows SPREAD off each close."""
    k = d = 50.0
    for i in range(n - 1, len(values)):
        window = values[i - n + 1 : i + 1]
        high, low = max(window) + SPREAD, min(window) - SPREAD
        rsv = (values[i] - low) / (high - low) * 100
        k = ((k_span - 1) * k + rsv) / k_span
        d = ((d_span - 1) * d + k) / d_span
    return k, d


def wilder_rsi(values: list[float], n: int) -> float:
    changes = [b - a for a, b in itertools.pairwise(values)]
    gain = sum(max(c, 0) for c in changes[:n]) / n
    loss = sum(max(-c, 0) for c in changes[:n]) / n
    for c in changes[n:]:
        gain = (gain * (n - 1) + max(c, 0)) / n
        loss = (loss * (n - 1) + max(-c, 0)) / n
    return 100 - 100 / (1 + gain / loss)


def ema_seeded(values: list[float], n: int) -> list[float | None]:
    """EMA with weight 2/(n+1), seeded by the simple mean of its first n values."""
    out: list[float | None] = [None] * (n - 1)
    out.append(sum(values[:n]) / n)
    for value in values[n:]:
        previous = out[-1]
        assert previous is not None
        out.append((2 * value + (n - 1) * previous) / (n + 1))
    return out


def macd(values: list[float], fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[float, ...]:
    """DIF, its signal line seeded by the mean of the first DIFs, and the bar (DIF-signal)*2."""
    short, long = ema_seeded(values, fast), ema_seeded(values, slow)
    pairs = zip(short[slow - 1 :], long[slow - 1 :], strict=True)
    difs = [a - b for a, b in pairs if a is not None and b is not None]
    dea = sum(difs[:signal]) / signal
    for dif in difs[signal:]:
        dea = (2 * dif + (signal - 1) * dea) / (signal + 1)
    return difs[-1], dea, (difs[-1] - dea) * 2


def bollinger_upper(values: list[float], n: int, width: float) -> float:
    window = values[-n:]
    mid = sum(window) / n
    return mid + width * math.sqrt(sum((v - mid) ** 2 for v in window) / n)


def shown(page: Page, key: str) -> Locator:
    return page.locator(f'#tech-legend [data-key="{key}"] b')


def assert_close(page: Page, key: str, expected: float, tolerance: float = TOLERANCE) -> None:
    """Polls the legend, since indicators are recalculated after the change that asked for them."""
    value = None
    for _ in range(50):
        text = shown(page, key).inner_text() if shown(page, key).count() else "—"
        value = None if text == "—" else float(text.replace(",", ""))
        if value is not None and abs(value - expected) <= tolerance:
            return
        page.wait_for_timeout(40)
    raise AssertionError((key, value, expected))


def settings(page: Page) -> None:
    page.locator("#tech-ind summary").click()


def toggle(page: Page, name: str) -> None:
    page.locator(f"#tech-ind [data-ind={name}]").click()


def test_ma_and_volume_are_on_by_default_with_their_parameters(
    page: Page, live_server: LiveServer, closes: list[float]
) -> None:
    open_tech(page, live_server)

    expect(chart(page)).to_have_attribute("data-indicators", "MA:5/10/20/60,VOL:5/20")
    expect(page.locator("#tech-legend [data-legend]")).to_have_count(2)
    assert_close(page, "MA20", moving_average(closes, 20))
    assert_close(page, "MA60", moving_average(closes, 60))


def test_kd_and_rsi_match_their_textbook_formulas_on_the_last_bar(
    page: Page, live_server: LiveServer, closes: list[float]
) -> None:
    open_tech(page, live_server)
    settings(page)

    toggle(page, "KDJ")
    toggle(page, "RSI")

    k, d = stochastic(closes)
    expect(chart(page)).to_have_attribute(
        "data-indicators", "KDJ:9/3/3,MA:5/10/20/60,RSI:6/12,VOL:5/20"
    )
    assert_close(page, "K", k)
    assert_close(page, "D", d)
    assert_close(page, "RSI6", wilder_rsi(closes, 6))
    assert_close(page, "RSI12", wilder_rsi(closes, 12))
    expect(shown(page, "J")).to_have_count(0)
    expect(chart(page)).to_have_attribute("data-kd-lines", "2")


def test_macd_and_bollinger_match_their_textbook_formulas_on_the_last_bar(
    page: Page, live_server: LiveServer, closes: list[float]
) -> None:
    open_tech(page, live_server)
    settings(page)
    toggle(page, "MACD")
    toggle(page, "BOLL")
    width = page.locator("#tech-ind [data-param=BOLL][data-i='1']")

    width.fill("2.5")
    width.blur()

    dif, signal, bar = macd(closes)
    expect(chart(page)).to_have_attribute(
        "data-indicators", "BOLL:20/2.5,MA:5/10/20/60,MACD:12/26/9,VOL:5/20"
    )
    assert_close(page, "DIF", dif, 0.00051)
    assert_close(page, "MACD", signal, 0.00051)
    assert_close(page, "柱×2", bar, 0.00051)
    assert_close(page, "上軌", bollinger_upper(closes, 20, 2.5))
    width.fill("0.4")
    width.blur()
    expect(width).to_have_value("2.5")
    saved = json.loads(page.evaluate("localStorage.getItem('twp-chart-ind')"))
    assert saved["params"]["BOLL"] == [20, 2.5]


def test_toggles_parameters_and_j_are_saved_for_the_next_visit(
    page: Page, live_server: LiveServer, closes: list[float]
) -> None:
    open_tech(page, live_server)
    settings(page)

    toggle(page, "VOL")
    toggle(page, "KDJ")
    page.locator("#tech-kd-j").click()
    page.locator("#tech-ind [data-param=MA][data-i='2']").fill("15")
    page.locator("#tech-ind [data-param=MA][data-i='2']").press("Enter")
    page.locator("#tech-ind [data-param=MA][data-i='2']").blur()

    expect(chart(page)).to_have_attribute("data-indicators", "KDJ:9/3/3,MA:5/10/15/60")
    expect(chart(page)).to_have_attribute("data-kd-lines", "3")
    saved = json.loads(page.evaluate("localStorage.getItem('twp-chart-ind')"))
    assert saved["on"]["VOL"] is False
    assert saved["on"]["KDJ"] is True
    assert saved["j"] is True
    assert saved["params"]["MA"] == [5, 10, 15, 60]

    page.reload()

    expect(chart(page)).to_have_attribute("data-state", "ready")
    expect(chart(page)).to_have_attribute("data-indicators", "KDJ:9/3/3,MA:5/10/15/60")
    assert_close(page, "MA15", moving_average(closes, 15))
    expect(shown(page, "J")).to_have_count(1)
    expect(page.locator("#tech-ind [data-param=MA][data-i='2']")).to_have_value("15")
    expect(page.locator("#tech-ind [data-ind=VOL]")).not_to_be_checked()


def test_an_out_of_range_parameter_is_put_back(
    page: Page, live_server: LiveServer, closes: list[float]
) -> None:
    open_tech(page, live_server)
    settings(page)
    field = page.locator("#tech-ind [data-param=RSI][data-i='0']")

    for bad in ("0", "251", "2.5"):
        field.fill(bad)
        field.blur()
        expect(field).to_have_value("6")

    assert page.evaluate("localStorage.getItem('twp-chart-ind')") is None


def test_every_indicator_can_be_drawn_and_reset_restores_the_defaults(
    page: Page, live_server: LiveServer, closes: list[float]
) -> None:
    open_tech(page, live_server)
    settings(page)

    for name in ("EMA", "BOLL", "MACD", "KDJ", "RSI"):
        toggle(page, name)

    expect(chart(page)).to_have_attribute(
        "data-indicators",
        "BOLL:20/2,EMA:12/26,KDJ:9/3/3,MA:5/10/20/60,MACD:12/26/9,RSI:6/12,VOL:5/20",
    )
    for key in ("EMA12", "上軌", "DIF", "K", "RSI6"):
        expect(shown(page, key)).not_to_have_text("—")

    page.locator("#tech-ind-reset").click()

    expect(chart(page)).to_have_attribute("data-indicators", "MA:5/10/20/60,VOL:5/20")
    saved = json.loads(page.evaluate("localStorage.getItem('twp-chart-ind')"))
    assert saved["on"]["EMA"] is False
    expect(page.locator("#tech-ind [data-ind=EMA]")).not_to_be_checked()
    expect(page.locator("#tech-ind [data-ind=MA]")).to_be_checked()
    expect(page.locator("#tech-ind [data-param=MA][data-i='2']")).to_have_value("20")


def test_every_lower_pane_on_a_phone_leaves_the_price_pane_its_height(
    page: Page, live_server: LiveServer, closes: list[float]
) -> None:
    page.set_viewport_size({"width": 390, "height": 844})
    open_tech(page, live_server)
    alone = int(chart(page).get_attribute("data-main-height") or 0)
    settings(page)

    for name in ("MACD", "KDJ", "RSI"):
        toggle(page, name)

    expect(chart(page)).to_have_attribute(
        "data-indicators", "KDJ:9/3/3,MA:5/10/20/60,MACD:12/26/9,RSI:6/12,VOL:5/20"
    )
    assert alone >= 250
    expect(chart(page)).to_have_attribute("data-main-height", str(alone))


def test_a_damaged_setting_falls_back_to_the_defaults(
    page: Page, live_server: LiveServer, closes: list[float]
) -> None:
    page.goto(f"{live_server.url}/#stock-2317")
    page.evaluate(
        "localStorage.setItem('twp-chart-ind', JSON.stringify("
        "{on: {MA: 'yes', RSI: true}, params: {MA: [5, 0, 20, 60], RSI: [6, 12]}}))"
    )
    page.reload()

    page.get_by_role("tab", name="技術線圖").click()

    expect(chart(page)).to_have_attribute("data-state", "ready")
    expect(chart(page)).to_have_attribute("data-indicators", "MA:5/10/20/60,RSI:6/12,VOL:5/20")
    assert page.evaluate("TwpChart.loadInd('not json')")["on"]["MA"] is True


def test_the_legend_follows_the_crosshair(
    page: Page, live_server: LiveServer, closes: list[float]
) -> None:
    open_tech(page, live_server)
    last = shown(page, "MA5").inner_text()
    box = chart_box(page)

    page.mouse.move(box["x"] + box["width"] / 3, box["y"] + box["height"] / 3)

    expect(shown(page, "MA5")).not_to_have_text(last)
    page.mouse.move(box["x"] + box["width"] / 3, box["y"] - 40)
    expect(shown(page, "MA5")).to_have_text(last)

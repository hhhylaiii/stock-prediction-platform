from dataclasses import replace
from io import StringIO

import numpy as np
import pandas as pd
import pytest

from apps.market.models import DailyPrice
from apps.research.management.commands import technical_report
from apps.research.models import TechnicalSignal
from apps.research.technical.features import Values
from apps.research.technical.pool import pool_part, pool_rows
from apps.research.technical.signal_ic import SignalIC, signal_ic
from apps.research.universe import load_universe_panel
from tests.research.technical_market import Market, random_market, save, signals, with_dividends

pytestmark = pytest.mark.django_db
NAMES = 45
LOCKED, JUMPED, GONE = 3, 4, 5
TECH, BOTH = "technical score", "composite score"


def eventful(days: int = 40) -> Market:
    """Ex-dividend days, a halt over the exit, a stock locked down, one opened up, one delisted."""
    market = random_market(days, NAMES)
    halted = market.halted.copy()
    halted[10:14, 6] = True
    halted[8, 7] = True
    opens, highs, lows, closes = (
        getattr(market, name).copy() for name in ("opens", "highs", "lows", "closes")
    )
    for at in (9, 10):
        floor = np.ceil(round(closes[at - 1, LOCKED], 2) * 0.9 * 100) / 100
        for grid in (opens, highs, lows, closes):
            grid[at, LOCKED] = floor
    for at in (1, 5):
        top = closes[at - 1, JUMPED] * 1.1
        opens[at, JUMPED] = highs[at, JUMPED] = closes[at, JUMPED] = top
    halted[:6, JUMPED] = halted[7:12, LOCKED] = False
    changed = replace(
        market, opens=opens, highs=highs, lows=lows, closes=closes, halted=halted, delist={GONE: 15}
    )
    return with_dividends(changed, {(7, 11): 0.9, (12, 20): 0.95})


def list_days(market: Market, days: int, blank: int | None = None) -> None:
    """Stored pools with varied scores; the composite of one stock in seven is missing."""
    rng = np.random.default_rng(8)
    for at in range(days):
        rows = signals(market, at)
        for row in rows:
            row.tech_score = float(rng.normal())
            if at == blank or int(row.stock_id) % 7 == 0:
                row.platform_pct = row.pct_sum = row.rank_pct = row.buy_order = None
        TechnicalSignal.objects.bulk_create(rows)


def outcome(path: list[DailyPrice | None]) -> float | None:
    """One purchase from twelve days of bars; steps stay under 9.5%, so more is at the limit."""
    bars = [
        None
        if bar is None
        else [float(v or 0) * float(bar.adj_factor) for v in (bar.open, bar.close)]
        for bar in path
    ]
    today, bought = bars[0], bars[1]
    if today is None or bought is None or bought[0] > 1.095 * today[1]:
        return None
    held, sold = today[1], None
    for ahead, (bar, raw) in enumerate(zip(bars, path, strict=True)):
        if bar is None or raw is None:
            continue
        if ahead >= 6 and not (raw.high == raw.low and bar[1] < 0.905 * held):
            sold = bar[0]
            break
        held = bar[1]
    return (held if sold is None else sold) / bought[0] - 1


def by_hand(market: Market, at: int, score: str) -> float:
    """Spearman of the day's pool against returns worked out one stock at a time from the bars."""
    days = market.days[at : at + 12]
    bars = {
        (bar.stock_id, bar.date): bar
        for bar in DailyPrice.objects.filter(date__range=(days[0], days[-1]))
    }
    pairs = [
        (getattr(row, score), outcome([bars.get((row.stock_id, day)) for day in days]))
        for row in TechnicalSignal.objects.filter(date=days[0])
    ]
    known = pd.DataFrame(
        [pair for pair in pairs if None not in pair], columns=["score", "return"], dtype="float64"
    )
    return float(known["score"].corr(known["return"], method="spearman"))


def test_the_ic_is_the_one_worked_out_by_hand() -> None:
    market = eventful()
    calendar = save(market, 40)
    list_days(market, 40)

    found = signal_ic(calendar, market.days)

    assert found.days == market.days[:29]
    for name, column in ((TECH, "tech_score"), (BOTH, "rank_pct")):
        ic = found.daily[name]
        assert ic.index.tolist() == market.days[:29]
        assert ic.tolist() == pytest.approx([by_hand(market, at, column) for at in range(29)])


def test_the_target_is_the_one_the_model_is_trained_on() -> None:
    market = eventful()
    calendar = save(market, 40)
    days = np.array(market.days, dtype="datetime64[D]")
    panel = load_universe_panel(calendar, market.days[0], market.days[-1])
    trained = pool_rows(
        [pool_part(panel.assign(in_universe=True, turnover_med_20d=1e8), days, _flat)]
    )
    chosen = np.isfinite(trained.target)
    TechnicalSignal.objects.bulk_create(
        TechnicalSignal(
            date=day.item(),
            stock_id=str(listing).split(".")[0],
            tech_score=float(target) if np.isfinite(target) else 0.5,
            tech_pct=0.5,
            entry_ref=1.0,
        )
        for day, listing, target in zip(
            trained.dates, trained.listings, trained.target, strict=True
        )
    )

    found = signal_ic(calendar, market.days)

    assert chosen.sum() > 1000
    assert found.daily[TECH].tolist() == pytest.approx([1.0] * 29)


def _flat(high: Values, low: Values, close: Values) -> tuple[Values, Values]:
    return close * 0.95, close * 1.05


def test_only_settled_days_count_and_a_day_without_composites_has_no_ic() -> None:
    market = random_market(20, NAMES)
    calendar = save(market, 20)
    list_days(market, 20, blank=3)

    assert signal_ic(calendar, market.days[:11]).days == []
    one = signal_ic(calendar, market.days[:12])
    found = signal_ic(calendar, market.days)

    assert one.days == market.days[:1]
    assert one.daily[TECH].index.tolist() == market.days[:1]
    assert len(found.daily[TECH]) == 9
    assert market.days[3] not in found.daily[BOTH].index
    assert len(found.daily[BOTH]) == 8


def said(settled: int, missing: int = 0) -> str:
    days = random_market(settled or 1, 1).days[:settled]
    tech = pd.Series([0.1] * min(settled, 60) + [0.4] * max(settled - 60, 0), index=days)
    out = StringIO()
    technical_report.Command(stdout=out)._ic(
        SignalIC(days, {TECH: tech, BOTH: tech.iloc[missing:]})
    )
    return out.getvalue()


def test_no_mean_is_printed_before_sixty_settled_days() -> None:
    for settled in (0, 59):
        text = said(settled)
        assert f"{settled} settled signal days: no mean under 60" in text
        assert "mean 0." not in text


def test_the_first_sixty_settled_days_are_printed_apart() -> None:
    sixty, later = said(60, missing=2), said(120)

    assert "technical score: mean 0.1000 over 60 days with an IC" in sixty
    assert "composite score: mean 0.1000 over 58 days with an IC" in sixty
    assert sixty.count("settled signal days, ") == 1
    assert later.count("settled signal days, ") == 2
    assert later.index("mean 0.1000 over 60") < later.index("mean 0.2500 over 120")


def test_the_definition_is_printed_with_where_it_came_from() -> None:
    text = said(0)

    for part in ("own target", "within the day's pool", "names no return", "2026-12-23"):
        assert part in " ".join(text.split())

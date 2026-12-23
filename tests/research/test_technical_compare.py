import re
from dataclasses import replace
from datetime import date, timedelta
from io import StringIO

import numpy as np
import pandas as pd
import pytest
from django.core.management import call_command
from django.core.management.base import CommandError
from django.db import InternalError, connection
from django.test.utils import CaptureQueriesContext

from apps.api.technical_performance import live_part
from apps.market.calendar import TradingDays
from apps.market.models import IndexDaily
from apps.research import holding
from apps.research.holding import Rule, simulate
from apps.research.holding_inputs import load_market, raw_opens, stored_scores
from apps.research.management.commands import holding_sim, technical_report
from apps.research.models import (
    HoldingBookDay,
    LabelDaily,
    ModelRun,
    Prediction,
    TechnicalBookDay,
    TechnicalTrade,
)
from apps.research.technical import compare as comparing
from apps.research.technical.compare import (
    INDEX,
    TECHNICAL,
    Line,
    compare,
    gap,
    held_book,
    index_line,
    over_index,
    row,
    slipped,
    spans,
    table,
)
from apps.research.technical.costs import DISCOUNTED, FULL
from tests.research.technical_market import Market, random_market, save, with_dividends
from tests.research.test_holding import market as grid
from tests.research.test_technical_daybook import mornings

pytestmark = pytest.mark.django_db
H70 = "H70/N30"
H70_RULE = Rule.parse("H70", 30)
EX = {(25, 13): 0.9, (50, 14): 0.95, (11, 15): 0.95, (40, 9): 0.93}
GONE, LAST_BAR = 5, 30
SILENT = 7


def platform(market: Market, calendar: TradingDays, quiet: tuple[int, ...] = ()) -> None:
    """Rank predictions on other scores than the technical list's, settled labels and the index."""
    rng = np.random.default_rng(4)
    run = ModelRun.objects.create(
        run_id="rank.h5",
        run_key="prod",
        model_type="lightgbm",
        objective="rank",
        version="2026-02",
        train_start=date(2015, 1, 5),
        train_end=date(2026, 1, 30),
        lib_versions={},
        feature_hash="0" * 64,
        status="active",
        params={},
    )
    score = rng.random(market.closes.shape)
    score[:30, GONE] = 2.0
    Prediction.objects.bulk_create(
        Prediction(
            run=run,
            stock_id=stock,
            date=day,
            horizon=5,
            score=float(score[at, k]),
            in_universe=k == GONE or (at + k) % 11 != 0,
        )
        for at, day in enumerate(market.days)
        for k, stock in enumerate(market.stocks)
        if at not in quiet and at < market.delist.get(k, len(market.days))
    )
    HoldingBookDay.objects.bulk_create(
        HoldingBookDay(
            book="H70N30-C0",
            signal_date=day,
            phase="list",
            trade_date=calendar.shift(day, 1),
            status="no_prediction" if at in quiet else "listed",
            held_before=0,
        )
        for at, day in enumerate(market.days)
    )
    LabelDaily.objects.bulk_create(
        LabelDaily(stock_id=stock, date=day, horizon=5, untradable_t1=(at + 3 * k) % 17 == 0)
        for at, day in enumerate(market.days)
        for k, stock in enumerate(market.stocks)
    )
    IndexDaily.objects.bulk_create(
        IndexDaily(index_id="TAIEX_TR", date=day, close=20000 + 30 * at)
        for at, day in enumerate(market.days)
    )


def lived(days: int, quiet: tuple[int, ...] = (SILENT,)) -> tuple[Market, TradingDays]:
    """A market that lived through days mornings of the technical list."""
    market = replace(random_market(days), delist={GONE: LAST_BAR} if days > LAST_BAR else {})
    ex = {key: size for key, size in EX.items() if key[0] < days}
    market = with_dividends(market, ex)
    calendar = save(market, days)
    mornings(market, calendar)
    platform(market, calendar, quiet)
    return market, calendar


def printed(name: str = "technical_report", *args: str) -> str:
    out = StringIO()
    call_command(name, *args, stdout=out)
    return out.getvalue()


def index_rows(text: str) -> int:
    return len(re.findall(rf"^{INDEX} +-?\d", text, flags=re.MULTILINE))


def test_the_full_cost_holding_side_is_what_holding_sim_prints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market, calendar = lived(90)
    monkeypatch.setattr(holding_sim, "SHADOW_START", market.days[0])

    found = compare(calendar)
    text = printed("holding_sim", "--source", "prediction", "--by-year")

    heads, values = (line.split() for line in text.splitlines()[1:3])
    simulated = dict(zip(heads, map(float, values[1:]), strict=True))
    mine = row(found.lines["full"][H70], 89)
    assert text.startswith(
        f"H70/N30 live, prediction {market.days[0]}..{market.days[-1]}, "
        f"valued {found.days[0]}..{found.days[-1]}"
    )
    assert simulated["days"] == 89
    assert 100 * ((1 + mine["return"] / 100) ** (252 / 89) - 1) == pytest.approx(
        simulated["net_cagr"], abs=0.0051
    )
    assert mine["drawdown"] == pytest.approx(simulated["drawdown"], abs=0.0051)
    assert mine["turnover"] * 252 / 245 == pytest.approx(simulated["turnover_yr"], abs=0.0051)
    sells, settled = re.findall(r"sells (\d+), settled (\d+)", text)[0]
    assert mine["sales"] == int(sells) + int(settled) > 20
    assert int(settled) == 1


def test_the_full_cost_holding_side_is_the_same_simulation_day_by_day() -> None:
    market, calendar = lived(65)
    last = market.days[-1]

    line = compare(calendar).lines["full"][H70]

    book = simulate(load_market(stored_scores(market.days[0], last), last, calendar), H70_RULE)
    assert line.worth.index.tolist() == book.daily["date"].tolist()
    assert line.worth.tolist() == book.daily["value"].tolist()
    assert line.traded is not None
    assert line.traded.tolist() == book.daily["traded"].tolist()


def test_the_main_holding_side_pays_the_discounted_fees_and_the_ticks() -> None:
    market, calendar = lived(65)
    last = market.days[-1]

    line = compare(calendar).lines["discounted"][H70]

    found = load_market(stored_scores(market.days[0], last), last, calendar)
    fees = holding.Costs(DISCOUNTED.buy_fee, DISCOUNTED.sell_fee)
    book = simulate(found, H70_RULE, fees, fills=slipped(found, raw_opens(found), DISCOUNTED))
    assert line.worth.tolist() == book.daily["value"].tolist()
    assert line.traded is not None
    assert line.traded.tolist() == book.daily["traded"].tolist()


def test_the_technical_side_is_what_the_page_shows() -> None:
    _, calendar = lived(70)

    found = compare(calendar)
    page = live_part()

    for ledger, lines in found.lines.items():
        mine, shown = row(lines[TECHNICAL], 69), page["books"][ledger]
        assert mine["return"] == pytest.approx(100 * shown["return"], abs=1e-4)
        assert mine["drawdown"] == pytest.approx(100 * shown["max_drawdown"], abs=1e-4)
        assert mine["turnover"] == pytest.approx(shown["turnover"], abs=1e-6)
        assert mine["win_rate"] == pytest.approx(100 * shown["win_rate"], abs=1e-4)
        assert (mine["sales"], mine["stops"]) == (shown["closed"], shown["stops"])
        assert mine["sales"] > mine["stops"] > 0
    index = index_line(found, 69)
    assert index is not None
    assert row(index, 69)["return"] == pytest.approx(100 * page["index"]["return"], abs=1e-4)


def test_both_sides_start_together_when_the_platform_has_no_scores_at_first() -> None:
    market, calendar = lived(12, quiet=(0, 1))

    line = compare(calendar).lines["discounted"][H70]

    assert line.worth.index.tolist() == market.days
    assert line.worth.tolist()[:3] == [1.0, 1.0, 1.0]
    assert line.worth.tolist()[3] != 1.0


def test_slippage_is_one_tick_of_the_raw_open_on_adjusted_prices() -> None:
    market = grid(np.array([[45.0, 90.0]]), np.array([[45.0, 90.0]]), np.ones((1, 2)))
    raw = np.array([[50.0, np.nan]])

    fills = slipped(market, raw, DISCOUNTED)

    assert fills is not None
    assert fills.bought[0, 0] == pytest.approx(0.9 * 50.1)
    assert fills.sold[0, 0] == pytest.approx(0.9 * 49.9)
    assert np.isnan([fills.bought[0, 1], fills.sold[0, 1]]).all()
    assert slipped(market, raw, FULL) is None


def test_a_round_trip_pays_the_ledger_s_fees_and_ticks() -> None:
    opens = np.array([[20.0, 20.0], [20.0, 20.0], [24.0, 20.0]])
    score = np.array([[2.0, 1.0], [1.0, 2.0], [1.0, 2.0]])
    market = replace(grid(opens, opens, score), stocks=["1000", "1001"])

    full, discounted = held_book(market, opens, FULL), held_book(market, opens, DISCOUNTED)

    assert full.exits is not None
    assert discounted.exits is not None
    assert full.exits["day"].tolist() == [market.days[2]]
    assert full.exits["net"].tolist() == pytest.approx([24 / 20 * (1 - 0.004425) / 1.001425 - 1])
    assert discounted.exits["net"].tolist() == pytest.approx(
        [23.95 / 20.05 * (1 - 0.003399) / 1.000399 - 1]
    )


def test_raw_opens_are_the_stored_ones_whatever_the_factor() -> None:
    market, calendar = lived(30)
    last = market.days[-1]
    found = load_market(stored_scores(market.days[0], last), last, calendar)

    raw = raw_opens(found)

    halted = market.halted
    assert np.isnan(raw[halted]).all()
    np.testing.assert_allclose(raw[~halted], np.round(market.opens, 2)[~halted], rtol=1e-12)
    assert not np.allclose(raw[~halted], found.opens[~halted])


def line_of(worth: list[float], traded: list[float], exits: list[tuple[int, float, bool]]) -> Line:
    days = [date(2027, 1, 1) + timedelta(days=n) for n in range(len(worth))]
    left = [(days[at], net, stopped) for at, net, stopped in exits]
    return Line(
        pd.Series(worth, index=days),
        pd.Series(traded, index=days),
        pd.DataFrame(left, columns=["day", "net", "stopped"]),
    )


def test_yearly_figures_wait_for_sixty_trade_days_and_use_a_245_day_year() -> None:
    worth = [1.0, *(1.001 ** np.arange(1, 62))]
    line = line_of(worth, [0.0, *[0.2] * 61], [(3, 0.1, False), (60, -0.1, True), (61, 0.2, False)])

    early, sample, later = (row(line, count) for count in (59, 60, 61))

    assert early["return"] == pytest.approx(100 * (1.001**59 - 1))
    assert np.isnan(early["annual"])
    assert "turnover" not in early
    assert (early["sales"], early["win_rate"], early["stops"]) == (1, 100.0, 0)
    assert sample["annual"] == pytest.approx(100 * (1.001**245 - 1))
    base = np.array(worth[:60])
    assert sample["turnover"] == pytest.approx((0.2 / base / 2).mean() * 245)
    assert (sample["sales"], sample["win_rate"], sample["stops"]) == (2, 50.0, 1)
    assert later["sales"] == 3


def test_the_drawdown_counts_from_the_starting_cash() -> None:
    assert row(line_of([1.0, 0.9, 0.95], [0.0] * 3, []), 2)["drawdown"] == pytest.approx(-10.0)


def test_a_book_without_a_sale_has_no_win_rate() -> None:
    found = row(line_of([1.0, 1.1], [0.0, 1.0], []), 1)

    assert found["sales"] == 0
    assert np.isnan(found["win_rate"])


def test_the_gap_is_daily_return_less_daily_return() -> None:
    lines = {
        TECHNICAL: line_of([1.0, 1.1, 1.1], [0.0] * 3, []),
        H70: line_of([1.0, 1.0, 1.05], [0.0] * 3, []),
    }
    index = pd.Series([100.0, np.nan, 102.0], index=lines[H70].worth.index)
    found = comparing.Comparison([], {"full": lines}, index)

    apart = gap(found, "full", 2)

    assert apart["sum"] == pytest.approx(5.0)
    assert apart["mean"] == pytest.approx(2.5)
    assert over_index(found, "full", 2) == pytest.approx(8.0)
    assert np.isnan(apart["t"])


def test_the_t_of_the_gap_weighs_five_lags_as_the_prereg_froze() -> None:
    days = np.arange(60)
    returns = 0.001 + 0.01 * np.sin(days / 4) + 0.004 * np.cos(days * 1.7)
    lines = {
        TECHNICAL: line_of([1.0, *np.cumprod(1 + returns)], [0.0] * 61, []),
        H70: line_of([1.0] * 61, [0.0] * 61, []),
    }
    index = pd.Series(100.0, index=lines[H70].worth.index)
    found = comparing.Comparison([], {"full": lines}, index)

    weights = np.clip(1 - np.abs(days[:, None] - days) / 6, 0, None)
    errors = returns - returns.mean()
    by_hand = returns.sum() / np.sqrt(errors @ weights @ errors)

    assert gap(found, "full", 60)["t"] == pytest.approx(by_hand)


def test_a_missing_index_close_repeats_the_day_before_not_the_day_after() -> None:
    days = [date(2027, 1, 1) + timedelta(days=n) for n in range(4)]
    closes = pd.Series([100.0, 90.0, np.nan, 120.0], index=days)

    line = index_line(comparing.Comparison(days, {}, closes), 3)

    assert line is not None
    assert line.worth.tolist() == pytest.approx([1.0, 0.9, 0.9, 1.2])


def test_the_prereg_s_sixty_days_are_shown_apart_once_they_are_over() -> None:
    assert spans(1) == [1]
    assert spans(60) == [60]
    assert spans(75) == [60, 75]


def test_the_report_prints_both_ledgers_with_the_discounted_one_first() -> None:
    market, _ = lived(70)

    text = printed()

    sample, whole = text.split(f"69 trade days, 1.0 at the close of {market.days[0]}")
    assert sample.startswith(f"60 trade days, 1.0 at the close of {market.days[0]}")
    assert f"valued through {market.days[60]}" in sample
    assert f"valued through {market.days[69]}" in whole
    for part in (sample, whole):
        assert part.index("discounted: fees 0.0399% in, 0.3399% out, 1 tick") < part.index(
            "full: fees 0.1425% in, 0.4425% out, 0 tick"
        )
        assert part.count(f"\n{TECHNICAL} ") == part.count(f"\n{H70} ") == 2
        assert index_rows(part) == part.count("Newey-West t") == 2
        assert "they are not one return less the other" in part
        assert "turnover in times a year; return is compounded" in part
        assert "chosen on 2026-12-23" in part
        assert (
            part.count("discounted: fees 0.0399% in, 0.3399% out, 1 tick of slippage (main)\n") == 1
        )
        assert part.count("(main)") == 1
        assert part.count(f"daily net return less {INDEX}: sum") == 2
        assert "Newey-West t -\n" not in part
        assert "no annual return" not in part


def test_an_early_report_says_how_many_days_it_has() -> None:
    _, calendar = lived(20)

    text = printed()

    assert text.startswith("19 trade days, ")
    assert "under 60 trade days: no annual return, yearly turnover or t yet" in text
    assert text.count("Newey-West t -\n") == 2
    shown = table(compare(calendar), "discounted", 19)
    held = next(line for line in text.splitlines() if line.startswith(f"{H70} ")).split()
    assert (held[2], held[4], held[5], held[7]) == ("-", "-", f"{shown['sales'][H70]:.0f}", "-")
    assert shown[["annual", "turnover"]].isna().all().all()
    assert shown["return"].notna().all()
    assert shown["stops"].isna().tolist() == [False, True, True]


def test_the_rank_ic_counts_the_signal_days_settled_by_the_last_fill() -> None:
    lived(70)

    text = printed()

    assert "59 settled signal days: no mean under 60" in text
    assert "days with an IC" not in text


def test_predictions_stored_after_a_quiet_day_change_nothing_but_holding_sim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market, _ = lived(70)
    monkeypatch.setattr(holding_sim, "SHADOW_START", market.days[0])
    before, simulated = printed(), printed("holding_sim", "--source", "prediction")
    late = Prediction.objects.filter(date=market.days[SILENT + 1])
    rows = [
        Prediction(
            run_id=row.run_id,
            stock_id=row.stock_id,
            date=market.days[SILENT],
            horizon=5,
            score=1 - (row.score or 0),
            in_universe=row.in_universe,
        )
        for row in late
    ]
    Prediction.objects.bulk_create(rows)

    assert len(rows) > 20
    assert printed() == before
    assert printed("holding_sim", "--source", "prediction") != simulated
    said = f"on the signals of {market.days[SILENT]} H70/N30 trades nothing: H70N30-C0 recorded"
    assert before.count(said) == 2


def test_each_span_names_only_its_own_quiet_days() -> None:
    market, _ = lived(65, quiet=(SILENT, 59, 60, 62))
    named = [str(market.days[at]) for at in (SILENT, 59, 60, 62)]

    sample, whole = printed().split("64 trade days, ")

    assert f"on the signals of {', '.join(named[:2])} H70/N30 trades nothing" in sample
    assert f"on the signals of {', '.join(named)} H70/N30 trades nothing" in whole


def test_a_quiet_signal_that_has_not_traded_yet_is_not_named() -> None:
    lived(10, quiet=(9,))

    assert "trades nothing" not in printed()


def test_the_report_stops_where_the_holding_book_is_stuck() -> None:
    market, calendar = lived(20)
    stuck = HoldingBookDay.objects.filter(book="H70N30-C0", signal_date__gte=market.days[12])
    whole = compare(calendar)
    stuck.delete()

    found, text = compare(calendar), printed()

    assert found.days == market.days[:13]
    for ledger, lines in found.lines.items():
        for name, line in lines.items():
            kept = whole.lines[ledger][name].worth.iloc[:13]
            assert line.worth.tolist() == pytest.approx(kept.tolist())
    assert text.startswith(f"H70N30-C0 has no list for {market.days[12]}, so nothing is compared")
    assert f"12 trade days, 1.0 at the close of {market.days[0]}" in text


def test_only_the_main_book_s_own_lists_count() -> None:
    market, _ = lived(12)
    HoldingBookDay.objects.update(book="H70N30-C0-20260302")

    with pytest.raises(
        CommandError, match=f"H70N30-C0 has no list for {market.days[0]}, the first"
    ):
        printed()


def test_an_index_without_its_first_close_is_left_out() -> None:
    market, _ = lived(12)
    IndexDaily.objects.filter(date=market.days[0]).delete()

    text = printed()

    assert f"TAIEX_TR has no close on {market.days[0]}; left out" in text
    assert index_rows(text) == 0
    assert f"less {INDEX}: sum" not in text


def test_an_index_that_is_a_day_behind_is_left_out_of_that_span_only() -> None:
    market, _ = lived(65)
    IndexDaily.objects.filter(date__in=[market.days[7], market.days[-1]]).delete()

    sample, whole = printed().split("64 trade days, ")

    assert f"TAIEX_TR has no close on {market.days[7]}; carried over" in sample
    assert index_rows(sample) == sample.count(f"less {INDEX}: sum") == 2
    behind = f"{market.days[7]}, {market.days[-1]}; left out"
    assert behind in whole
    assert index_rows(whole) == whole.count(f"less {INDEX}: sum") == 0


def test_the_report_writes_nothing() -> None:
    lived(12)

    with CaptureQueriesContext(
        connection,
    ) as asked:
        printed()

    said = [query["sql"] for query in asked]
    assert "SET TRANSACTION READ ONLY" in said
    allowed = ("SELECT", "WITH", "SET TRANSACTION READ ONLY", "SAVEPOINT", "RELEASE SAVEPOINT")
    assert [sql for sql in said if not sql.lstrip().upper().startswith(allowed)] == []


def test_the_database_refuses_a_write_during_the_report(monkeypatch: pytest.MonkeyPatch) -> None:
    lived(12)

    def writes(calendar: TradingDays) -> None:
        TechnicalTrade.objects.all().delete()

    monkeypatch.setattr(technical_report, "compare", writes)

    with pytest.raises(InternalError, match="read-only transaction"):
        printed()
    assert TechnicalBookDay.objects.exists()


def test_nothing_to_choose_on_the_command_line() -> None:
    parser = technical_report.Command().create_parser("manage.py", "technical_report")
    base = holding_sim.BaseCommand().create_parser("manage.py", "any")

    def names(found: object) -> set[str]:
        return {action.dest for action in found._actions}  # type: ignore[attr-defined]

    assert names(parser) == names(base)


def test_no_record_yet_is_said_plainly() -> None:
    save(random_market(3), 3)

    with pytest.raises(CommandError, match="no filled trade day yet"):
        printed()


def test_labels_that_still_wait_are_refused() -> None:
    market, _ = lived(12)
    LabelDaily.objects.filter(date=market.days[-2]).update(untradable_t1=None)

    with pytest.raises(CommandError, match=f"untradable_t1 of {market.days[-2]} is not settled"):
        printed()


def test_a_missing_fill_is_refused() -> None:
    market, _ = lived(12)
    TechnicalBookDay.objects.filter(
        book="tech-full", phase="fill", trade_date=market.days[4]
    ).delete()

    with pytest.raises(CommandError, match="tech-full has no single fill for each trade day"):
        printed()


def test_the_two_full_ledgers_are_the_same_fees() -> None:
    assert holding.Costs(FULL.buy_fee, FULL.sell_fee) == holding.FULL_COSTS

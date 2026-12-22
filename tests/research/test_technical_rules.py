import hashlib
import json
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import talib
from django.core.management import call_command
from django.core.management.base import CommandError

from apps.research.management.commands import technical_study
from apps.research.technical.book import simulate
from apps.research.technical.costs import DISCOUNTED, FULL, GROSS, LEDGERS
from apps.research.technical.rule_inputs import FILES, load_rule_inputs, settle_rows
from apps.research.technical.setups import LONG_BLACK, VOLUME_SURGE, tag_masks
from apps.research.technical.study_data import CHECKSUMS, StudyDataError
from apps.research.technical.summary import figures
from apps.research.technical.tag_stats import hold_returns, tag_record
from tests.research.technical_quotes import edited, halted, locked, quotes, weekdays

NAN = np.nan
DAYS = weekdays("2015-11-02", 120)
FIRST = int(np.argmax(DAYS.year >= 2016))
END = DAYS[-1].date()
KEYS = np.array(["1101.1", "1102.1", "1103.1", "4415.1", "4415.2"])
LOCKED = (FIRST + 8, 0)
DOWN_OPEN = (FIRST + 12, 1)
NO_OPEN = (FIRST + 16, 4)
UP_OPEN = (FIRST + 20, 1)
NEAR_LIMIT = (FIRST + 32, 1)
AT_90 = (FIRST + 24, 0)
INDEX_GAP = FIRST + 28
SOURCE = {"commit": "c" * 40, "prereg": "p" * 40}


def test_a_hold_runs_from_the_next_open_to_the_open_of_the_sixth_day() -> None:
    market = quotes(20)
    opens = edited(edited(market.opens, 3, 102.0), 8, 107.1)
    returns = hold_returns(replace(market, opens=opens), GROSS)
    assert returns[2, 0] == pytest.approx(0.05)
    assert returns[3, 0] == pytest.approx(0.0)


def test_a_hold_pays_fees_and_ticks() -> None:
    market = quotes(20)
    full = (1 - FULL.buy_fee) * (1 - FULL.sell_fee) - 1
    assert hold_returns(market, FULL)[0, 0] == pytest.approx(full)
    fees = (1 - DISCOUNTED.buy_fee) * (1 - DISCOUNTED.sell_fee)
    assert hold_returns(market, DISCOUNTED)[0, 0] == pytest.approx(99.5 / 100.5 * fees - 1)


def test_an_ex_dividend_hold_earns_the_adjusted_return() -> None:
    factor = np.where(np.arange(20)[:, None] < 5, 0.9, 1.0)
    returns = hold_returns(replace(quotes(20), factor=factor), DISCOUNTED)
    fees = (1 - DISCOUNTED.buy_fee) * (1 - DISCOUNTED.sell_fee)
    raw_entry = 100 / 0.9
    assert returns[0, 0] == pytest.approx(99.5 / ((raw_entry + 0.5) * 0.9) * fees - 1)


def test_a_sale_waits_for_the_next_day_it_can_trade() -> None:
    market = quotes(30)
    shut = replace(market, **locked(market, 6, 90.0))
    later = replace(shut, opens=edited(shut.opens, 7, 95.0))
    assert hold_returns(later, GROSS)[0, 0] == pytest.approx(-0.05)


def test_a_sale_that_never_trades_takes_the_last_close() -> None:
    market = quotes(30)
    fallen = replace(market, closes=edited(market.closes, 5, 80.0))
    gone = replace(fallen, **halted(fallen, slice(6, None)))
    assert hold_returns(gone, GROSS)[0, 0] == pytest.approx(-0.2)
    fees = (1 - DISCOUNTED.buy_fee) * (1 - DISCOUNTED.sell_fee)
    slipped = (80.0 - 0.1) / (100.0 + 0.5) * fees - 1
    assert hold_returns(gone, DISCOUNTED)[0, 0] == pytest.approx(slipped)


def test_a_sale_waits_five_days_and_then_takes_that_days_close() -> None:
    market = quotes(30)
    for day in range(6, 12):
        market = replace(market, **locked(market, day, 100.0 - day))
    assert hold_returns(market, GROSS)[0, 0] == pytest.approx(-0.11)
    opened = replace(
        market,
        limit_down_close=edited(market.limit_down_close, 11, False),
        opens=edited(market.opens, 11, 95.0),
    )
    assert hold_returns(opened, GROSS)[0, 0] == pytest.approx(-0.05)


def test_a_limit_down_close_that_moved_in_the_day_still_sells() -> None:
    market = quotes(30)
    down = replace(
        market,
        opens=edited(market.opens, 6, 95.0),
        limit_down_close=edited(market.limit_down_close, 6, True),
    )
    assert hold_returns(down, GROSS)[0, 0] == pytest.approx(-0.05)


def test_holds_that_cannot_be_bought_or_finished_are_left_out() -> None:
    market = quotes(20)
    shut = replace(market, limit_up_open=edited(market.limit_up_open, 4, True))
    found = np.isfinite(hold_returns(shut, GROSS)[:, 0])
    assert np.flatnonzero(~found).tolist() == [3, *range(9, 20)]


def test_a_tag_record_nets_the_costs_and_compares_gross_returns() -> None:
    gross = np.array([[0.10, -0.02, 0.01, -0.05], [0.04, 0.02, NAN, 0.0], [0.5, 0.5, 0.5, 0.5]])
    pool = np.array([[True] * 4, [True] * 4, [True, False, True, True]])
    near = np.array([[True, True, True, False], [True, False, True, False], [True] * 4])
    tag = np.array([[True, False, True, False]] * 2 + [[False, True, False, False]])
    net = {"dear": gross - 0.05}
    assert tag_record(gross, net, pool, near, tag) == {
        "trades": 3,
        "days": 2,
        "excess_pool": pytest.approx(100 * ((0.055 - 0.01) + (0.04 - 0.02)) / 2),
        "excess_rank": pytest.approx(100 * ((0.055 - 0.03) + (0.04 - 0.04)) / 2),
        "net": {"dear": {"win_rate": pytest.approx(100 / 3), "mean": pytest.approx(0.0)}},
    }


def test_a_tag_that_never_showed_has_no_figures() -> None:
    gross = np.full((2, 2), 0.1)
    every = np.full((2, 2), True)
    assert tag_record(gross, {"dear": gross}, every, every, ~every) == {
        "trades": 0,
        "days": 0,
        "excess_pool": None,
        "excess_rank": None,
        "net": {"dear": {"win_rate": None, "mean": None}},
    }


def test_a_delisted_stock_settles_the_day_after_its_first_day_off() -> None:
    days = weekdays("2016-01-04", 10)
    saturday = days[4] + pd.offsets.Day(1)
    delisted = pd.DataFrame(
        {"stock_id": ["1", "2", "3"], "delist_date": [days[2], saturday, days[-1]]}
    )
    assert settle_rows(days, ["1", "2", "3", "4"], delisted).tolist() == [3, 6, 10, 10]


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """A round2 folder of small random matrices; 1103 halts for good and delists in March."""
    rng = np.random.default_rng(5)
    shape = (len(DAYS), len(KEYS))
    raw = 50 * np.exp(np.cumsum(rng.normal(0, 0.03, shape), axis=0))
    prices = {
        "open": raw * np.exp(rng.normal(0, 0.01, shape)),
        "high": raw * 1.05,
        "low": raw * 0.95,
        "close": raw,
    }
    limit_down = raw * 0.8
    for grid in prices.values():
        grid[LOCKED] = limit_down[LOCKED]
    prices["open"][DOWN_OPEN] = prices["low"][DOWN_OPEN] = limit_down[DOWN_OPEN]
    prices["open"][NEAR_LIMIT] = prices["close"][NEAR_LIMIT] = 1.005 * limit_down[NEAR_LIMIT]
    prices["low"][NEAR_LIMIT] = limit_down[NEAR_LIMIT]
    prices["open"][NO_OPEN] = 0.0
    prices["close"][NO_OPEN] *= 1.3
    for grid in prices.values():
        grid[90:, 2] = grid[:, 3] = NAN
    factor = np.where(np.isfinite(raw), np.linspace(0.5, 1.0, len(DAYS))[:, None], NAN)
    volume = np.where(np.arange(len(DAYS)) % 7 == 3, 5000.0, 1000.0)[:, None] * np.ones(shape)
    volume[NO_OPEN] = 1e6
    pool = (np.nan_to_num(prices["open"]) > 0) & (np.arange(len(DAYS))[:, None] >= 20)
    root = tmp_path / "round2"
    (root / "data").mkdir(parents=True)
    np.savez(
        root / "data/m.npz",
        days=DAYS.to_numpy(),
        keys=KEYS,
        adj_factor=factor.astype(np.float32),
        limit_down=limit_down.astype(np.float32),
        limit_up_open=edited(np.zeros(shape, dtype=bool), UP_OPEN, True),
        volume=volume.astype(np.float32),
        adj_open=(prices["open"] * factor).astype(np.float32),
        adj_high=(prices["high"] * factor).astype(np.float32),
        adj_low=(prices["low"] * factor).astype(np.float32),
        adj_close=(prices["close"] * factor).astype(np.float32),
    )
    np.savez(root / "data/s.npz", base=pool)
    platform = np.where(pool, rng.random(shape), NAN).astype(np.float32)
    platform[NO_OPEN[0] + 1 :, NO_OPEN[1]] = 1.0
    np.save(root / "data/ml.npy", edited(platform, AT_90, np.float32(0.9)))
    save_scores(root, pool)
    delisted = pd.DataFrame({"stock_id": ["1103"], "delist_date": [DAYS[95]]})
    delisted.to_parquet(root / "data/delist.parquet")
    index = {"date": [day.date() for day in DAYS], "i": "TAIEX_TR", "c": np.arange(120) + 100.0}
    pd.DataFrame(index).drop(index=INDEX_GAP).to_parquet(root / "data/index.parquet")
    write_sums(root)
    return root


def save_scores(root: Path, pool: np.ndarray, key: str | None = None) -> None:
    rows, names = np.nonzero(pool)
    keys = KEYS[names]
    if key is not None:
        keys = edited(keys, 0, key)
    score = np.random.default_rng(6).random(len(rows))
    np.savez(root / "data/pred_X5_pool.npz", day=DAYS.to_numpy()[rows], key=keys, score=score)


def write_sums(root: Path) -> None:
    lines = [
        f"{hashlib.sha256((root / name).read_bytes()).hexdigest()}  {root.name}/{name}"
        for name in FILES
    ]
    (root.parent / CHECKSUMS).write_text("\n".join(lines) + "\n")


def test_inputs_start_on_the_first_signal_day_of_2016(folder: Path) -> None:
    inputs = load_rule_inputs(folder, END)
    assert inputs.quotes.days[0] == DAYS[FIRST].date() == date(2016, 1, 1)
    assert inputs.quotes.closes.shape == inputs.pool.shape == (len(DAYS) - FIRST, len(KEYS))
    never = len(DAYS) - FIRST
    assert inputs.quotes.delisted.tolist() == [never, never, 95 + 1 - FIRST, never, never]
    assert inputs.index.iloc[0] == 100.0 + FIRST
    assert np.isfinite(inputs.quotes.atr[0, [0, 1, 2, 4]]).all()
    assert np.isfinite(inputs.quotes.score[:-1]).any(axis=1).all()
    assert inputs.tags[VOLUME_SURGE].shape == inputs.pool.shape
    assert not (inputs.tags[VOLUME_SURGE] & ~inputs.peers[VOLUME_SURGE]).any()


def test_every_grid_is_its_own_matrix_from_the_first_signal_day(folder: Path) -> None:
    found = load_rule_inputs(folder, END).quotes
    with np.load(folder / "data/m.npz") as saved:
        for name in ("open", "high", "low", "close"):
            np.testing.assert_array_equal(getattr(found, f"{name}s"), saved[f"adj_{name}"][FIRST:])
        np.testing.assert_array_equal(found.factor, saved["adj_factor"][FIRST:])
    assert found.stocks == KEYS.tolist()


@pytest.mark.parametrize(
    ("flag", "cells"),
    [
        ("limit_up_open", [UP_OPEN]),
        ("limit_down_open", [LOCKED, DOWN_OPEN, NO_OPEN]),
        ("limit_down_close", [LOCKED]),
    ],
)
def test_the_price_limit_flags_use_the_days_own_factor(
    folder: Path, flag: str, cells: list[tuple[int, int]]
) -> None:
    rows, names = np.nonzero(getattr(load_rule_inputs(folder, END).quotes, flag))
    assert list(zip((rows + FIRST).tolist(), names.tolist(), strict=True)) == cells


def test_the_score_ranks_the_sum_of_both_models(folder: Path) -> None:
    day = FIRST + 30
    platform = np.load(folder / "data/ml.npy")[day, [0, 1, 2, 4]]
    with np.load(folder / "data/pred_X5_pool.npz") as saved:
        technical = saved["score"][saved["day"] == DAYS[day].to_datetime64()]
    total = platform.argsort().argsort() + technical.argsort().argsort()
    expected = [((total < each).sum() + ((total == each).sum() + 1) / 2) / 4 for each in total]
    found = load_rule_inputs(folder, END).quotes.score[30, [0, 1, 2, 4]]
    np.testing.assert_allclose(found, expected)
    assert not np.allclose(found, (platform.argsort().argsort() + 1) / 4)


def test_a_platform_percentile_saved_just_under_the_threshold_counts(folder: Path) -> None:
    assert load_rule_inputs(folder, END).peers[LONG_BLACK][AT_90[0] - FIRST, AT_90[1]]


def test_tags_pass_over_a_close_without_an_open(folder: Path) -> None:
    day, name = NO_OPEN
    with np.load(folder / "data/m.npz") as saved:
        close, volume = (
            saved[key][:, [name]].astype(np.float64) for key in ("adj_close", "volume")
        )
    pct = np.load(folder / "data/ml.npy")[:, [name]]
    assert tag_masks(close, volume, pct)[LONG_BLACK][day + 1, 0]
    close[day], volume[day] = close[day - 1], 0.0
    found = load_rule_inputs(folder, END).tags
    for tag, mask in tag_masks(close, volume, pct).items():
        np.testing.assert_array_equal(found[tag][:, name], mask[FIRST:, 0])
    assert not found[LONG_BLACK][day + 1 - FIRST, name]
    assert found[VOLUME_SURGE][day + 1 - FIRST :, name].any()


def test_the_index_stands_at_its_last_close_on_a_missing_day(folder: Path) -> None:
    levels = load_rule_inputs(folder, END).index
    assert levels.iloc[INDEX_GAP - FIRST] == levels.iloc[INDEX_GAP - FIRST - 1]


def test_the_stop_atr_is_ta_libs_on_the_whole_history_of_filled_bars(folder: Path) -> None:
    day, name = NO_OPEN
    with np.load(folder / "data/m.npz") as saved:
        high, low, close = (
            saved[f"adj_{price}"][:, name].astype(np.float64) for price in ("high", "low", "close")
        )
    high[day] = low[day] = close[day] = close[day - 1]
    expected = talib.ATR(high, low, close, 14)[FIRST:]
    np.testing.assert_allclose(load_rule_inputs(folder, END).quotes.atr[:, name], expected)


def test_scores_of_other_cells_than_the_pool_are_refused(folder: Path) -> None:
    with np.load(folder / "data/s.npz") as saved:
        save_scores(folder, saved["base"], key="9999.1")
    write_sums(folder)
    with pytest.raises(StudyDataError, match="does not list the pool's cells in order"):
        load_rule_inputs(folder, END)


@pytest.fixture
def run(folder: Path, tmp_path: Path) -> Callable[..., str]:
    def call(**options: object) -> str:
        out = StringIO()
        given = {"mode": "rules", "data": str(folder), "end": END.isoformat(), "stdout": out}
        call_command("technical_study", **{**given, "out": str(tmp_path / "out"), **options})
        return out.getvalue()

    return call


def test_the_rules_mode_never_replaces_results(
    run: Callable[..., str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(technical_study, "provenance", lambda: SOURCE)
    run()
    for name in technical_study.RESULTS[1:]:
        (tmp_path / "out" / name).unlink()
    before = (tmp_path / "out/daily.csv").read_bytes()
    with pytest.raises(CommandError, match=r"already holds daily\.csv; results are never replaced"):
        run()
    assert (tmp_path / "out/daily.csv").read_bytes() == before


def test_the_rules_mode_writes_both_ledgers_and_the_tag_figures(
    run: Callable[..., str], folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(technical_study, "provenance", lambda: SOURCE)
    said = run()
    daily = pd.read_csv(tmp_path / "out/daily.csv", float_precision="round_trip")
    inputs = load_rule_inputs(folder, END)
    for costs in LEDGERS:
        worth = simulate(inputs.quotes, 0, costs).daily["worth"]
        found = daily[daily["ledger"] == costs.name]["worth"]
        np.testing.assert_array_equal(found, worth)
        annual = figures(worth.pct_change().dropna(), worth)["annual"]
        assert f"{annual:.1f}" in said
        kept = pd.read_csv(tmp_path / "out/summary.csv").set_index("book")
        assert kept.loc[costs.name, "annual"] == pytest.approx(annual, rel=1e-12)
    trades = pd.read_csv(tmp_path / "out/trades.csv")
    assert len(pd.read_csv(tmp_path / "out/exits.csv")) == (trades["side"] == "sell").sum() > 0
    report = json.loads((tmp_path / "out/tags.json").read_text())
    assert {key: report[key] for key in SOURCE} == SOURCE
    assert report["priced_to"] == END.isoformat()
    assert report["last_signal"] == DAYS[-12].date().isoformat()
    surge = report["tags"][VOLUME_SURGE]
    assert surge["trades"] >= surge["days"] > 0
    assert surge["net"]["full"]["mean"] > surge["net"]["discounted"]["mean"]
    assert surge == tag_record(
        hold_returns(inputs.quotes, GROSS),
        {costs.name: hold_returns(inputs.quotes, costs) for costs in LEDGERS},
        inputs.pool,
        inputs.peers[VOLUME_SURGE],
        inputs.tags[VOLUME_SURGE],
    )


@pytest.mark.parametrize("end", ["2025-01-01", "2026-12-21"])
def test_the_rules_mode_refuses_an_end_in_the_holdout_period(
    run: Callable[..., str], monkeypatch: pytest.MonkeyPatch, end: str
) -> None:
    def never(*args: object) -> None:
        raise AssertionError("the matrices were read")

    monkeypatch.setattr(technical_study, "load_rule_inputs", never)
    with pytest.raises(CommandError, match="before the holdout period from 2025-01-01"):
        run(end=end)


def test_the_rules_mode_needs_a_folder_for_its_results(run: Callable[..., str]) -> None:
    with pytest.raises(CommandError, match="--out is required"):
        run(out=None)


@pytest.mark.parametrize("name", FILES)
def test_the_rules_mode_refuses_a_changed_file(
    run: Callable[..., str], folder: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setattr(technical_study, "provenance", lambda: SOURCE)
    with (folder / name).open("ab") as file:
        file.write(b"x")
    with pytest.raises(CommandError, match=f"{name} do not match {CHECKSUMS}"):
        run()


@pytest.mark.parametrize(
    ("answers", "said"),
    [
        ({"status": "", "log": "", "rev-parse": "c"}, "is not merged into this checkout yet"),
        ({"status": " M apps/x.py", "log": "p", "rev-parse": "c"}, "commit the code before"),
    ],
)
def test_figures_need_a_merged_prereg_and_committed_code(
    monkeypatch: pytest.MonkeyPatch, answers: dict[str, str], said: str
) -> None:
    monkeypatch.setattr(technical_study, "_git", lambda *args: answers[args[0]])
    with pytest.raises(CommandError, match=said):
        technical_study.provenance()


def test_uncommitted_code_settings_and_locked_versions_are_all_looked_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[tuple[str, ...]] = []

    def answer(*args: str) -> str:
        asked.append(args)
        return "" if args[0] == "status" else "p"

    monkeypatch.setattr(technical_study, "_git", answer)
    technical_study.provenance()
    status = next(args for args in asked if args[0] == "status")
    assert {"apps", "config", "pyproject.toml", "uv.lock", technical_study.PREREG} <= {*status}


def test_figures_name_their_commit_and_prereg(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = {"status": "", "log": "p", "rev-parse": "c"}
    monkeypatch.setattr(technical_study, "_git", lambda *args: answers[args[0]])
    assert technical_study.provenance() == {"commit": "c", "prereg": "p"}

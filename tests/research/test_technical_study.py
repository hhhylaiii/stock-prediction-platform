import hashlib
from dataclasses import replace
from datetime import date
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from django.core.management import call_command
from django.core.management.base import CommandError

from apps.research.management.commands import technical_study
from apps.research.technical import reconcile
from apps.research.technical.levels import support_resistance
from apps.research.technical.pivots import Grid
from apps.research.technical.reconcile import (
    COMBINED,
    FILES,
    SIDE_COST,
    Picks,
    Study,
    Version,
    index_worth,
    replay,
    score_grids,
)
from apps.research.technical.study_data import CHECKSUMS, StudyDataError, verified
from apps.research.technical.summary import figures
from tests.research.technical_quotes import weekdays

DAYS = weekdays("2015-12-28", 40)
START = int(np.argmax(DAYS.year >= 2016))
LAST = DAYS[-1].date().isoformat()
PLAIN = Version("plain", COMBINED, 0.0, 0.0)
STOPPED = Version("stopped", COMBINED, 0.0, 0.0, stop_atrs=3.0)


def study(names: int = 1, **changed: Any) -> Study:
    """Flat bars at 100 with an ATR of 2, and what the test changes."""
    shape = (len(DAYS), names)
    flat = np.full(shape, 100.0, dtype=np.float32)
    none = np.zeros(shape, dtype=bool)
    grids = {
        "opens": flat,
        "highs": flat + 1,
        "lows": flat - 1,
        "closes": flat,
        "atr": np.full(shape, 2.0, dtype=np.float32),
        "support": flat * np.nan,
        "resistance": flat * np.nan,
        "traded": ~none,
        "limit_up_open": none,
        "limit_down_close": none,
        "index": np.full(len(DAYS), 100.0),
    }
    return Study(days=DAYS, **{**grids, **changed})


def scores(names: int = 1, value: float = 1.0) -> Grid:
    return np.full((len(DAYS), names), value)


def edited(grid: Any, day: int, value: Any) -> Any:
    out = grid.copy()
    out[day] = value
    return out


def moves(worths: pd.Series) -> list[int]:
    """Rows on which the worth changes on flat prices: a day after a buy, or a sale's open."""
    changed = worths.diff().abs() > 1e-9
    return [int(row) for row in np.flatnonzero(DAYS.isin(worths.index[changed]))]


ENTRY = START + 1


def test_a_book_buys_at_the_open_after_the_first_signal_and_keeps_a_strong_score() -> None:
    worths = replay(study(), scores(), PLAIN)
    assert worths.iloc[0] == 1.0
    assert worths.iloc[1] == pytest.approx(1 - 0.1 * SIDE_COST)
    assert moves(worths)[:2] == [ENTRY + 1, ENTRY + 20]


def test_a_weak_score_sells_only_on_the_fifth_session() -> None:
    weak = scores(value=0.5)
    weak[ENTRY + 5 :] = np.nan
    shut = study(limit_up_open=edited(study().limit_up_open, ENTRY + 5, True))
    assert moves(replay(shut, weak, PLAIN)) == [ENTRY + 1, ENTRY + 5]


def test_the_stop_sells_the_day_it_is_touched_and_only_with_a_stop() -> None:
    given = study()
    fallen = study(lows=edited(given.lows, ENTRY + 2, 90.0))
    once = scores()
    once[ENTRY + 1 :] = 1.0
    stopped = replay(fallen, once, STOPPED)
    lost = 0.1 * (1 - SIDE_COST) * (1 - 0.94 * (1 - SIDE_COST))
    assert stopped.loc[DAYS[ENTRY + 3]] == pytest.approx(1 - 0.1 * SIDE_COST - lost, abs=1e-3)
    assert ENTRY + 3 not in moves(replay(fallen, once, PLAIN))


def test_the_replay_sells_after_a_halted_check_without_a_new_look() -> None:
    halted = study(traded=edited(study().traded, ENTRY + 5, False))
    found = moves(replay(halted, scores(), PLAIN))
    assert found[:2] == [ENTRY + 1, ENTRY + 6]


def test_a_limit_up_open_is_not_bought() -> None:
    shut = study(limit_up_open=np.ones((len(DAYS), 1), dtype=bool))
    assert replay(shut, scores(), PLAIN).eq(1.0).all()


def test_two_entries_a_day_until_ten_slots_are_full() -> None:
    names = 30
    ranked = np.tile(np.linspace(0.9, 1.0, names), (len(DAYS), 1))
    spinning = np.array([np.roll(row, 2 * day) for day, row in enumerate(ranked)])
    worths = replay(study(names), spinning, PLAIN)
    paid = -worths.diff().iloc[1:7].to_numpy() / SIDE_COST
    assert paid[:5] == pytest.approx([0.2] * 5, abs=0.01)
    assert paid[5] == pytest.approx(0.0, abs=1e-9)


def test_scores_are_daily_percentiles_and_need_both_models() -> None:
    rows, names = np.array([0, 0, 0, 1]), np.array([0, 1, 2, 1])
    picks = Picks(rows, names, np.array([3.0, 1.0, 2.0, 5.0]), np.array([0.9, 0.1, np.nan, 0.4]))
    grids = score_grids(picks, (2, 3))
    np.testing.assert_allclose(grids["technical"][0], [1.0, 1 / 3, 2 / 3])
    np.testing.assert_allclose(grids["platform"][0], [1.0, 0.5, np.nan])
    np.testing.assert_allclose(grids[COMBINED], [[1.0, 0.5, np.nan], [np.nan, 1.0, np.nan]])


def test_figures_are_annual_growth_and_the_deepest_fall() -> None:
    worths = pd.Series([1.0, 1.1, 0.99, 1.2])
    found = figures(worths.pct_change().dropna(), worths)
    assert found["annual"] == pytest.approx(100 * (1.2 ** (245 / 3) - 1))
    assert found["drawdown"] == pytest.approx(-10.0)


def test_index_worth_starts_with_the_first_signal_day() -> None:
    levels = np.arange(100.0, 100.0 + len(DAYS))
    worth = index_worth(study(index=levels))
    assert worth.index[0] == DAYS[START]
    assert worth.iloc[0] == pytest.approx(levels[START + 1] / levels[START])


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """A round2 folder of small flat matrices with its checksum list."""
    given = study()
    (tmp_path / "round2" / "data").mkdir(parents=True)
    root = tmp_path / "round2"
    np.savez(
        root / "data/m.npz",
        days=DAYS.to_numpy(),
        limit_down=given.closes - 10,
        adj_factor=np.ones_like(given.closes),
        limit_up_open=given.limit_up_open,
    )
    levels = support_resistance(
        *(grid.astype(float) for grid in (given.highs, given.lows, given.closes))
    )
    np.savez(
        root / "data/s.npz",
        O=given.opens,
        H=given.highs,
        L=given.lows,
        C=given.closes,
        ATR=given.atr,
        SUP=levels.support,
        RES=levels.resistance,
        bar=given.traded,
    )
    index = {"date": [day.date() for day in DAYS], "i": "TAIEX_TR", "c": 100.0}
    pd.DataFrame(index).to_parquet(root / "data/index.parquet")
    rows = np.arange(len(DAYS))
    np.savez(root / "data/fw2.npz", t=rows, n=np.zeros_like(rows))
    np.save(root / "data/ml.npy", np.ones(given.closes.shape, dtype=np.float32))
    np.save(root / "pred_X5.npy", np.ones(len(DAYS)))
    write_sums(root)
    return root


def write_sums(root: Path) -> None:
    lines = [
        f"{hashlib.sha256((root / name).read_bytes()).hexdigest()}  {root.name}/{name}"
        for name in FILES
    ]
    (root.parent / CHECKSUMS).write_text("\n".join(lines) + "\n")


def run(folder: Path, end: str) -> str:
    out = StringIO()
    call_command("technical_study", data=str(folder), end=end, stdout=out)
    return out.getvalue()


@pytest.mark.parametrize("end", ["2025-01-01", "2026-12-21"])
def test_an_end_in_the_holdout_period_is_refused_before_reading(
    end: str, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(*args: object) -> None:
        raise AssertionError("the matrices were read")

    monkeypatch.setattr(technical_study, "load_study", never)
    with pytest.raises(CommandError, match="before the holdout period from 2025-01-01"):
        run(folder, end)


def test_the_last_day_before_the_holdout_period_is_read(folder: Path) -> None:
    with pytest.raises(CommandError, match=f"the matrices end on {LAST}, not on 2024-12-31"):
        run(folder, "2024-12-31")


@pytest.mark.parametrize("name", FILES)
def test_a_file_that_does_not_match_its_checksum_is_refused(folder: Path, name: str) -> None:
    with (folder / name).open("ab") as file:
        file.write(b"x")
    with pytest.raises(CommandError, match=f"{name} do not match {CHECKSUMS}"):
        run(folder, LAST)


def test_a_file_the_list_does_not_name_is_refused(folder: Path) -> None:
    (folder / "data/other.npy").write_bytes(b"x")
    with pytest.raises(StudyDataError, match=r"other\.npy do not match"):
        verified(folder, ["data/other.npy"])


def test_a_missing_file_is_named(folder: Path) -> None:
    (folder / "pred_X5.npy").unlink()
    with pytest.raises(CommandError, match=r"pred_X5\.npy is missing"):
        run(folder, LAST)


def test_figures_off_the_prereg_fail_the_command(folder: Path) -> None:
    with pytest.raises(CommandError, match=r"more than 0\.5 points off the prereg.*stop_3_atr"):
        run(folder, LAST)


def test_figures_within_the_tolerance_pass(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    given, picks = reconcile.load_study(folder, date.fromisoformat(LAST))
    found = reconcile.reconcile(given, picks)
    printed = [
        replace(version, annual=annual + 0.4, drawdown=drawdown - 0.4)
        for version, annual, drawdown in zip(
            reconcile.VERSIONS, found["annual"], found["drawdown"], strict=False
        )
    ]
    monkeypatch.setattr(reconcile, "VERSIONS", tuple(printed))
    monkeypatch.setattr(reconcile, "INDEX_ROW", Version("TAIEX_TR", "", 0.0, 0.0))
    said = run(folder, LAST)
    assert "0 supports and 0 resistances differ" in said
    assert "all 9 rows within 0.5 points of the prereg" in said

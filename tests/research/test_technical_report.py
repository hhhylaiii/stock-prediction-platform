from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from apps.research.technical.rule_inputs import RuleInputs
from apps.research.technical.rule_report import Books, exits, run_books, summary
from apps.research.technical.study_data import StudyDataError
from tests.research.technical_quotes import DAYS, halted, quotes

NAN = np.nan


def inputs(names: list[str], halt: bool = False) -> RuleInputs:
    """Flat markets of the named stocks; halt leaves the last one without any bar."""
    market = replace(quotes(10, len(names)), stocks=names)
    if halt:
        market = replace(market, **halted(market, (slice(None), len(names) - 1)))
    mask = np.ones((10, len(names)), dtype=bool)
    index = pd.Series(np.linspace(100.0, 109.0, 10), index=pd.DatetimeIndex(DAYS[:10]))
    return RuleInputs(market, mask, {}, {}, index)


def sale(
    row: int, reason: str, net: float, waited: int = 0, down: bool = False
) -> dict[str, object]:
    return {
        "day": DAYS[row],
        "stock": f"110{row}.1",
        "side": "sell",
        "entered": DAYS[0],
        "reason": reason,
        "net": net,
        "waited": waited,
        "limit_down_open": down,
        "ledger": "full",
    }


BUY = {**sale(1, "", NAN), "side": "buy", "entered": None, "reason": None}
SALES = [
    sale(2, "stop", -0.1),
    sale(3, "gap", -0.2, down=True),
    sale(4, "check", 0.1),
    sale(5, "cap", 0.2),
    sale(6, "check", -0.1, waited=2),
    sale(7, "delisted", 0.1, waited=3),
    sale(8, "stop", -0.3, waited=1, down=True),
]


def test_the_summary_counts_each_ledgers_sales_and_the_index() -> None:
    trades = pd.DataFrame([BUY, *SALES, {**sale(9, "stop", -0.1), "ledger": "discounted"}])
    worths = [1.0, 1.1, 0.99, *[1.2] * 7]
    daily = pd.concat(
        pd.DataFrame({"date": DAYS[:10], "worth": worth, "ledger": name})
        for name, worth in (("full", worths), ("discounted", [1.0] * 10))
    )
    table = summary(Books(daily, trades), inputs(["1101.1"])).set_index("book")
    full = table.loc["full"]
    assert (full["sales"], full["stops"]) == (7, 3)
    assert (full["limit_down_opens"], full["waited_days"]) == (2, 6)
    assert full["win_rate"] == pytest.approx(300 / 7)
    assert full["annual"] == pytest.approx(100 * (1.2 ** (245 / 9) - 1))
    assert full["drawdown"] == pytest.approx(-10.0)
    assert full["2016"] == pytest.approx(20.0)
    assert (table.loc["discounted", "sales"], table.loc["discounted", "stops"]) == (1, 1)
    assert table.loc["TAIEX_TR", "annual"] == pytest.approx(100 * (1.09 ** (245 / 9) - 1))
    assert table.loc["TAIEX_TR", "drawdown"] == 0.0


def test_exits_tell_the_six_ways_out_apart() -> None:
    found = exits(pd.DataFrame([BUY, *SALES]))
    assert found["exit"].tolist() == ["stop", "gap", "check", "cap", "owed", "delisted", "owed"]
    assert found["stock_id"].iloc[0] == "1102"
    assert (found["entered"].iloc[0], found["left"].iloc[0]) == (DAYS[0], DAYS[2])
    assert set(found["ledger"]) == {"full"}


def test_a_bought_stock_split_by_a_long_halt_is_refused() -> None:
    with pytest.raises(StudyDataError, match=r"splits in two: \['1101\.1', '1101\.2'\]"):
        run_books(inputs(["1101.1", "1101.2"]))
    assert len(run_books(inputs(["1101.1", "1102.1"])).trades) > 0
    assert len(run_books(inputs(["1101.1", "1101.2"], halt=True)).trades) > 0

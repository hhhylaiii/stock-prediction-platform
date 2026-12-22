"""The preregistered books run on the study's days, their figures and the tags' record."""

from collections import Counter
from dataclasses import dataclass

import pandas as pd

from apps.research.technical.book import Quotes, Side, simulate
from apps.research.technical.costs import GROSS, LEDGERS
from apps.research.technical.position import Reason
from apps.research.technical.rule_inputs import RuleInputs
from apps.research.technical.study_data import StudyDataError
from apps.research.technical.summary import by_year, figures
from apps.research.technical.tag_stats import LAST_EXIT, hold_returns, tag_record

OWED = "owed"


@dataclass(frozen=True)
class Books:
    """Both ledgers' daily worths and trades, told apart by the ledger column."""

    daily: pd.DataFrame
    trades: pd.DataFrame


def _refuse_split(quotes: Quotes, bought: set[str]) -> None:
    """The matrices split a stock in two around a year's halt; the old half never sells again."""
    codes = [stock.partition(".")[0] for stock in quotes.stocks]
    seen = Counter(
        code for code, any_bar in zip(codes, quotes.traded.any(axis=0), strict=True) if any_bar
    )
    split = sorted(stock for stock in bought if seen[stock.partition(".")[0]] > 1)
    if split:
        raise StudyDataError(f"bought stocks that a long halt splits in two: {split}")


def run_books(inputs: RuleInputs) -> Books:
    """Both ledgers' books; a stock whose bars are split over two columns is refused."""
    books = {costs.name: simulate(inputs.quotes, 0, costs) for costs in LEDGERS}
    _refuse_split(inputs.quotes, {name for book in books.values() for name in book.trades["stock"]})
    daily = [book.daily.assign(ledger=name) for name, book in books.items()]
    trades = [book.trades.assign(ledger=name) for name, book in books.items()]
    return Books(pd.concat(daily, ignore_index=True), pd.concat(trades, ignore_index=True))


def exits(trades: pd.DataFrame) -> pd.DataFrame:
    """Every sale's entry and exit day and why it left; OWED is one a closed day put off."""
    sales = trades[trades["side"] == Side.SELL]
    owed = (sales["waited"] > 0) & (sales["reason"] != Reason.DELISTED)
    return pd.DataFrame(
        {
            "ledger": sales["ledger"],
            "stock_id": sales["stock"].str.partition(".")[0],
            "entered": sales["entered"],
            "left": sales["day"],
            "exit": sales["reason"].astype(str).mask(owed, OWED),
        }
    )


def _performance(worths: pd.Series) -> dict[str, float]:
    returns = worths.pct_change().iloc[1:]
    return {**figures(returns, worths), **by_year(returns)}


def summary(books: Books, inputs: RuleInputs) -> pd.DataFrame:
    """Each ledger's figures and counts, then the index from the first signal day's close."""
    rows: list[dict[str, object]] = []
    for costs in LEDGERS:
        daily = books.daily[books.daily["ledger"] == costs.name].set_index("date")
        trades = books.trades[books.trades["ledger"] == costs.name]
        sales = trades[trades["side"] == Side.SELL]
        rows.append(
            {
                "book": costs.name,
                **_performance(daily["worth"]),
                "sales": len(sales),
                "win_rate": 100 * float((sales["net"] > 0).mean()),
                "stops": int(sales["reason"].isin([Reason.STOP, Reason.GAP]).sum()),
                "limit_down_opens": int(sales["limit_down_open"].sum()),
                "waited_days": int(sales["waited"].sum()),
            }
        )
    rows.append({"book": "TAIEX_TR", **_performance(inputs.index)})
    return pd.DataFrame(rows)


def tag_report(inputs: RuleInputs) -> dict[str, object]:
    """Every tag's five-day record, with the signal days it covers."""
    days = inputs.quotes.days
    gross = hold_returns(inputs.quotes, GROSS)
    net = {costs.name: hold_returns(inputs.quotes, costs) for costs in LEDGERS}
    return {
        "first_signal": days[0].isoformat(),
        "last_signal": days[-1 - LAST_EXIT].isoformat(),
        "priced_to": days[-1].isoformat(),
        "tags": {
            name: tag_record(gross, net, inputs.pool, inputs.peers[name], tag)
            for name, tag in inputs.tags.items()
        },
    }

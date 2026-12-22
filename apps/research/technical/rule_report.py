"""The preregistered books run on the study's days, their figures and the tags' record."""

from dataclasses import dataclass

import pandas as pd

from apps.research.technical.book import Side, simulate
from apps.research.technical.costs import GROSS, LEDGERS
from apps.research.technical.position import Reason
from apps.research.technical.rule_inputs import RuleInputs
from apps.research.technical.summary import by_year, figures
from apps.research.technical.tag_stats import LAST_EXIT, hold_returns, tag_record


@dataclass(frozen=True)
class Books:
    """Both ledgers' daily worths and trades, told apart by the ledger column."""

    daily: pd.DataFrame
    trades: pd.DataFrame


def run_books(inputs: RuleInputs) -> Books:
    books = {costs.name: simulate(inputs.quotes, 0, costs) for costs in LEDGERS}
    daily = [book.daily.assign(ledger=name) for name, book in books.items()]
    trades = [book.trades.assign(ledger=name) for name, book in books.items()]
    return Books(pd.concat(daily, ignore_index=True), pd.concat(trades, ignore_index=True))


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
                "stops": int((sales["reason"] == Reason.STOP).sum()),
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

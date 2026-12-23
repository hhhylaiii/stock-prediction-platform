"""Rows of the technical list and its two books for API and page tests; every code is a fake."""

from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

from apps.research.models import (
    BookPhase,
    BookStatus,
    TechnicalBookDay,
    TechnicalModel,
    TechnicalSignal,
    TechnicalTrade,
)
from apps.research.technical.daybook import RULE_VERSION
from apps.research.technical.models import TechnicalBook

FULL, MAIN = TechnicalBook.FULL, TechnicalBook.DISCOUNTED


def add_model(first_signal: date) -> TechnicalModel:
    return TechnicalModel.objects.create(
        run_id=f"technical-{first_signal}",
        as_of=date(2026, 10, 1),
        train_start=date(2011, 1, 14),
        train_end=date(2026, 9, 15),
        rows=1,
        path=f"technical/technical-{first_signal}.txt",
        sha256="0" * 64,
        recipe={},
        first_signal=first_signal,
    )


def keep(stock: str, check: date, **changes: Any) -> dict[str, Any]:
    return {
        "stock_id": stock,
        "next_action": "keep",
        "reason": None,
        "next_check_date": check.isoformat(),
        "next_check_kind": "check",
        "check_deferred": False,
        "sell_due_since": None,
        **changes,
    }


def sell(stock: str, reason: str, since: date | None = None) -> dict[str, Any]:
    return {
        "stock_id": stock,
        "next_action": "sell",
        "reason": reason,
        "next_check_date": None,
        "next_check_kind": None,
        "check_deferred": False,
        "sell_due_since": since.isoformat() if since else None,
    }


def add_lists(
    signal: date,
    trade: date,
    main: Sequence[Mapping[str, Any]] = (),
    full: Sequence[Mapping[str, Any]] | None = None,
    pool: int = 500,
    scored: int = 480,
    **changes: Any,
) -> None:
    """Both books' lists of a day; without scores the day has no predictions."""
    status = BookStatus.LISTED if scored else BookStatus.NO_PREDICTION
    TechnicalBookDay.objects.bulk_create(
        TechnicalBookDay(
            **{
                "book": book,
                "signal_date": signal,
                "phase": BookPhase.LIST,
                "trade_date": trade,
                "status": status,
                "rule_version": RULE_VERSION,
                "pool_count": pool,
                "scored_count": scored,
                "platform_run_id": "rank-2026-10.h5" if scored else "",
                "technical_run": TechnicalModel.objects.order_by("first_signal").first(),
                "actions": [dict(action) for action in actions],
                **changes,
            }
        )
        for book, actions in ((FULL, main if full is None else full), (MAIN, main))
    )


def add_fills(signal: date, trade: date, main: float, full: float, traded: float = 0.0) -> None:
    TechnicalBookDay.objects.bulk_create(
        TechnicalBookDay(
            book=book,
            signal_date=signal,
            phase=BookPhase.FILL,
            trade_date=trade,
            status=BookStatus.TRADED,
            rule_version=RULE_VERSION,
            value=value,
            cash=0.1,
            held=1,
            buys=1,
            sells=0,
            traded=traded,
            ledger=[],
        )
        for book, value in ((FULL, full), (MAIN, main))
    )


def add_signal(day: date, stock: str, order: int | None, **changes: Any) -> TechnicalSignal:
    fields: dict[str, Any] = {
        "tech_score": 0.52,
        "tech_pct": 0.9,
        "platform_pct": 0.8,
        "platform_pct_universe": 0.97,
        "pct_sum": 1.7,
        "rank_pct": 0.95,
        "entry_ref": 100.0,
        "atr": 2.0,
        "stop": 94.0,
        "target_ref": 112.0,
        "tags": [],
    }
    return TechnicalSignal.objects.create(
        date=day, stock_id=stock, buy_order=order, **{**fields, **changes}
    )


def add_trade(signal: date, entry: date, stock: str, **changes: Any) -> TechnicalTrade:
    fields: dict[str, Any] = {
        "entry_price": 100.0,
        "atr": 2.0,
        "stop": 94.0,
        "target_ref": 112.0,
        "spent_full": 0.05,
        "spent_discounted": 0.05,
    }
    return TechnicalTrade.objects.create(
        signal_date=signal, entry_date=entry, stock_id=stock, **{**fields, **changes}
    )


def left(day: date, reason: str = "check", **changes: Any) -> dict[str, Any]:
    """The columns of a trade both books have left."""
    return {
        "exit_date": day,
        "exit_reason": reason,
        "waited": 0,
        "limit_down_open": False,
        "exit_price": 103.0,
        "net_full": 0.02,
        "net_discounted": 0.025,
        **changes,
    }

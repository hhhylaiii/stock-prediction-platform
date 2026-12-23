from datetime import date
from typing import Any

import pytest
from django.db import IntegrityError, connection, transaction
from django.db.models import Model, ProtectedError

from apps.research.models import (
    TechnicalBookDay,
    TechnicalModel,
    TechnicalSignal,
    TechnicalTrade,
)
from tests.market.schema import index_columns, primary_key_columns

pytestmark = pytest.mark.django_db
DAY = date(2026, 12, 23)
NEXT = date(2026, 12, 24)
NAN = float("nan")


def signal(**changes: Any) -> TechnicalSignal:
    fields: dict[str, Any] = {
        "date": DAY,
        "stock_id": "1101",
        "tech_score": 0.52,
        "tech_pct": 0.9,
        "platform_pct": 0.8,
        "platform_pct_universe": 0.97,
        "pct_sum": 1.7,
        "rank_pct": 0.95,
        "buy_order": 1,
        "entry_ref": 40.0,
        "atr": 1.0,
        "stop": 37.0,
        "target_ref": 46.0,
        "support": 38.0,
        "support_date": date(2026, 12, 1),
        "resistance": 44.0,
        "resistance_date": date(2026, 11, 2),
        "tags": ["long_black"],
    }
    return TechnicalSignal(**{**fields, **changes})


def trade(**changes: Any) -> TechnicalTrade:
    fields: dict[str, Any] = {
        "signal_date": DAY,
        "stock_id": "1101",
        "entry_date": NEXT,
        "entry_price": 40.0,
        "atr": 1.0,
        "stop": 37.0,
        "target_ref": 46.0,
        "spent_full": 0.1,
        "spent_discounted": 0.1,
    }
    return TechnicalTrade(**{**fields, **changes})


EXIT: dict[str, Any] = {
    "exit_date": NEXT,
    "exit_reason": "stop",
    "waited": 0,
    "limit_down_open": False,
    "exit_price": 37.0,
    "net_full": -0.08,
    "net_discounted": -0.07,
}


@pytest.fixture
def model() -> TechnicalModel:
    return TechnicalModel.objects.create(
        run_id="technical-2026-12-22",
        as_of=date(2026, 12, 22),
        train_start=date(2011, 1, 14),
        train_end=date(2026, 12, 7),
        rows=1,
        path="technical/technical-2026-12-22.txt",
        sha256="0" * 64,
        recipe={},
        first_signal=DAY,
    )


def listed(**changes: Any) -> TechnicalBookDay:
    fields: dict[str, Any] = {
        "book": "tech-full",
        "signal_date": DAY,
        "phase": "list",
        "trade_date": NEXT,
        "status": "listed",
        "rule_version": "v",
        "pool_count": 500,
        "scored_count": 480,
        "platform_run_id": "rank.h5",
        "technical_run_id": "technical-2026-12-22",
        "actions": [],
    }
    return TechnicalBookDay(**{**fields, **changes})


FILL: dict[str, Any] = {
    "phase": "fill",
    "status": "traded",
    "pool_count": None,
    "scored_count": None,
    "platform_run_id": "",
    "technical_run_id": None,
    "actions": None,
    "value": 1.0,
    "cash": 1.0,
    "held": 0,
    "buys": 0,
    "sells": 0,
    "traded": 0.0,
    "ledger": [],
}


def refused(row: Model, constraint: str) -> None:
    with pytest.raises(IntegrityError, match=constraint), transaction.atomic():
        row.save(force_insert=True)


def test_the_keys_and_indexes_are_the_designed_ones() -> None:
    assert primary_key_columns("technical_signal") == [["date", "stock_id"]]
    assert ["stock_id", "date"] in index_columns("technical_signal")
    assert primary_key_columns("technical_trade") == [["signal_date", "stock_id"]]
    assert primary_key_columns("technical_book_day") == [["book", "signal_date", "phase"]]


def test_whole_rows_are_accepted(model: TechnicalModel) -> None:
    unranked = {"platform_pct": None, "pct_sum": None, "rank_pct": None, "buy_order": None}
    no_atr = {"atr": None, "stop": None, "target_ref": None, "buy_order": None}
    bare = dict.fromkeys(("support", "support_date", "resistance", "resistance_date"))
    signal().save(force_insert=True)
    signal(stock_id="1102", **unranked).save(force_insert=True)
    signal(stock_id="1103", **no_atr, **bare, tags=[]).save(force_insert=True)
    signal(stock_id="1104", buy_order=2).save(force_insert=True)
    trade().save(force_insert=True)
    trade(stock_id="1102", **EXIT).save(force_insert=True)
    trade(stock_id="1103", spent_full=None, **{**EXIT, "net_full": None}).save(force_insert=True)
    gone = {**EXIT, "exit_reason": "delisted", "exit_price": None}
    trade(stock_id="1104", **gone).save(force_insert=True)
    listed().save(force_insert=True)
    empty = {"status": "no_prediction", "scored_count": 0, "platform_run_id": ""}
    listed(book="tech-discounted", **empty).save(force_insert=True)
    listed(**FILL).save(force_insert=True)
    listed(book="tech-discounted", **{**FILL, "status": "idle"}).save(force_insert=True)


@pytest.mark.parametrize(
    ("changes", "constraint"),
    [
        ({"tech_score": NAN}, "finite"),
        ({"tech_pct": 1.01}, "unit_interval"),
        ({"rank_pct": -0.1}, "unit_interval"),
        ({"pct_sum": 2.1}, "sum_range"),
        ({"platform_pct": None}, "rank_needs_platform"),
        ({"rank_pct": None, "buy_order": None}, "rank_needs_platform"),
        ({"stop": None}, "stop_needs_atr"),
        ({"buy_order": None}, "buy_order_of_ranked"),
        ({"buy_order": 0}, "buy_order_of_ranked"),
        ({"atr": None, "stop": None, "target_ref": None}, "buy_order_of_ranked"),
        ({"platform_pct": None, "pct_sum": None, "rank_pct": None}, "buy_order_of_ranked"),
        ({"support": None}, "support_dated"),
        ({"support_date": None}, "support_dated"),
        ({"support_date": DAY}, "support_dated"),
        ({"resistance_date": None}, "resistance_dated"),
    ],
)
def test_a_broken_signal_is_refused(changes: dict[str, Any], constraint: str) -> None:
    refused(signal(**changes), f"technical_signal_{constraint}")


def test_two_stocks_cannot_share_a_place_in_the_buy_order() -> None:
    signal().save(force_insert=True)
    refused(signal(stock_id="1102"), "technical_signal_buy_order_unique")


@pytest.mark.parametrize(
    ("changes", "constraint"),
    [
        ({"stop": NAN}, "finite"),
        ({"entry_date": DAY}, "days_ordered"),
        ({**EXIT, "exit_date": DAY}, "days_ordered"),
        ({"spent_full": None, "spent_discounted": None}, "bought_by_a_book"),
        ({**EXIT, "waited": None}, "exit_complete"),
        ({**EXIT, "exit_reason": ""}, "exit_complete"),
        ({**EXIT, "exit_reason": "sold"}, "exit_complete"),
        ({**EXIT, "limit_down_open": None}, "exit_complete"),
        ({"exit_reason": "stop", "exit_price": 37.0}, "exit_complete"),
        ({**EXIT, "exit_price": None}, "priced_unless_delisted"),
        ({**EXIT, "exit_reason": "delisted"}, "priced_unless_delisted"),
        ({"exit_price": 37.0}, "priced_unless_delisted"),
        ({**EXIT, "net_full": None}, "net_full_of_exit"),
        ({**EXIT, "spent_discounted": None}, "net_discounted_of_exit"),
        ({"net_full": 0.1}, "net_full_of_exit"),
    ],
)
def test_a_broken_trade_is_refused(changes: dict[str, Any], constraint: str) -> None:
    refused(trade(**changes), f"technical_trade_{constraint}")


@pytest.mark.parametrize(
    ("changes", "constraint"),
    [
        ({"book": "tech"}, "book_known"),
        ({**FILL, "status": "listed"}, "status_of_phase"),
        ({"trade_date": DAY}, "trades_after_signal"),
        ({"actions": None}, "phase_fields"),
        ({"technical_run_id": None}, "phase_fields"),
        ({"value": 1.0}, "phase_fields"),
        ({**FILL, "ledger": None}, "phase_fields"),
        ({**FILL, "traded": None}, "phase_fields"),
        ({**FILL, "platform_run_id": "rank.h5"}, "phase_fields"),
        ({**FILL, "pool_count": 1}, "phase_fields"),
        ({"scored_count": 0}, "listed_when_scored"),
        ({"status": "no_prediction"}, "listed_when_scored"),
        ({"scored_count": 501}, "listed_when_scored"),
        ({"platform_run_id": ""}, "listed_when_scored"),
        ({**FILL, "value": NAN}, "finite"),
    ],
)
def test_a_broken_book_day_is_refused(
    model: TechnicalModel, changes: dict[str, Any], constraint: str
) -> None:
    refused(listed(**changes), f"technical_book_day_{constraint}")


def test_a_model_that_a_list_names_cannot_be_deleted(model: TechnicalModel) -> None:
    listed().save(force_insert=True)
    with pytest.raises(ProtectedError):
        model.delete()


def test_a_stored_ledger_keeps_its_order_and_every_bit(model: TechnicalModel) -> None:
    ledger = [
        {"stock_id": stock, "worth": worth}
        for stock, worth in (("9958", 0.1 + 0.2), ("1101", 1 / 3), ("2002", 1e-17 / 7))
    ]
    row = {**FILL, "ledger": ledger, "cash": 0.1 * 3, "value": 2 / 3}
    listed(**row).save(force_insert=True)
    with connection.cursor() as cursor:
        cursor.execute("SELECT jsonb_typeof(ledger) FROM technical_book_day")
        assert cursor.fetchone() == ("array",)
    found = TechnicalBookDay.objects.get()
    assert (found.ledger, found.cash, found.value) == (ledger, 0.1 * 3, 2 / 3)

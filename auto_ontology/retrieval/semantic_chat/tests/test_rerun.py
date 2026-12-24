# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""A saved answer's query run again (:meth:`SemanticChat.rerun`) against the
fake gateway serving the wwi project: it asks no model, is checked as a
question's query is, and says apart a query the served build refuses from a
semantic layer that fails."""

from __future__ import annotations

import json
from typing import Any

import pytest
import yaml

from auto_ontology.hopsworks.semantic_project import (
    Project,
    QueryRequest,
    TimeRange,
)
from auto_ontology.hopsworks.tests.semantic_fakes import FakeSemanticLayerError
from auto_ontology.retrieval.semantic_chat.chat import (
    MAX_ROWS,
    QueryFailed,
    QueryRefused,
    SemanticChat,
)
from auto_ontology.retrieval.semantic_chat.tests.support import (
    GENERATED,
    TOKEN,
    FakeAsk,
    chat,
    wwi_system,
)

CUSTOMER_KEY = [("sales_orders", "customer_id")]


def _record(**fields: Any) -> dict[str, Any]:
    """A request as an answer's ``semantic_query`` keeps it."""
    fields.setdefault("table", "sales_orders")
    return QueryRequest(
        **{
            name: tuple(value) if isinstance(value, list) else value
            for name, value in fields.items()
        }
    ).record()


def _executed(fake: Any) -> list[str]:
    return [call[2] for call in fake.calls if call[0] == "execute"]


def _rerun(
    chat_: SemanticChat, record: dict[str, Any], *args: Any, token: str | None = TOKEN
) -> dict[str, Any]:
    return chat_.rerun(record, *args, token=token)


def test_a_stored_query_is_run_again_without_a_model() -> None:
    fake, _ = wwi_system()
    fake.rows = lambda statement: [
        {"status": "Delivered", "order_count": 31},
        {"status": "Cancelled", "order_count": 4},
    ]
    fake.answered = {"cache": "hit"}
    ask = FakeAsk([])
    stored = _record(
        metrics=["order_count"],
        group_by=["status"],
        order_by=["-order_count"],
        time_range=TimeRange("order_date", "2025-03-01", "2025-03-31"),
    )

    answer = _rerun(chat(fake, ask), stored)

    assert ask.asked == []
    sent = (
        "SELECT status AS status, AGG(order_count) AS order_count FROM sales_orders "
        "WHERE order_date >= DATE '2025-03-01' AND "
        "order_date <= DATE '2025-03-31' GROUP BY 1 ORDER BY 2 DESC LIMIT 1001"
    )
    assert fake.gateway_calls() == [
        ("catalog", TOKEN),
        ("sql", TOKEN, sent),
        ("execute", TOKEN, sent),
    ]
    assert json.loads(answer["sql_response_from_db"][0]) == fake.rows("")
    assert answer["sql_columns"] == ["status", "order_count"]
    record = answer["semantic_query"]
    assert record["request"] == stored
    assert (record["kind"], record["project"], record["build"]) == (
        "metric_query",
        "sales_ontology_p3",
        100,
    )
    assert (record["rows"], record["cut"], record["cache"]) == (2, False, "hit")
    assert record["sql"] == answer["sql_code"]
    assert record["statement"] == sent
    assert answer["sql_code"] == f"/* compiled */ {sent}"


def test_a_listing_keeps_its_kind_and_at_most_a_thousand_rows() -> None:
    fake, _ = wwi_system()
    fake.rows = lambda statement: [{"name": str(i)} for i in range(1500)]
    stored = _record(table="sales_products", group_by=["name"], limit=MAX_ROWS + 1)

    answer = _rerun(chat(fake, FakeAsk([])), stored, "listing")

    record = answer["semantic_query"]
    assert (record["kind"], record["rows"], record["cut"]) == ("listing", 1500, True)
    assert len(json.loads(answer["sql_response_from_db"][0])) == MAX_ROWS


def test_a_metric_the_served_build_no_longer_has_is_refused_and_runs_nothing() -> None:
    fake, _ = wwi_system()
    the_chat = chat(fake, FakeAsk([]))
    stored = _record(metrics=["order_count"], group_by=["status"])
    _rerun(the_chat, stored)
    project = yaml.safe_load(fake.files[GENERATED])
    for dataset in project["knowledge"]["datasets"]:
        dataset["calculations"] = [
            c for c in dataset["calculations"] if c["name"] != "order_count"
        ]
    fake.serve({GENERATED: yaml.safe_dump(project)})

    with pytest.raises(QueryRefused, match="has no metric order_count"):
        _rerun(the_chat, stored)

    assert len(_executed(fake)) == 1, "only the run on the earlier build"


def test_a_group_by_the_table_does_not_offer_is_refused() -> None:
    fake, _ = wwi_system()
    stored = _record(metrics=["order_count"], group_by=["product.name"])

    with pytest.raises(QueryRefused, match="product.name is not a group-by of"):
        _rerun(chat(fake, FakeAsk([])), stored)

    assert not [c for c in fake.calls if c[0] in ("sql", "execute")]


def test_a_period_kept_without_the_date_it_bounds_is_refused_and_runs_nothing() -> None:
    """A request kept before its time range named the date it bounds is
    not run over every date, nor over a date guessed for it."""
    fake, _ = wwi_system()
    stored = _record(metrics=["order_count"], group_by=["status"])
    stored["time_range"] = {"start": "2025-03-01", "end": "2025-03-31"}

    with pytest.raises(QueryRefused) as refused:
        _rerun(chat(fake, FakeAsk([])), stored)

    assert str(refused.value) == (
        "its period was kept without the date it bounds: ask the question again"
    )
    assert not [c for c in fake.calls if c[0] in ("sql", "execute")]


def test_a_query_over_a_key_tagged_pii_runs_like_any_other() -> None:
    fake, _ = wwi_system(pii=CUSTOMER_KEY)
    stored = _record(metrics=["order_count"], group_by=["customer_id"])

    answer = _rerun(chat(fake, FakeAsk([])), stored)

    assert _executed(fake) == [
        "SELECT customer_id AS customer_id, AGG(order_count) AS order_count "
        "FROM sales_orders GROUP BY 1 LIMIT 1001"
    ]
    assert answer["semantic_query"]["request"] == stored


def test_a_plan_the_gateway_refuses_is_a_refusal_of_the_query() -> None:
    fake, _ = wwi_system()
    fake.sql_refusals = ["the statement nests too deeply"]
    stored = _record(metrics=["order_count"], group_by=["order_date:day"])

    with pytest.raises(QueryRefused, match="nests too deeply"):
        _rerun(chat(fake, FakeAsk([])), stored)

    assert _executed(fake) == []


def test_a_query_the_gateway_fails_is_a_failure_not_a_refusal() -> None:
    fake, _ = wwi_system()
    fake.failing_metrics = {"sales_orders.order_count": "the query failed on Trino"}

    with pytest.raises(QueryFailed, match="could not run the query.*Trino"):
        _rerun(chat(fake, FakeAsk([])), _record(metrics=["order_count"]))


def test_no_served_build_and_a_gateway_that_does_not_answer_are_failures() -> None:
    fake, _ = wwi_system()
    the_chat = chat(fake, FakeAsk([]))
    stored = _record(metrics=["order_count"])

    fake.current_build_id = None
    with pytest.raises(QueryFailed, match="serves no build"):
        _rerun(the_chat, stored)

    def down() -> Any:
        raise FakeSemanticLayerError(503, "the gateway is restarting")

    fake.catalog = lambda table=None, as_member=None: down()  # type: ignore[method-assign]
    with pytest.raises(QueryFailed, match="does not answer.*restarting"):
        _rerun(the_chat, stored)


def test_a_system_without_a_semantic_project_is_a_failure() -> None:
    nothing = SemanticChat(open_project=lambda: None, write=None, cite=None)

    with pytest.raises(QueryFailed, match="no semantic project yet"):
        _rerun(nothing, _record(metrics=["order_count"]))


def test_a_semantic_project_that_cannot_be_opened_is_a_failure() -> None:
    def unreachable() -> Any:
        raise ConnectionError("Hopsworks does not answer")

    closed = SemanticChat(open_project=unreachable, write=None, cite=None)

    with pytest.raises(QueryFailed, match="cannot be opened: Hopsworks does not"):
        _rerun(closed, _record(metrics=["order_count"]))


def test_without_a_member_token_nothing_is_asked_of_the_semantic_layer() -> None:
    fake, _ = wwi_system()

    with pytest.raises(QueryFailed, match="no member token"):
        _rerun(chat(fake, FakeAsk([])), _record(metrics=["order_count"]), token=None)

    assert fake.calls == []


def test_each_member_is_given_their_own_catalog_and_rows_with_their_own_token() -> None:
    """Two members refresh the same query through one chat: neither is
    answered from what the other was given."""
    fake, _ = wwi_system()
    the_chat = chat(fake, FakeAsk([]))
    stored = _record(metrics=["order_count"])

    for token in ("t-ann", "t-bob"):
        the_chat.rerun(stored, token=token)

    assert [call[:2] for call in fake.gateway_calls()] == [
        ("catalog", "t-ann"),
        ("sql", "t-ann"),
        ("execute", "t-ann"),
        ("catalog", "t-bob"),
        ("sql", "t-bob"),
        ("execute", "t-bob"),
    ]


def test_a_query_is_checked_on_the_build_its_member_is_served() -> None:
    """The process's login is on the build that has the metric, the member
    on the one that does not, then the other way round."""
    fake, _ = wwi_system()
    with_orders = fake.current_build_id
    project = yaml.safe_load(fake.files[GENERATED])
    for dataset in project["knowledge"]["datasets"]:
        dataset["calculations"] = [
            c for c in dataset["calculations"] if c["name"] != "order_count"
        ]
    without = fake.serve({GENERATED: yaml.safe_dump(project)})
    the_chat = chat(fake, FakeAsk([]))
    stored = _record(metrics=["order_count"])

    fake.sessions = {None: with_orders, TOKEN: without}
    with pytest.raises(QueryRefused, match="has no metric order_count"):
        _rerun(the_chat, stored)
    fake.sessions = {None: without, TOKEN: with_orders}
    answer = _rerun(the_chat, stored)

    assert answer["semantic_query"]["build"] == with_orders


def test_a_member_the_gateway_refuses_leaves_the_project_open_for_the_next() -> None:
    fake, _ = wwi_system()
    fake.tokens = {TOKEN}
    opened: list[int] = []

    def open_project() -> Project:
        opened.append(1)
        return Project(fake)

    the_chat = SemanticChat(open_project=open_project, write=None, cite=None)
    stored = _record(metrics=["order_count"])

    with pytest.raises(QueryFailed, match="the member token is refused"):
        _rerun(the_chat, stored, token="expired")
    _rerun(the_chat, stored)

    assert len(opened) == 1


def test_a_row_cap_below_the_apps_own_marks_the_answer_cut() -> None:
    fake, _ = wwi_system()
    fake.rows = lambda statement: [{"name": str(i)} for i in range(500)]
    fake.answered = {"truncated": True}
    stored = _record(table="sales_products", group_by=["name"])

    answer = _rerun(chat(fake, FakeAsk([])), stored, "listing")

    record = answer["semantic_query"]
    assert (record["rows"], record["cut"], record["truncated"]) == (500, True, True)
    assert "the first 500 of more than 500 rows" in answer["response"]


def test_a_token_the_gateway_refuses_is_a_failure() -> None:
    fake, _ = wwi_system()
    fake.tokens = {"good"}

    with pytest.raises(QueryFailed, match="the member token is refused"):
        _rerun(chat(fake, FakeAsk([])), _record(metrics=["order_count"]))

    assert {call[1] for call in fake.gateway_calls()} == {TOKEN}, "never as the app"

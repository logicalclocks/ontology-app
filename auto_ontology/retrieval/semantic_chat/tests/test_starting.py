# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""A starting question asked as it is written: found among the suggestions,
answered by its saved query with no plan, and a turn the next question
builds on."""

from __future__ import annotations

import json
from typing import Any

import pytest

from auto_ontology.retrieval.semantic_chat import earlier, plan, starting
from auto_ontology.retrieval.semantic_chat.chat import (
    QUERY,
    QueryFailed,
    QueryRefused,
    SemanticChat,
)
from auto_ontology.retrieval.semantic_chat.tests.support import (
    TOKEN,
    FakeAsk,
    chat,
    wwi_system,
)

QUERY_OF = {
    "name": "orders_by_status",
    "question": "How many orders are there by status?",
    "table": "sales_orders",
    "metrics": ["order_count"],
    "group_by": ["status"],
    "where": [],
    "order_by": ["-order_count"],
    "limit": None,
    "sql": "SELECT 1",
    "database": "wwi",
}


def _asked(
    chat_: SemanticChat, question: str, query: dict[str, Any], token: str | None = TOKEN
) -> list[dict[str, Any]]:
    return list(chat_.starting(question, query, token=token))


def _suggestion(state: str = "suggested", **query: Any) -> dict[str, Any]:
    return {
        "id": f"id-{state}",
        "name": "Orders by status",
        "state": state,
        "structured_query": {**QUERY_OF, **query},
    }


@pytest.mark.parametrize(
    "asked",
    [
        "How many orders are there by status?",
        "  how many orders are there   by status ",
        "HOW MANY ORDERS ARE THERE BY STATUS??",
    ],
)
def test_a_starting_question_is_found_as_it_is_written(asked: str) -> None:
    assert starting.find(asked, [_suggestion()]) == QUERY_OF


@pytest.mark.parametrize(
    "asked", ["How many orders are there by status and month?", "orders by status", ""]
)
def test_another_question_is_no_starting_question(asked: str) -> None:
    assert starting.find(asked, [_suggestion()]) is None


def test_a_rejected_suggestion_answers_nothing_and_a_certified_one_comes_first() -> (
    None
):
    asked = QUERY_OF["question"]

    assert starting.find(asked, [_suggestion("rejected")]) is None
    found = starting.find(
        asked,
        [_suggestion(name="suggested_one"), _suggestion("certified", name="certified")],
    )
    assert found is not None and found["name"] == "certified"


def test_a_suggestion_without_a_question_is_asked_by_its_name() -> None:
    suggestion = _suggestion(question=None)

    assert starting.find("orders by status", [suggestion]) is not None


def test_its_query_is_the_request_and_its_kind() -> None:
    assert starting.request_of(QUERY_OF) == {
        "table": "sales_orders",
        "metrics": ["order_count"],
        "group_by": ["status"],
        "where": [],
        "order_by": ["-order_count"],
        "limit": None,
    }
    assert starting.kind_of(QUERY_OF) == plan.METRIC_QUERY
    assert starting.kind_of({**QUERY_OF, "metrics": []}) == plan.LISTING


def test_its_saved_query_answers_it_with_no_plan() -> None:
    fake, _ = wwi_system()
    fake.rows = lambda statement: [
        {"status": "Delivered", "order_count": 31},
        {"status": "Cancelled", "order_count": 4},
    ]
    ask = FakeAsk([])
    worded: list[str] = []

    def write(prompt: str) -> str:
        worded.append(prompt)
        return "Most orders were delivered."

    events = _asked(chat(fake, ask, write=write), QUERY_OF["question"], QUERY_OF)

    assert ask.asked == [], "no plan is asked for"
    assert [e["type"] for e in events] == ["step", "sql", "step", "result"]
    assert events[0] == {
        "type": "step",
        "phase": "start",
        "node": QUERY,
        "thought": None,
    }
    assert events[2]["thought"] == (
        "2 rows from the saved query orders_by_status, with no plan"
    )
    answer = events[3]["answer"]
    assert answer["response"] == "Most orders were delivered."
    assert QUERY_OF["question"] in worded[0]
    assert json.loads(answer["sql_response_from_db"][0]) == fake.rows("")
    record = answer["semantic_query"]
    assert record["kind"] == plan.METRIC_QUERY
    assert record["saved_query"] == "orders_by_status"
    assert record["request"]["metrics"] == ["order_count"]
    # Written from the request over the catalog served now, not the statement
    # it was stored with.
    assert record["statement"] == (
        "SELECT status AS status, AGG(order_count) AS order_count FROM sales_orders "
        "GROUP BY 1 ORDER BY 2 DESC LIMIT 1001"
    )
    assert {call[1] for call in fake.gateway_calls()} == {TOKEN}
    assert events[1]["semantic_query"] == record


def test_its_answer_is_a_turn_the_next_question_builds_on() -> None:
    fake, _ = wwi_system()
    fake.rows = lambda statement: [{"status": "Delivered", "order_count": 31}]
    (*_, result) = _asked(chat(fake, FakeAsk([])), QUERY_OF["question"], QUERY_OF)
    answer = result["answer"]

    (turn,) = earlier.turns(
        [
            {
                "question": QUERY_OF["question"],
                "response": answer["response"],
                "semantic_query": answer["semantic_query"],
                "message_id": "m-1",
                "shown": {
                    "shown": "table",
                    "columns": ["status", "order_count"],
                    "rows": json.loads(answer["sql_response_from_db"][0]),
                    "title": None,
                },
            }
        ]
    )

    assert turn.kind == plan.METRIC_QUERY
    assert turn.request is not None and turn.request.metrics == ("order_count",)
    assert turn.rows == ({"status": "Delivered", "order_count": 31},)
    assert "order_count" in plan.conversation_part([turn])


def test_a_saved_query_the_served_build_refuses_ends_its_step_and_raises() -> None:
    fake, _ = wwi_system()
    events: list[dict[str, Any]] = []

    with pytest.raises(QueryRefused, match="has no metric no_such_metric"):
        for event in chat(fake, FakeAsk([])).starting(
            "Anything?",
            {**QUERY_OF, "metrics": ["no_such_metric"]},
            token=TOKEN,
        ):
            events.append(event)

    assert [(e["type"], e["phase"]) for e in events] == [
        ("step", "start"),
        ("step", "end"),
    ]
    assert events[1]["thought"].startswith("The saved query did not run:")


def test_without_a_member_token_it_is_not_run() -> None:
    fake, _ = wwi_system()
    with pytest.raises(QueryFailed, match="no member token"):
        _asked(chat(fake, FakeAsk([])), QUERY_OF["question"], QUERY_OF, token=None)
    assert fake.gateway_calls() == []

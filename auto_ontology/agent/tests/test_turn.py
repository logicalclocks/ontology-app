# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""A turn of the agent, made of the events the app's chat streams."""

from __future__ import annotations

import uuid

from auto_ontology.agent import turn as turns

CONVERSATION = uuid.UUID("11111111-2222-3333-4444-555555555555")
MESSAGE = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
APP = "https://host/hopsworks-api/pythonapp/shop/bank/"


def _step(node: str, phase: str, thought: str | None = None) -> dict:
    return {
        "type": "step",
        "node": node,
        "label": node.replace("_", " "),
        "phase": phase,
        "thought": thought,
    }


def _result(**answer: object) -> dict:
    return {
        "type": "result",
        "message_id": MESSAGE,
        "answer": {"response": "Sales were 12.", **answer},
    }


def _all(turn: turns.Turn, events: list[dict]) -> list[turns.Action]:
    actions = [action for event in events for action in turn.take(event)]
    return [*actions, *turn.closing()]


def test_a_query_answer_opens_and_closes_its_steps_and_links_the_kept_answer() -> None:
    turn = turns.Turn(CONVERSATION, APP)

    actions = _all(
        turn,
        [
            _step("semantic_retrieve", "start"),
            _step("semantic_retrieve", "end", "3 metrics"),
            _step("semantic_query", "start"),
            {
                "type": "sql",
                "sql": "SELECT 1",
                "semantic_query": {"kind": "metric_query"},
            },
            _step("semantic_query", "end", "1 row"),
            _result(
                sql_code="SELECT 1",
                sql_response_from_db=[{"sales": "12"}],
                semantic_query={
                    "kind": "metric_query",
                    "request": {"metrics": ["sales"]},
                },
            ),
            {"type": "charts", "content": "```chart {}```", "sql_response": "[]"},
        ],
    )

    opened = [a for a in actions if isinstance(a, turns.Opened)]
    closed = [a for a in actions if isinstance(a, turns.Closed)]
    assert [(o.node, o.lookup) for o in opened] == [
        ("semantic_retrieve", True),
        ("semantic_query", False),
    ]
    assert [c.key for c in closed] == [o.key for o in opened]
    assert closed[0].thought == "3 metrics"
    assert closed[1].detail == {
        "sql": "SELECT 1",
        "semantic_query": {"kind": "metric_query"},
    }
    reply = turn.reply()
    link = f"{APP}#/chat?focus={CONVERSATION}&message={MESSAGE}"
    assert (
        reply.text
        == f"Sales were 12.\n\n[Open this answer in the ontology app]({link})"
    )
    assert "".join(a.text for a in actions if isinstance(a, turns.Said)) == reply.text
    assert reply.metadata == {
        "ontology": {
            "conversation_id": str(CONVERSATION),
            "message_id": MESSAGE,
            "kind": "metric_query",
            "metrics": ["sales"],
            "sql": "SELECT 1",
        }
    }
    found = turns.REFERENCE.search(reply.text)
    assert found is not None
    assert found.group("conversation") == str(CONVERSATION)
    assert found.group("message") == MESSAGE
    assert reply.text[: found.start()] == "Sales were 12."


def test_an_answer_that_kept_nothing_to_show_has_no_link() -> None:
    turn = turns.Turn(CONVERSATION, APP)

    _all(turn, [_result(semantic_query={"kind": "information"})])

    assert turn.reply().text == "Sales were 12."


def test_an_answer_from_documents_cites_its_passages_and_links_them() -> None:
    turn = turns.Turn(CONVERSATION, None)
    sources = {
        "passages": [
            {
                "number": 1,
                "name": "Glossary.pdf",
                "link": "https://host/file",
                "page": 4,
                "quote": "A dispute is ...",
            },
            {"number": None, "name": "Only the query used it", "quote": "..."},
        ]
    }

    _all(turn, [{**_result(), "sources": sources}])

    reply = turn.reply()
    assert reply.citations == [
        {
            "number": 1,
            "title": "Glossary.pdf",
            "url": "https://host/file",
            "page": 4,
            "text": "A dispute is ...",
        }
    ]
    assert reply.text.endswith(f"(../#/chat?focus={CONVERSATION}&message={MESSAGE})")


def test_a_step_left_open_by_a_new_one_or_by_the_answer_is_closed() -> None:
    turn = turns.Turn(CONVERSATION)

    actions = _all(
        turn,
        [
            _step("semantic_plan", "start"),
            _step("semantic_query", "start"),
            _step("semantic_explain", "end", "from the rows"),
            _result(),
        ],
    )

    kinds = [type(a).__name__ for a in actions]
    assert kinds == ["Opened", "Closed", "Opened", "Closed", "Opened", "Closed", "Said"]
    assert actions[-2].thought == "from the rows"


def test_a_failure_is_the_reply_and_fails_the_step_it_stopped() -> None:
    turn = turns.Turn(CONVERSATION, APP)

    actions = _all(
        turn,
        [
            _step("semantic_query", "start"),
            {"type": "sql", "sql": "SELECT x"},
            {"type": "error", "message": "The query failed: no column x."},
        ],
    )

    closed = [a for a in actions if isinstance(a, turns.Closed)]
    assert closed[0].failed and closed[0].detail == {"sql": "SELECT x"}
    reply = turn.reply()
    assert reply.failed
    assert reply.text == "The query failed: no column x."


def test_a_stream_that_ends_with_no_answer_is_a_failed_reply() -> None:
    turn = turns.Turn(CONVERSATION, APP)

    actions = _all(turn, [_step("semantic_query", "start")])

    closed = [a for a in actions if isinstance(a, turns.Closed)]
    assert closed[0].failed
    reply = turn.reply()
    assert reply.failed
    assert reply.text == "The answer was interrupted. Ask the question again."
    assert [a.text for a in actions if isinstance(a, turns.Said)] == [reply.text]
    assert reply.metadata == {
        "ontology": {"conversation_id": str(CONVERSATION), "failed": True}
    }


def test_a_stopped_question_says_nothing() -> None:
    turn = turns.Turn(CONVERSATION, APP)

    actions = _all(turn, [_step("semantic_plan", "start"), {"type": "stopped"}])

    assert turn.stopped()
    assert not [a for a in actions if isinstance(a, turns.Said)]
    assert turn.reply().metadata["ontology"]["stopped"] is True


def test_a_step_records_what_it_was_given_and_found() -> None:
    opened = turns.Opened(
        "semantic_query-1", "semantic_query", "Running the query", False
    )
    closed = turns.Closed("semantic_query-1", "2 rows", {"sql": "SELECT 1"})

    assert turns.step_input("How many?", opened) == (
        '{"question": "How many?", "step": "Running the query"}'
    )
    assert turns.step_output(closed) == '{"found": "2 rows", "sql": "SELECT 1"}'


def test_a_chart_the_answers_text_carries_is_left_to_the_app() -> None:
    turn = turns.Turn(CONVERSATION, APP)
    response = (
        'Sales rose.\n\n```chart\n{"type": "line"}\n```\n\n```text\nJan ██ 2\n```'
    )

    _all(turn, [_result(response=response)])

    assert turn.reply().text == "Sales rose.\n\n```text\nJan ██ 2\n```"


def test_the_reply_says_what_the_answer_asked_of_the_semantic_layer() -> None:
    turn = turns.Turn(CONVERSATION, APP)
    query = {
        "kind": "metric_query",
        "request": {
            "table": "sales_orders",
            "metrics": ["order_count"],
            "group_by": ["status"],
        },
        "statement": "SELECT status AS status, AGG(order_count) AS order_count",
        "sql": "SELECT status, count(*) FROM orders GROUP BY 1",
        "rows": 3,
        "cut": True,
    }

    _all(turn, [_result(semantic_query=query, sql_response_from_db=["[]"])])

    assert turn.reply().metadata["ontology"] == {
        "conversation_id": str(CONVERSATION),
        "message_id": MESSAGE,
        "kind": "metric_query",
        "table": "sales_orders",
        "metrics": ["order_count"],
        "group_by": ["status"],
        "statement": "SELECT status AS status, AGG(order_count) AS order_count",
        "sql": "SELECT status, count(*) FROM orders GROUP BY 1",
        "rows": 3,
        "cut": True,
    }


def test_a_drafted_metric_is_named_with_its_state() -> None:
    turn = turns.Turn(CONVERSATION, APP)
    draft = {"name": "returned_order_count", "definition": "..."}

    _all(
        turn,
        [
            _result(
                semantic_query={"kind": "no_metric_fits", "draft": draft},
                draft=draft,
                state="pending_confirmation",
            )
        ],
    )

    kept = turn.reply().metadata["ontology"]
    assert kept["draft"] == "returned_order_count"
    assert kept["state"] == "pending_confirmation"
    assert kept["kind"] == "no_metric_fits"

# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""Chat in a conversation, against the fake gateway serving the generated
wwi project with a scripted plan: the plan is shown the earlier turns, a
change of a query is planned from it, and a reply about what was shown
runs no query: drawn again from the rows the turn showed, answered from
them with every figure checked, or told that there is nothing earlier."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pytest

from auto_ontology.retrieval.semantic_chat import earlier, plan
from auto_ontology.retrieval.semantic_chat.chat import EXPLAIN, REPAIRS
from auto_ontology.retrieval.semantic_chat.tests.support import (
    FakeAsk,
    chat,
    events,
    reply,
    result,
    wwi_system,
)

BY_STATUS = {
    "table": "sales_orders",
    "metrics": ["order_count"],
    "group_by": ["status"],
}
STATUS_ROWS = [
    {"status": "Delivered", "order_count": 930},
    {"status": "Shipped", "order_count": 300},
    {"status": "Backordered", "order_count": 203},
    {"status": "Cancelled", "order_count": 114},
]
BY_SALESPERSON = {
    "table": "sales_order_lines",
    "metrics": ["revenue"],
    "group_by": ["sales_orders.salesperson"],
}
SALESPEOPLE = [
    {"sales_orders_salesperson": "Archer Lamble", "revenue": 1284310.5},
    {"sales_orders_salesperson": "Kayla Woodcock", "revenue": 1142118.2},
]
SALESPERSON = [("sales_orders", "salesperson")]


def _turn(
    question: str,
    request: dict[str, Any] | None = None,
    rows: list[dict[str, Any]] | None = None,
    *,
    shown: str = "bar",
    response: str = "",
    kind: str = "metric_query",
    message_id: str = "m-1",
) -> dict[str, Any]:
    """An earlier turn as the router hands it to the chat."""
    return {
        "question": question,
        "response": response,
        "sql_code": None,
        "semantic_query": {"kind": kind, "request": request}
        if request
        else {"kind": kind},
        "message_id": message_id,
        "shown": (
            {"shown": shown, "columns": list(rows[0]), "rows": rows, "title": None}
            if rows
            else None
        ),
    }


STATUS_TURN = _turn(
    "How many orders are there by status?",
    BY_STATUS,
    STATUS_ROWS,
    response="There are 930 delivered orders, 300 shipped, 203 backordered and 114 cancelled.",
)


def _executed(fake: Any) -> list[Any]:
    return [call for call in fake.calls if call[0] in ("execute", "sql")]


def _chart(kind: str, **columns: str | None) -> plan.ChartAsked:
    return plan.ChartAsked(
        type=kind, x=columns.get("x"), y=columns.get("y"), hue=columns.get("hue")
    )


# -- what the plan is shown --------------------------------------------------


def test_the_plan_is_shown_the_conversation_and_both_questions() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk([reply("redraw", refers_to=1, chart=_chart("line"))])

    events(
        chat(fake, ask),
        "graph this",
        processing_question="Show the number of orders by status as a chart",
        history=[STATUS_TURN],
    )

    prompt = ask.prompt()
    assert "The conversation so far, oldest first:" in prompt
    assert "Turn 1. Asked: How many orders are there by status?" in prompt
    assert "Answered: There are 930 delivered orders" in prompt
    assert (
        'Query (metric_query): {"table": "sales_orders", "metrics": ["order_count"], '
        '"group_by": ["status"]}' in prompt
    )
    assert "Result shown as a bar chart: 4 rows, columns status, order_count:" in prompt
    assert '  {"status": "Cancelled", "order_count": 114}' in prompt
    assert "Question as asked: graph this" in prompt
    assert (
        "As a standalone question: Show the number of orders by status as a chart"
        in prompt
    )
    assert prompt.index("The conversation so far") < prompt.index("Question as asked")
    system = str(ask.asked[0][0].content)
    assert "- redraw:" in system and "- about_result:" in system
    assert "- no_earlier_turn:" in system


def test_a_question_outside_a_conversation_is_shown_none() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk([reply(metrics=["sales_orders.order_count"])])

    events(chat(fake, ask), "How many orders are there?")

    assert "Question: How many orders are there?" in ask.prompt()
    assert "conversation" not in ask.prompt()


def test_the_conversation_is_bounded_and_keeps_the_newest_turn() -> None:
    rows = [{"status": f"status {n}" + "x" * 100, "order_count": n} for n in range(30)]
    turns = [
        plan.Earlier(
            number=n,
            question=f"question {n} " + "q" * 1000,
            answer=f"answer {n} " + "a" * 2000,
            kind="metric_query",
            shown="table",
            columns=("status", "order_count"),
            rows=tuple(rows),
        )
        for n in range(1, 6)
    ]

    text = plan.conversation_part(turns)

    assert len(text) <= plan.CONTEXT_CHARS + 100
    assert "Turn 5. Asked: question 5" in text
    assert "Turn 1." not in text
    assert "left out for length" in text
    newest = text[text.index("Turn 5.") :]
    assert newest.count('{"status"') == plan.CONTEXT_ROWS
    assert f"the first {plan.CONTEXT_ROWS}:" in newest
    assert "a" * plan.CONTEXT_ANSWER_CHARS not in newest
    assert "x" * plan.CONTEXT_VALUE_CHARS not in newest


def test_a_change_of_a_query_is_offered_its_metrics_and_names_the_turn() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk(
        [
            reply(
                metrics=["sales_orders.order_count"],
                group_by=["status"],
                time_start="2025-01-01",
                time_end="2025-12-31",
                period="2025",
                refers_to=1,
            )
        ]
    )

    answer = result(events(chat(fake, ask), "only 2025", history=[STATUS_TURN]))

    assert "- sales_orders.order_count: Sales Order count." in ask.prompt(), (
        "retrieval found no metric by itself"
    )
    assert answer["semantic_query"]["refers_to"] == {
        "turn": 1,
        "message_id": "m-1",
        "question": "How many orders are there by status?",
    }
    assert [call[0] for call in _executed(fake)] == ["sql", "execute"]


YEAR_2025 = {"field": "order_date", "start": "2025-01-01", "end": "2025-12-31"}
STATUS_2025_TURN = _turn(
    "How many orders were placed in 2025 by status?",
    {**BY_STATUS, "time_range": YEAR_2025},
    STATUS_ROWS,
)


def test_a_change_of_a_query_keeps_its_time_range() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk(
        [
            reply(
                metrics=["sales_orders.order_count"],
                group_by=["status"],
                filters=[("status", "=", '"Delivered"')],
                time_start="2025-01-01",
                time_end="2025-12-31",
                refers_to=1,
            )
        ]
    )

    events(chat(fake, ask), "only the delivered ones", history=[STATUS_2025_TURN])

    [ran] = [call[2] for call in _executed(fake) if call[0] == "execute"]
    assert "WHERE status = 'Delivered' AND " in ran
    assert "order_date >= DATE '2025-01-01'" in ran
    assert "order_date <= DATE '2025-12-31'" in ran


def test_a_new_question_does_not_keep_an_earlier_turns_time_range() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk(
        [
            reply(
                metrics=["sales_orders.order_count"],
                group_by=["salesperson"],
                time_start="2025-01-01",
                time_end="2025-12-31",
                period="in 2025",
            )
        ]
    )

    events(
        chat(fake, ask),
        "How many orders has each salesperson taken?",
        history=[STATUS_2025_TURN],
    )

    [ran] = [call[2] for call in _executed(fake) if call[0] == "execute"]
    assert ran == (
        "SELECT salesperson AS salesperson, AGG(order_count) AS order_count "
        "FROM sales_orders GROUP BY 1 LIMIT 1001"
    )


# -- nothing earlier ---------------------------------------------------------


@pytest.mark.parametrize("kind", ["redraw", "about_result", "no_earlier_turn"])
def test_a_first_question_that_refers_to_an_earlier_one_is_told_there_is_none(
    kind: str,
) -> None:
    fake, _ = wwi_system()
    ask = FakeAsk([reply(kind, refers_to=1)])

    answer = result(events(chat(fake, ask), "graph this", history=[]))

    assert "The conversation so far: none, this is its first question." in ask.prompt()
    assert answer["semantic_query"]["kind"] == "no_earlier_turn"
    assert answer["response"] == earlier.NOTHING_EARLIER
    assert answer["sql_response_from_db"] is None
    assert _executed(fake) == []


def test_no_earlier_turn_in_a_conversation_that_has_one_is_repaired() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk(
        [
            reply("no_earlier_turn"),
            reply("redraw", refers_to=1, chart=_chart("bar")),
        ]
    )

    answer = result(events(chat(fake, ask), "graph this", history=[STATUS_TURN]))

    assert "The conversation has 1 earlier turns" in ask.prompt(1)
    assert answer["semantic_query"]["kind"] == "redraw"


def test_a_turn_the_conversation_does_not_have_is_repaired() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk(
        [
            reply("redraw", refers_to=3, chart=_chart("bar")),
            reply("redraw", refers_to=1, chart=_chart("bar")),
        ]
    )

    answer = result(events(chat(fake, ask), "graph this", history=[STATUS_TURN]))

    assert "refers_to is 3, and the conversation's turns are 1 to 1" in ask.prompt(1)
    assert answer["semantic_query"]["refers_to"]["turn"] == 1


# -- drawn again -------------------------------------------------------------


def test_a_redraw_shows_the_rows_shown_again_as_asked_with_no_query() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk([reply("redraw", refers_to=1, chart=_chart("line"))])

    answer = result(events(chat(fake, ask), "as a line chart", history=[STATUS_TURN]))

    record = answer["semantic_query"]
    assert record["kind"] == "redraw"
    assert record["request"]["metrics"] == ["order_count"]
    assert record["refers_to"]["message_id"] == "m-1"
    assert record["rows"] == 4
    [spec] = answer["redrawn"]["charts"]
    assert spec["type"] == "line"
    assert spec["x"]["key"] == "status"
    assert sorted(point["order_count"] for point in spec["data"]) == [
        114,
        203,
        300,
        930,
    ]
    assert answer["sql_columns"] == ["status", "order_count"]
    assert "as a line chart" in answer["response"]
    assert "no query was run" in answer["response"]
    assert _executed(fake) == []


def test_a_horizontal_chart_named_by_how_it_is_drawn_is_drawn() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk(
        [
            reply(
                "redraw",
                refers_to=1,
                chart=_chart("hbar", x="order_count", y="status"),
            )
        ]
    )

    answer = result(
        events(chat(fake, ask), "as a horizontal bar chart", history=[STATUS_TURN])
    )

    [spec] = answer["redrawn"]["charts"]
    assert (spec["type"], spec["x"]["key"]) == ("hbar", "status")
    assert len(ask.asked) == 1


def test_a_redraw_as_a_table_gives_the_rows_shown() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk([reply("redraw", refers_to=1, chart=_chart("table"))])

    answer = result(events(chat(fake, ask), "as a table", history=[STATUS_TURN]))

    assert answer["redrawn"] == {"charts": None}
    assert answer["sql_response_from_db"] is not None
    assert "as a table" in answer["response"]
    assert _executed(fake) == []


def test_a_part_of_a_result_stays_one_when_it_is_shown_or_asked_about_again() -> None:
    fake, _ = wwi_system()
    turn = {
        **STATUS_TURN,
        "semantic_query": {**STATUS_TURN["semantic_query"], "cut": True},
    }
    told: list[str] = []

    def write(prompt: str) -> str:
        told.append(prompt)
        return "From the result shown: 930 orders are delivered."

    ask = FakeAsk(
        [
            reply("redraw", refers_to=1, chart=_chart("table")),
            reply("about_result", refers_to=1),
        ]
    )
    the_chat = chat(fake, ask, write=write)

    again = result(events(the_chat, "as a table", history=[turn]))
    about = result(events(the_chat, "Which are delivered?", history=[turn]))

    part = "only a part of what the query has"
    assert f"columns status, order_count, {part}:" in ask.prompt(0)
    assert again["semantic_query"]["cut"] is True
    assert "the 4 rows it showed, a part of what its query has;" in again["response"]
    assert about["semantic_query"]["cut"] is True
    assert f"Rows (4, {part}" in told[0]


def test_a_redraw_of_one_row_says_row() -> None:
    delivered = _turn(
        "How many orders were delivered, by status?", BY_STATUS, STATUS_ROWS[:1]
    )
    fake, _ = wwi_system()
    ask = FakeAsk([reply("redraw", refers_to=1, chart=_chart("table"))])

    answer = result(events(chat(fake, ask), "as a table", history=[delivered]))

    assert "drawn from the 1 row it showed; no query was run." in answer["response"]


def test_a_redraw_of_a_redraw_names_the_question_its_rows_answer() -> None:
    redrawn = _turn(
        "graph this", BY_STATUS, STATUS_ROWS, kind="redraw", message_id="m-2"
    )
    redrawn["semantic_query"]["refers_to"] = {
        "turn": 1,
        "message_id": "m-1",
        "question": STATUS_TURN["question"],
    }
    fake, _ = wwi_system()
    ask = FakeAsk([reply("redraw", refers_to=2, chart=_chart("table"))])

    answer = result(
        events(chat(fake, ask), "as a table", history=[STATUS_TURN, redrawn])
    )

    assert answer["response"].startswith(
        'Here is the result of "How many orders are there by status?" again, as a table'
    )
    assert answer["semantic_query"]["refers_to"] == {
        "turn": 2,
        "message_id": "m-2",
        "question": "How many orders are there by status?",
    }


def test_a_redraw_of_two_group_bys_splits_the_series_by_the_other() -> None:
    rows = [
        {"order_date_month": month, "status": status, "order_count": n}
        for month, status, n in [
            ("2025-01-01", "Delivered", 31),
            ("2025-01-01", "Cancelled", 4),
            ("2025-02-01", "Delivered", 42),
            ("2025-02-01", "Cancelled", 2),
        ]
    ]
    history = [
        _turn(
            "Orders per month and status?",
            {
                "table": "sales_orders",
                "metrics": ["order_count"],
                "group_by": ["order_date:month", "status"],
            },
            rows,
            shown="table",
        )
    ]
    fake, _ = wwi_system()
    ask = FakeAsk([reply("redraw", refers_to=1, chart=_chart("line"))])

    answer = result(events(chat(fake, ask), "graph this", history=history))

    [spec] = answer["redrawn"]["charts"]
    assert spec["x"]["key"] == "order_date_month"
    assert {item["label"] for item in spec["series"]} == {"Delivered", "Cancelled"}


def test_a_redraw_the_rows_cannot_give_becomes_a_query_built_from_the_turn() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk(
        [
            reply("redraw", refers_to=1, chart=_chart("line", x="order_date_month")),
            reply(
                metrics=["sales_orders.order_count"],
                group_by=["order_date:month"],
                refers_to=1,
            ),
        ]
    )

    answer = result(
        events(chat(fake, ask), "as a line chart by month", history=[STATUS_TURN])
    )

    assert (
        "Turn 1's result cannot be shown as asked: its result has the columns "
        "status, order_count, and x order_date_month is not one of them"
    ) in ask.prompt(1)
    assert answer["semantic_query"]["kind"] == "metric_query"
    assert answer["semantic_query"]["request"]["group_by"] == ["order_date:month"]
    assert [call[0] for call in _executed(fake)] == ["sql", "execute"]


def test_a_turn_that_showed_no_rows_is_not_drawn_again() -> None:
    fake, _ = wwi_system()
    history = [
        _turn("What is a sales order?", kind="information", response="An order.")
    ]
    ask = FakeAsk(
        [
            reply("redraw", refers_to=1, chart=_chart("bar")),
            reply("information", answer="A sales order is an order."),
        ]
    )

    events(chat(fake, ask), "graph this", history=history)

    assert "Turn 1 showed no rows to draw again" in ask.prompt(1)


def test_a_turn_over_a_column_tagged_pii_is_shown_and_drawn_like_any_other() -> None:
    fake, _ = wwi_system(pii=SALESPERSON)
    history = [
        _turn(
            "What is the revenue per salesperson?",
            BY_SALESPERSON,
            SALESPEOPLE,
            response="Archer Lamble leads with 1,284,310.50.",
        )
    ]
    ask = FakeAsk([reply("redraw", refers_to=1, chart=_chart("bar"))])

    answer = result(events(chat(fake, ask), "graph this", history=history))

    assert "Archer Lamble leads" in ask.prompt()
    assert '"sales_orders_salesperson": "Archer Lamble"' in ask.prompt()
    assert answer["semantic_query"]["kind"] == "redraw"
    assert "Archer Lamble" in answer["sql_response_from_db"][0]
    assert _executed(fake) == []


# -- about the result --------------------------------------------------------


class FakeWrite:
    """The model that words answers: the texts in order, recording what it
    was asked."""

    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)
        self.asked: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.asked.append(prompt)
        return self.texts.pop(0)


def _about(write: Callable[[str], str]) -> tuple[dict[str, Any], Any]:
    fake, _ = wwi_system()
    ask = FakeAsk([reply("about_result", refers_to=1)])
    found = events(
        chat(fake, ask, write=write),
        "which status is largest?",
        history=[STATUS_TURN],
    )
    assert _executed(fake) == []
    return result(found), found


def test_a_question_about_the_result_is_answered_from_its_rows_and_definitions() -> (
    None
):
    write = FakeWrite(
        "From the result shown, Delivered is the largest status, with 930 orders."
    )

    answer, found = _about(write)

    assert answer["semantic_query"]["kind"] == "about_result"
    assert answer["semantic_query"]["refers_to"]["turn"] == 1
    assert answer["response"].startswith("From the result shown")
    [prompt] = write.asked
    assert "Begin by saying that you answer from the result shown" in prompt
    assert "Rows (4):" in prompt
    assert '{"status": "Backordered", "order_count": 203}' in prompt
    assert "- order_count (metric): Sales Order count" in prompt
    assert "- status (group-by status)" in prompt
    assert [e["node"] for e in found if e["type"] == "step"][-2:] == [EXPLAIN, EXPLAIN]


def test_a_figure_the_rows_do_not_hold_is_repaired(
    caplog: pytest.LogCaptureFixture,
) -> None:
    write = FakeWrite(
        "From the result shown, Delivered is 69% of all orders.",
        "From the result shown, Delivered is the largest, with 930 orders.",
    )

    with caplog.at_level(logging.DEBUG):
        answer, _ = _about(write)

    assert answer["semantic_query"]["kind"] == "about_result"
    assert "neither the rows nor the definitions hold: 69%" in write.asked[1]
    assert "930" in answer["response"]
    # The log says how many figures, never which.
    assert "it states 1 figure" in caplog.text
    assert "69" not in caplog.text


def test_an_answer_that_keeps_stating_what_the_rows_do_not_hold_is_refused() -> None:
    write = FakeWrite(
        *["From the result shown, Delivered is 1,544 orders."] * (REPAIRS + 1)
    )

    answer, _ = _about(write)

    assert len(write.asked) == REPAIRS + 1
    assert answer["semantic_query"]["kind"] == "refused"
    assert "1,544" in answer["response"]


SALES = {"table": "sales_order_lines", "metrics": ["revenue"]}


@pytest.mark.parametrize(
    ("asked", "query", "response"),
    [
        ("Was sales 100?", SALES, "Sales were 10."),
        ("Was sales 999?", SALES, "Sales were 10."),
        ("Is that right?", SALES, "Sales were 999."),
        (
            "Is that right?",
            {
                **SALES,
                "having": [{"metric": "revenue", "op": "<", "value": 999}],
            },
            "Sales were 10.",
        ),
    ],
)
def test_a_figure_the_rows_do_not_hold_is_refused_whoever_else_states_it(
    asked: str, query: dict[str, Any], response: str
) -> None:
    """Only the rows shown and the served definitions are evidence of a
    figure: one the question, an earlier answer or the query states is not
    a value of the result."""
    fake, _ = wwi_system()
    history = [_turn("What were the sales?", query, [{"revenue": 10}])]
    history[0]["response"] = response
    write = FakeWrite(*["From the result shown, sales was 999."] * (REPAIRS + 1))
    ask = FakeAsk([reply("about_result", refers_to=1)])

    answer = result(events(chat(fake, ask, write=write), asked, history=history))

    assert answer["semantic_query"]["kind"] == "refused"
    assert "999" in answer["response"]
    assert _executed(fake) == []


def test_without_a_model_that_words_answers_it_says_so() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk([reply("about_result", refers_to=1)])

    answer = result(events(chat(fake, ask), "why?", history=[STATUS_TURN]))

    assert answer["semantic_query"]["kind"] == "refused"


@pytest.mark.parametrize(
    ("text", "missing"),
    [
        ("Delivered has 930 orders and Shipped 300.", []),
        ("Revenue was about 1.28 million, then 1,142,118.2.", []),
        ("Revenue was 1.3 million.", []),
        ("Delivered is 62% of orders.", ["62%"]),
        ("Delivered is 0.69 of orders.", ["0.69"]),
        ("In March 2025, on 2025-03-01, it was lower.", []),
        ("The 4 statuses; the top 2.", ["2"]),
        ("Revenue fell by 142,192.3.", ["142,192.3"]),
    ],
)
def test_the_figures_an_answer_states_are_checked_against_the_rows(
    text: str, missing: list[str]
) -> None:
    rows = [
        {"order_date_month": "2025-03-01", "status": "Delivered", "n": 930},
        {"order_date_month": "2025-04-01", "status": "Shipped", "n": 300},
        {"order_date_month": "2025-05-01", "status": "A", "n": 1284310.5},
        {"order_date_month": "2025-06-01", "status": "B", "n": 1142118.2},
    ]

    assert earlier.unstated(text, rows, ["Sales Order count"]) == missing

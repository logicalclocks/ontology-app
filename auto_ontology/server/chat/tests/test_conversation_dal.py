# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for shaping persisted messages into safe agent context."""

import json

from auto_ontology.server.chat.conversation_dal import _rows_to_history


def _row(
    role: str,
    content: str,
    *,
    sql_code: str | None = None,
    sql_response: str | None = None,
) -> dict:
    return {
        "role": role,
        "content": content,
        "sql_code": sql_code,
        "sql_response": sql_response,
    }


def test_history_excludes_results_charts_and_errors() -> None:
    rows = [
        _row("user", "Show revenue"),
        _row(
            "assistant",
            "Revenue query",
            sql_code="SELECT SUM(revenue) FROM sales",
        ),
        _row("assistant", "", sql_response='[{"revenue": 10}]'),
        _row("assistant", "```chart\n{}\n```"),
        _row("user", "Broken request"),
        _row("assistant", "Agent failed: unavailable"),
    ]

    history = _rows_to_history(rows)

    assert len(history) == 1
    assert history[0].question == "Show revenue"
    assert history[0].sql_code == "SELECT SUM(revenue) FROM sales"


def test_history_keeps_only_latest_five_completed_turns() -> None:
    rows = []
    for index in range(7):
        rows.extend(
            [
                _row("user", f"question {index}"),
                _row("assistant", f"answer {index}"),
            ]
        )

    history = _rows_to_history(rows)

    assert [turn.question for turn in history] == [
        "question 2",
        "question 3",
        "question 4",
        "question 5",
        "question 6",
    ]


def test_new_user_message_replaces_unanswered_pending_turn() -> None:
    rows = [
        _row("user", "cancelled question"),
        _row("user", "completed question"),
        _row("assistant", "completed answer"),
    ]

    history = _rows_to_history(rows)

    assert len(history) == 1
    assert history[0].question == "completed question"


def test_one_large_turn_is_bounded() -> None:
    history = _rows_to_history(
        [
            _row("user", "q" * 10_000),
            _row("assistant", "a" * 10_000, sql_code="s" * 10_000),
        ]
    )

    turn = history[0]
    assert len(turn.question) + len(turn.response) + len(turn.sql_code or "") <= 12_000


def _answer(content: str, request: dict, message_id: str) -> dict:
    return {
        **_row("assistant", content),
        "id": message_id,
        "semantic_query": {"kind": "metric_query", "request": request, "rows": 2},
    }


BY_STATUS = {
    "table": "sales_orders",
    "metrics": ["order_count"],
    "group_by": ["status"],
}


def test_a_turn_keeps_its_message_id_and_the_table_it_showed() -> None:
    rows = '[{"status": "Delivered", "order_count": 930}, {"status": "Shipped", "order_count": 300}]'
    history = _rows_to_history(
        [
            _row("user", "How many orders by status?"),
            _answer("930 delivered, 300 shipped.", BY_STATUS, "m-1"),
            _row("assistant", "", sql_response=rows),
        ]
    )

    [turn] = history
    assert turn.message_id == "m-1"
    assert turn.semantic_query == {"kind": "metric_query", "request": BY_STATUS}
    assert turn.shown is not None
    assert turn.shown.shown == "table"
    assert turn.shown.columns == ("status", "order_count")
    assert turn.shown.rows[0] == {"status": "Delivered", "order_count": 930}


def test_a_turn_keeps_the_rows_its_chart_drew() -> None:
    spec = {
        "type": "bar",
        "title": "Orders by status",
        "x": {"key": "status", "label": "status"},
        "y": {"label": "order_count", "format": "compact"},
        "series": [{"key": "order_count", "label": "order_count", "color": "green"}],
        "data": [
            {"status": "Delivered", "order_count": 930},
            {"status": "Shipped", "order_count": 300},
        ],
    }
    history = _rows_to_history(
        [
            _row("user", "How many orders by status?"),
            _answer("930 delivered, 300 shipped.", BY_STATUS, "m-1"),
            _row("assistant", f"```chart\n{json.dumps(spec)}\n```"),
            _row("user", "What is a sales order?"),
            {**_row("assistant", "An order."), "id": "m-2"},
        ]
    )

    first, second = history
    assert first.shown is not None
    assert (first.shown.shown, first.shown.title) == ("bar", "Orders by status")
    assert first.shown.rows == (
        {"status": "Delivered", "order_count": 930},
        {"status": "Shipped", "order_count": 300},
    )
    assert (second.message_id, second.shown) == ("m-2", None)

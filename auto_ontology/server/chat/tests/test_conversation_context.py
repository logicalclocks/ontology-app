# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The router hands the chat worker the conversation: each earlier turn's
question, answer, query, message id and the rows it showed; and an answer
that shows an earlier result again is kept as its chart message with no
model call. Through the app's identity check, against the session's store
and chat files in a directory of the test's own."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
import time
import uuid
from typing import Any, Iterator

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.hopsworks import identity
from auto_ontology.server import authz
from auto_ontology.server.chat import conversation_dal
from auto_ontology.server.chat import router as chat
from auto_ontology.server.chat.helpers import chart_in
from auto_ontology.server.models import SourceModels

KEY = "app-secret"
MEMBER = "scientist"
BY_STATUS = {
    "table": "sales_orders",
    "metrics": ["order_count"],
    "group_by": ["status"],
}
ROWS = [
    {"status": "Delivered", "order_count": 930},
    {"status": "Shipped", "order_count": 300},
]
SPEC = {
    "type": "bar",
    "title": "Orders by status",
    "x": {"key": "status", "label": "status"},
    "y": {"label": "order_count", "format": "compact"},
    "series": [{"key": "order_count", "label": "order_count", "color": "green"}],
    "data": ROWS,
}


def _signed(username: str) -> dict[str, str]:
    now = int(time.time())
    signature = hmac.new(
        KEY.encode(), f"{username}\n{now}".encode(), hashlib.sha256
    ).hexdigest()
    return {
        "X-Hopsworks-User": username,
        "X-Hopsworks-User-Time": str(now),
        "X-Hopsworks-User-Signature": signature,
    }


def _asking(username: str) -> dict[str, str]:
    """What Hopsworks sends with a question of ``username``."""
    return {**_signed(username), authz.TOKEN_HEADER: f"token-of-{username}"}


class Worker:
    """A chat worker that records what it was handed and answers."""

    generation = "checkpoint-gen-1"
    submitted: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def submit(self, *args: Any, **kwargs: Any) -> None:
        Worker.submitted.append((args, kwargs))

    def events(self) -> Iterator[dict[str, Any]]:
        yield {"type": "result", "answer": {"response": "Shown again."}}


class Pool:
    service = None

    def acquire(self) -> Worker:
        return Worker()

    def return_alive(self, _worker: Worker) -> None:
        pass

    def replace(self, _worker: Worker) -> None:
        pass


@pytest.fixture(autouse=True)
def require_store(chat_directory: Any) -> None:
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv(identity.KEY_ENV, KEY)
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    monkeypatch.setattr(identity.member_roles, "role", lambda _user: "editor")
    monkeypatch.setattr(chat, "semantic_layer_calculated", lambda: True)
    monkeypatch.setattr(chat, "get_pool", Pool)
    monkeypatch.setattr(
        chat.sources, "configured_models", lambda: SourceModels(reasoning_llm="r")
    )
    Worker.submitted = []
    app = FastAPI(dependencies=[Depends(authz.authorize)])
    app.add_middleware(authz.IdentityMiddleware)
    app.include_router(chat.router, prefix="/api")
    return TestClient(app)


def _kept_turn(conversation_id: uuid.UUID) -> str:
    """A turn kept as chat keeps one: the question, the answer, its chart."""
    prepared = conversation_dal.prepare_conversation(
        conversation_id=conversation_id,
        user_id=MEMBER,
        question="How many orders are there by status?",
        source="app",
    )
    message_id = conversation_dal.persist_assistant_result(
        conversation_id=conversation_id,
        user_id=MEMBER,
        analytics_id=prepared.analytics_id,
        response="930 delivered and 300 shipped.",
        sql_code="SELECT 1",
        semantic_query={"kind": "metric_query", "request": BY_STATUS, "rows": 2},
    )
    conversation_dal.persist_result_message(
        conversation_id=conversation_id,
        user_id=MEMBER,
        content=f"```chart\n{json.dumps(SPEC)}\n```",
        sql_response=None,
    )
    return message_id


def test_the_router_hands_the_worker_the_conversation_with_what_it_showed(
    client: TestClient,
) -> None:
    conversation_id = uuid.uuid4()
    message_id = _kept_turn(conversation_id)

    response = client.post(
        "/api/chat/completions",
        json={"question": "graph this", "conversation_id": str(conversation_id)},
        headers=_asking(MEMBER),
    )

    assert response.status_code == 200
    [(args, kwargs)] = Worker.submitted
    assert args == ("graph this",)
    assert kwargs["conversation_history"] == [
        {
            "question": "How many orders are there by status?",
            "response": "930 delivered and 300 shipped.",
            "sql_code": "SELECT 1",
            "semantic_query": {"kind": "metric_query", "request": BY_STATUS},
            "message_id": message_id,
            "shown": {
                "shown": "bar",
                "columns": ["status", "order_count"],
                "rows": ROWS,
                "title": "Orders by status",
            },
        }
    ]


def test_a_question_outside_a_conversation_has_no_history(client: TestClient) -> None:
    response = client.post(
        "/api/chat/completions",
        json={"question": "graph this"},
        headers=_asking(MEMBER),
    )

    assert response.status_code == 200
    [(_, kwargs)] = Worker.submitted
    assert kwargs["conversation_history"] is None


def _slot(conversation_id: uuid.UUID) -> Any:
    return chat._Slot(
        key="k",
        worker=Worker(),  # type: ignore[arg-type]
        user_id=MEMBER,
        conversation_id=conversation_id,
        analytics_id="a",
        question="as a line chart",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
    )


@pytest.mark.parametrize("charts", [[{**SPEC, "type": "line"}], None])
def test_a_redrawn_answer_is_kept_as_its_chart_with_no_model_call(
    monkeypatch: pytest.MonkeyPatch, charts: list[dict[str, Any]] | None
) -> None:
    def no_model(**_kwargs: Any) -> None:
        raise AssertionError("a redraw asks no model")

    monkeypatch.setattr(chat, "analyze_and_visualize", no_model)
    conversation_id = uuid.uuid4()
    _kept_turn(conversation_id)
    prepared = conversation_dal.prepare_conversation(
        conversation_id=conversation_id,
        user_id=MEMBER,
        question="as a line chart",
        source="app",
    )
    conversation_dal.persist_assistant_result(
        conversation_id=conversation_id,
        user_id=MEMBER,
        analytics_id=prepared.analytics_id,
        response="Shown again.",
        sql_code=None,
        semantic_query={"kind": "redraw", "request": BY_STATUS, "rows": 2},
    )
    answer = {
        "response": "Shown again.",
        "sql_response_from_db": [json.dumps(ROWS)],
        "redrawn": {"charts": charts},
    }

    event = chat._build_charts_event(_slot(conversation_id), answer)

    assert event is not None
    kept = conversation_dal.get_conversation(str(conversation_id), MEMBER)
    assert kept is not None
    last = kept["messages"][-1]
    if charts:
        assert chart_in(event["content"]) == charts[0]
        assert chart_in(last["content"]) == charts[0]
    else:
        assert event["sql_response"] == last["sql_response"]
        [turn] = conversation_dal._history(str(conversation_id))[-1:]
        assert turn.shown is not None
        assert (turn.shown.shown, list(turn.shown.rows)) == ("table", ROWS)


GRAPH_ROWS = [
    {"name": "Closing a month", "type": "Process", "state": "extracted", "id": "p1"},
    {"name": "Handling a return", "type": "Process", "state": "extracted", "id": "p2"},
]
GRAPH = {
    "query": "list",
    "parameters": {"type": "Process", "offset": 0, "page_size": 50},
    "resolved": {},
    "rows": 2,
    "total": 2,
    "cut": False,
    "ran": True,
}


def test_a_graph_answer_asked_as_a_chart_is_kept_as_its_chart_with_no_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_model(**_kwargs: Any) -> None:
        raise AssertionError("a graph answer asks no model for its chart")

    monkeypatch.setattr(chat, "analyze_and_visualize", no_model)
    monkeypatch.setattr(chat, "is_visualization_enabled", lambda: True)
    monkeypatch.setattr(chat, "_non_reasoning_llm", object())
    conversation_id = uuid.uuid4()
    prepared = conversation_dal.prepare_conversation(
        conversation_id=conversation_id,
        user_id=MEMBER,
        question="How many Terms and Roles? As a bar chart.",
        source="app",
    )
    conversation_dal.persist_assistant_result(
        conversation_id=conversation_id,
        user_id=MEMBER,
        analytics_id=prepared.analytics_id,
        response="There are 16 Terms and 4 roles.",
        sql_code=None,
        semantic_query={"kind": "graph", "graph": GRAPH, "rows": 2, "cut": False},
    )
    counted = [{"type": "Term", "count": 16}, {"type": "Role", "count": 4}]
    answer = {
        "response": "There are 16 Terms and 4 roles.",
        "sql_response_from_db": [json.dumps(counted)],
        "as_table": True,
        "charts": [SPEC],
    }

    event = chat._build_charts_event(_slot(conversation_id), answer)

    assert event is not None
    assert chart_in(event["content"]) == SPEC
    kept = conversation_dal.get_conversation(str(conversation_id), MEMBER)
    assert kept is not None
    assert chart_in(kept["messages"][-1]["content"]) == SPEC


def test_a_graph_answer_is_kept_as_its_table_and_handed_back_with_its_query(
    monkeypatch: pytest.MonkeyPatch, client: TestClient
) -> None:
    charted: list[Any] = []
    monkeypatch.setattr(
        chat, "analyze_and_visualize", lambda **kwargs: charted.append(kwargs)
    )
    monkeypatch.setattr(chat, "is_visualization_enabled", lambda: True)
    monkeypatch.setattr(chat, "_non_reasoning_llm", object())
    conversation_id = uuid.uuid4()
    prepared = conversation_dal.prepare_conversation(
        conversation_id=conversation_id,
        user_id=MEMBER,
        question="List the processes",
        source="app",
    )
    message_id = conversation_dal.persist_assistant_result(
        conversation_id=conversation_id,
        user_id=MEMBER,
        analytics_id=prepared.analytics_id,
        response="There are 2 processes:",
        sql_code=None,
        semantic_query={"kind": "graph", "graph": GRAPH, "rows": 2, "cut": False},
    )
    answer = {
        "response": "There are 2 processes:",
        "sql_response_from_db": [json.dumps(GRAPH_ROWS)],
        "as_table": True,
    }

    event = chat._build_charts_event(_slot(conversation_id), answer)
    response = client.post(
        "/api/chat/completions",
        json={
            "question": "and the next page?",
            "conversation_id": str(conversation_id),
        },
        headers=_asking(MEMBER),
    )

    assert charted == []
    assert event is not None and event["content"] == ""
    assert json.loads(json.loads(event["sql_response"])[0]) == GRAPH_ROWS
    assert response.status_code == 200
    [(_, kwargs)] = Worker.submitted
    assert kwargs["conversation_history"] == [
        {
            "question": "List the processes",
            "response": "There are 2 processes:",
            "sql_code": None,
            "semantic_query": {"kind": "graph", "graph": GRAPH, "cut": False},
            "message_id": message_id,
            "shown": {
                "shown": "table",
                "columns": ["name", "type", "state", "id"],
                "rows": GRAPH_ROWS,
                "title": None,
            },
        }
    ]

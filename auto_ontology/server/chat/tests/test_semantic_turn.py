# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A turn answered through the semantic layer (plan D42 step 8): the events
and the stored turn carry ``semantic_query``, and ``sql_code`` holds the SQL
the gateway planned; a turn that failed after the plan keeps both; the
follow-up rewrite of the next question reads the semantic query."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.agent import link
from auto_ontology.hopsworks import identity
from auto_ontology.retrieval.semantic_chat.follow_up import _format_history
from auto_ontology.server import authz
from auto_ontology.server.chat import router as chat
from auto_ontology.server.chat import worker
from auto_ontology.server.agent_chat import service as agent_chat
from auto_ontology.server.agent_chat import turns
from auto_ontology.server.chat.conversation_dal import _history
from auto_ontology.server.conversations import router as conversations
from auto_ontology.server.models import AnswerSources

KEY = "app-secret"
SCIENTIST = "scientist"
TOKEN = "token-of-scientist"
PLANNED = (
    'SELECT COUNT(DISTINCT "order_id") AS "order_count" FROM "ontmount"."sales_orders"'
)
QUERY = {
    "kind": "metric_query",
    "project": "sales_ontology_p3",
    "build": 5140,
    "saved_query": None,
    "request": {
        "table": "sales_orders",
        "metrics": ["order_count"],
        "group_by": [],
        "where": [],
        "filters": [],
        "having": [],
        "order_by": [],
        "limit": None,
        "time_range": {"start": "2025-03-01", "end": "2025-03-31"},
        "apply_group_by": True,
    },
    "statement": "SELECT AGG(order_count) AS order_count FROM sales_orders",
    "sql": PLANNED,
}
ANSWERED = {
    **QUERY,
    "rows": 1,
    "cut": False,
    "truncated": False,
    "cache": "bypass",
    "stale": False,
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


class Worker:
    generation = "checkpoint-gen-1"
    fails = False
    submitted: list[dict[str, Any]] = []

    def submit(self, *args: Any, **kwargs: Any) -> None:
        Worker.submitted.append({"args": args, **kwargs})

    def events(self) -> Iterator[dict[str, Any]]:
        yield {
            "type": worker.SOURCES_EVENT,
            "entity_resolutions": [],
            "entity_resolution_skipped": None,
        }
        yield {"type": "step", "phase": "start", "node": "semantic_plan"}
        yield {
            "type": "sql",
            "node": "semantic_query",
            "sql": PLANNED,
            "semantic_query": QUERY,
        }
        if self.fails:
            yield {
                "type": "error",
                "message": "The semantic layer could not run the query",
            }
            return
        yield {
            "type": "result",
            "answer": {
                "response": "14 orders were placed in March 2025.",
                "sql_code": PLANNED,
                "sql_columns": ["order_count"],
                "sql_response_from_db": [json.dumps([{"order_count": 14}])],
                "semantic_query": ANSWERED,
            },
        }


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
    monkeypatch.setattr(chat, "_build_charts_event", lambda *_args: None)
    monkeypatch.setattr(Worker, "fails", False)
    Worker.submitted.clear()
    app = FastAPI(dependencies=[Depends(authz.authorize)])
    app.add_middleware(authz.IdentityMiddleware)
    app.include_router(chat.router, prefix="/api")
    app.include_router(conversations.router, prefix="/api")
    return TestClient(app)


def _events(body: str) -> list[dict[str, Any]]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in body.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


def _ask(
    client: TestClient, conversation_id: str, question: str
) -> list[dict[str, Any]]:
    response = client.post(
        "/api/chat/completions",
        json={"question": question, "conversation_id": conversation_id},
        headers={**_signed(SCIENTIST), authz.TOKEN_HEADER: TOKEN},
    )
    assert response.status_code == 200
    return _events(response.text)


def test_the_events_and_the_stored_turn_carry_the_semantic_query(
    client: TestClient,
) -> None:
    conversation_id = str(uuid.uuid4())

    found = _ask(client, conversation_id, "How many orders in March 2025?")

    [planned] = [e for e in found if e["type"] == "sql"]
    assert (planned["sql"], planned["semantic_query"]) == (PLANNED, QUERY)
    [result] = [e for e in found if e["type"] == "result"]
    assert result["answer"]["semantic_query"] == ANSWERED
    record = AnswerSources.model_validate(result["sources"])
    assert record.semantic_query is not None
    assert (record.semantic_query.project, record.semantic_query.build) == (
        "sales_ontology_p3",
        5140,
    )
    assert record.semantic_query.request == ANSWERED["request"]
    assert record.semantic_query.statement == QUERY["statement"]
    assert (record.semantic_query.sql, record.semantic_query.cache) == (
        PLANNED,
        "bypass",
    )
    messages = client.get(
        f"/api/conversations/{conversation_id}", headers=_signed(SCIENTIST)
    ).json()["messages"]
    [answer] = [m for m in messages if m["role"] == "assistant"]
    assert (answer["sql_code"], answer["semantic_query"]) == (PLANNED, ANSWERED)
    assert answer["sources"]["semantic_query"]["build"] == 5140
    [asked] = Worker.submitted
    assert (asked["user_id"], asked["conversation_id"]) == (SCIENTIST, conversation_id)
    assert asked["member_token"] == TOKEN
    # The token is the question's alone: nothing kept or streamed has it.
    assert TOKEN not in json.dumps([found, messages])


def test_a_turn_that_failed_after_its_plan_keeps_the_sql_and_the_query(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Worker, "fails", True)
    conversation_id = str(uuid.uuid4())

    found = _ask(client, conversation_id, "How many orders in March 2025?")

    [error] = [e for e in found if e["type"] == "error"]
    assert error["sources"]["semantic_query"]["request"] == QUERY["request"]
    messages = client.get(
        f"/api/conversations/{conversation_id}", headers=_signed(SCIENTIST)
    ).json()["messages"]
    [answer] = [m for m in messages if m["role"] == "assistant"]
    assert (answer["sql_code"], answer["semantic_query"]) == (PLANNED, QUERY)


def test_the_next_question_is_rewritten_with_the_semantic_query(
    client: TestClient,
) -> None:
    conversation_id = str(uuid.uuid4())
    _ask(client, conversation_id, "How many orders in March 2025?")

    [turn] = _history(conversation_id)

    assert turn.semantic_query == {
        "kind": "metric_query",
        "request": ANSWERED["request"],
        "cut": False,
    }
    _ask(client, conversation_id, "And in April?")
    history = Worker.submitted[-1]["conversation_history"]
    assert history[-1]["semantic_query"] == turn.semantic_query
    text = _format_history(history)
    assert '"metrics": ["order_count"]' in text
    assert "Final SQL" not in text


# -- whose token a question runs with ----------------------------------------------


def _post(client: TestClient, headers: dict[str, str], conversation_id: str) -> Any:
    return client.post(
        "/api/chat/completions",
        json={"question": "How many orders?", "conversation_id": conversation_id},
        headers=headers,
    )


def test_a_question_without_a_member_token_is_refused_before_it_is_kept(
    client: TestClient,
) -> None:
    conversation_id = str(uuid.uuid4())

    refused = _post(client, _signed(SCIENTIST), conversation_id)

    assert refused.status_code == 401
    assert "no member token" in refused.json()["detail"]
    assert Worker.submitted == []
    assert _history(conversation_id) == []


def test_the_agents_question_runs_with_the_token_kept_under_its_members_session(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agent_chat, "_key", "agent-secret")

    def agent(session: str | None) -> dict[str, str]:
        signed = link.sign(SCIENTIST, "agent-secret")
        return signed | ({link.SESSION_HEADER: session} if session else {})

    conversation_id, other = str(uuid.uuid4()), str(uuid.uuid4())
    turns.forget()

    refused = _post(client, agent(None), conversation_id)
    assert refused.status_code == 401
    assert "keeps no member token of yours" in refused.json()["detail"]

    try:
        theirs = turns.keep("someone_else", "t-other")
        assert _post(client, agent(theirs), conversation_id).status_code == 401
        mine = turns.keep(SCIENTIST, "t-scientist")
        assert _post(client, agent(mine), conversation_id).status_code == 200
        assert _post(client, agent(mine), other).status_code == 200
    finally:
        turns.forget()

    assert [asked["member_token"] for asked in Worker.submitted] == [
        "t-scientist",
        "t-scientist",
    ]
    assert {asked["user_id"] for asked in Worker.submitted} == {SCIENTIST}

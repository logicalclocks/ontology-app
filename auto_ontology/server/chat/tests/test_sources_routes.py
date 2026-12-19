# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An answer's sources on the chat's final event and in the conversation's
history, through the app's identity check, against the session's store and
chat files in a directory of the test's own."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import time
import uuid
from typing import Any, Iterator

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.hopsworks import identity
from auto_ontology.server import authz
from auto_ontology.server.chat import router as chat
from auto_ontology.server.chat import sources, worker
from auto_ontology.server.conversations import router as conversations
from auto_ontology.server.models import AnswerSources, SourceModels

KEY = "app-secret"
SCIENTIST, OTHER = "scientist", "other_scientist"

ANSWER_SQL = 'SELECT first_name, count(*) AS rentals FROM "pagila"."rental" GROUP BY 1'
SEMANTIC_QUERY = {
    "project": "pagila_ontology",
    "build": 12,
    "kind": "metric_query",
    "request": {"metrics": ["rentals"], "group_by": ["customer__first_name"]},
    "sql": ANSWER_SQL,
    "rows": 1,
}


def _signed(username: str) -> dict[str, str]:
    """Headers signed now: the app refuses a signature a few minutes old, so a
    request never reuses headers made earlier in a long suite."""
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
    """A chat worker whose run asked the semantic project and answered."""

    # The record names the worker's generation.
    generation = "checkpoint-gen-1"

    def submit(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    #: What the worker read of the sources in its generation.
    sources: dict[str, Any] = {
        "type": worker.SOURCES_EVENT,
        "entity_resolutions": [],
        "entity_resolution_skipped": None,
    }

    def events(self) -> Iterator[dict[str, Any]]:
        yield self.sources
        yield {"type": "step", "phase": "start", "node": "semantic_query"}
        yield {
            "type": "result",
            "answer": {
                "response": "Mary rented most.",
                "sql_code": ANSWER_SQL,
                "semantic_query": SEMANTIC_QUERY,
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
    monkeypatch.setattr(
        sources, "configured_models", lambda: SourceModels(reasoning_llm="r-model")
    )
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


def test_the_final_event_and_the_history_carry_the_answers_sources(
    client: TestClient,
) -> None:
    conversation_id = str(uuid.uuid4())

    response = client.post(
        "/api/chat/completions",
        json={"question": "Who rented most?", "conversation_id": conversation_id},
        headers=_asking(SCIENTIST),
    )

    assert response.status_code == 200
    [result] = [event for event in _events(response.text) if event["type"] == "result"]
    record = AnswerSources.model_validate(result["sources"])
    assert record.question == "Who rented most?"
    assert record.ontology_generation == "checkpoint-gen-1"
    assert record.semantic_query is not None
    assert (record.semantic_query.project, record.semantic_query.build) == (
        "pagila_ontology",
        12,
    )
    assert record.semantic_query.sql == ANSWER_SQL
    assert record.models.reasoning_llm == "r-model"

    history = client.get(
        f"/api/conversations/{conversation_id}", headers=_signed(SCIENTIST)
    )
    assert history.status_code == 200
    messages = history.json()["messages"]
    assert [(m["role"], m["sources"]) for m in messages] == [
        ("user", None),
        ("assistant", result["sources"]),
    ]

    # Another member's request for it answers as if it did not exist.
    assert (
        client.get(
            f"/api/conversations/{conversation_id}", headers=_signed(OTHER)
        ).status_code
        == 404
    )


def test_the_semantic_layer_is_checked_off_the_event_loop(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    where: list[str] = []

    def calculated() -> bool:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            where.append("thread")
        else:
            where.append("event loop")
        return False

    monkeypatch.setattr(chat, "semantic_layer_calculated", calculated)

    response = client.post(
        "/api/chat/completions",
        json={"question": "Who rented most?"},
        headers=_asking(SCIENTIST),
    )

    assert response.status_code == 409
    assert where == ["thread"]


def test_a_stateless_question_gets_its_sources_on_the_event_only(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/chat/completions",
        json={"question": "Who rented most?"},
        headers=_asking(SCIENTIST),
    )

    assert response.status_code == 200
    [result] = [event for event in _events(response.text) if event["type"] == "result"]
    assert result["sources"]["semantic_query"]["sql"] == ANSWER_SQL


RESOLUTION = {
    "mention": "Mary",
    "term_id": "term-1",
    "term": "Customer",
    "entity_id": "e-1",
    "canonical_name": "Mary Smith",
    "method": "normalised",
    "score": 1.0,
    "spellings": [
        {
            "database": "pagila",
            "schema_name": "public",
            "table": "customer",
            "column": "first_name",
            "values": ["MARY", "Mary"],
        }
    ],
    "omitted": 0,
}


class ResolvingWorker(Worker):
    """A run whose first phase resolved a name."""

    sources = {**Worker.sources, "entity_resolutions": [RESOLUTION]}


def test_the_entities_resolved_before_the_agent_are_in_the_sources_only(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    class ResolvingPool(Pool):
        def acquire(self) -> Worker:
            return ResolvingWorker()

    monkeypatch.setattr(chat, "get_pool", ResolvingPool)
    conversation_id = str(uuid.uuid4())

    response = client.post(
        "/api/chat/completions",
        json={
            "question": "How much did Mary rent?",
            "conversation_id": conversation_id,
        },
        headers=_asking(SCIENTIST),
    )

    events = _events(response.text)
    assert worker.SOURCES_EVENT not in {event["type"] for event in events}
    [result] = [event for event in events if event["type"] == "result"]
    record = AnswerSources.model_validate(result["sources"])
    assert [r.model_dump(mode="json") for r in record.entity_resolutions] == [
        RESOLUTION
    ]
    assert record.entity_resolution_skipped is None
    history = client.get(
        f"/api/conversations/{conversation_id}", headers=_signed(SCIENTIST)
    ).json()["messages"]
    assert history[1]["sources"]["entity_resolutions"] == [RESOLUTION]

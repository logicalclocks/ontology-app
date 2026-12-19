# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""Stopping a question through ``POST /api/chat/cancel``, through the app's
identity check, against the session's store and chat files in a directory of
the test's own: the worker is killed, nothing of the run is kept as an
answer, a Stop after the answer changes nothing, and only the asker stops."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.hopsworks import identity
from auto_ontology.server import authz
from auto_ontology.server.chat import conversation_dal
from auto_ontology.server.chat import router as chat
from auto_ontology.server.chat import sources, worker
from auto_ontology.server.chat.tests.test_sources_routes import KEY, _signed
from auto_ontology.server.chat.tests.test_sources_routes import _asking as _sent_by
from auto_ontology.server.conversations import router as conversations
from auto_ontology.server.models import SourceModels

ASKER, OTHER = "scientist", "other_scientist"
WAIT_S = 10.0


class Worker:
    """A chat worker that plans, waits at ``gate`` until the test opens it,
    then answers; ``waiting`` is set while it waits. A worker made with
    ``after_answer`` answers first and waits after."""

    generation = "checkpoint-gen-1"

    def __init__(self, *, after_answer: bool = False) -> None:
        self.gate = threading.Event()
        self.waiting = threading.Event()
        self.after_answer = after_answer

    def submit(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def _wait(self) -> None:
        self.waiting.set()
        assert self.gate.wait(WAIT_S)

    def events(self) -> Iterator[dict[str, Any] | None]:
        yield {"type": worker.SOURCES_EVENT, "entity_resolutions": []}
        yield {"type": "step", "phase": "start", "node": "semantic_query"}
        if not self.after_answer:
            self._wait()
        yield {
            "type": "result",
            "answer": {"response": "The wwi desk took 12 orders."},
        }
        if self.after_answer:
            self._wait()


class Pool:
    """Hands out ``workers`` in turn; ``replaced`` are those killed."""

    service = None

    def __init__(self, workers: list[Worker]) -> None:
        self.workers = workers
        self.replaced: list[Worker] = []
        self.returned: list[Worker] = []

    def acquire(self) -> Worker:
        return self.workers.pop(0)

    def return_alive(self, found: Worker) -> None:
        self.returned.append(found)

    def replace(self, found: Worker) -> None:
        self.replaced.append(found)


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
    monkeypatch.setattr(chat, "_build_charts_event", lambda *_args: None)
    monkeypatch.setattr(
        sources, "configured_models", lambda: SourceModels(reasoning_llm="r-model")
    )
    app = FastAPI(dependencies=[Depends(authz.authorize)])
    app.add_middleware(authz.IdentityMiddleware)
    app.include_router(chat.router, prefix="/api")
    app.include_router(conversations.router, prefix="/api")
    return TestClient(app)


def _pool(monkeypatch: pytest.MonkeyPatch, *workers: Worker) -> Pool:
    pool = Pool(list(workers))
    monkeypatch.setattr(chat, "get_pool", lambda: pool)
    return pool


def _events(body: str) -> list[dict[str, Any]]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in body.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


def _asking(client: TestClient, conversation_id: str) -> Callable[[], Any]:
    """Ask in a thread of its own; returns what waits for its response."""
    answered: list[Any] = []

    def ask() -> None:
        answered.append(
            client.post(
                "/api/chat/completions",
                json={
                    "question": "How many orders?",
                    "conversation_id": conversation_id,
                },
                headers=_sent_by(ASKER),
            )
        )

    thread = threading.Thread(target=ask, daemon=True)
    thread.start()

    def response() -> Any:
        thread.join(WAIT_S)
        assert answered, "the question never answered"
        return answered[0]

    return response


def _stop(client: TestClient, conversation_id: str, who: str = ASKER) -> Any:
    return client.post(
        f"/api/chat/cancel?conversation_id={conversation_id}", headers=_signed(who)
    )


def _messages(client: TestClient, conversation_id: str) -> list[tuple[str, str]]:
    found = client.get(f"/api/conversations/{conversation_id}", headers=_signed(ASKER))
    assert found.status_code == 200, found.text
    return [(m["role"], m["content"]) for m in found.json()["messages"]]


def _until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + WAIT_S
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def test_a_stopped_question_kills_its_worker_and_keeps_no_answer(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    stopped, again = Worker(), Worker()
    again.gate.set()
    pool = _pool(monkeypatch, stopped, again)
    conversation_id = str(uuid.uuid4())

    response = _asking(client, conversation_id)
    assert stopped.waiting.wait(WAIT_S)
    answer = _stop(client, conversation_id)
    # The worker queued its answer just before it was killed.
    stopped.gate.set()

    assert answer.status_code == 200, answer.text
    assert answer.json() == {"cancelled": True}
    assert pool.replaced == [stopped]
    streamed = [event["type"] for event in _events(response().text)]
    assert streamed[-1] == "stopped" and "result" not in streamed
    assert _messages(client, conversation_id) == [
        ("user", "How many orders?"),
        (conversation_dal.STOPPED, ""),
    ]
    assert conversation_dal._history(conversation_id) == []

    asked = client.post(
        "/api/chat/completions",
        json={"question": "How many orders?", "conversation_id": conversation_id},
        headers=_sent_by(ASKER),
    )
    assert asked.status_code == 200, asked.text
    assert "result" in [event["type"] for event in _events(asked.text)]
    assert [turn.response for turn in conversation_dal._history(conversation_id)] == [
        "The wwi desk took 12 orders."
    ]


def test_a_stop_after_the_answer_changes_nothing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    charting = Worker(after_answer=True)
    pool = _pool(monkeypatch, charting)
    conversation_id = str(uuid.uuid4())

    response = _asking(client, conversation_id)
    assert charting.waiting.wait(WAIT_S)
    late = _stop(client, conversation_id)
    charting.gate.set()

    assert late.status_code == 200, late.text
    assert late.json() == {"cancelled": False}
    assert "result" in [event["type"] for event in _events(response().text)]
    assert pool.replaced == [] and pool.returned == [charting]
    assert _messages(client, conversation_id) == [
        ("user", "How many orders?"),
        ("assistant", "The wwi desk took 12 orders."),
    ]
    finished = _stop(client, conversation_id)
    assert finished.json() == {"cancelled": False}
    assert len(_messages(client, conversation_id)) == 2


def test_only_the_asker_stops_a_question(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    running = Worker()
    pool = _pool(monkeypatch, running)
    conversation_id = str(uuid.uuid4())

    response = _asking(client, conversation_id)
    assert running.waiting.wait(WAIT_S)
    refused = _stop(client, conversation_id, who=OTHER)
    running.gate.set()

    assert refused.status_code == 403, refused.text
    assert pool.replaced == []
    assert "result" in [event["type"] for event in _events(response().text)]
    assert _stop(client, conversation_id, who=OTHER).status_code == 403


def test_a_stop_while_the_question_is_kept_marks_it_once_kept(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    unused = Worker()
    pool = _pool(monkeypatch, unused)
    keeping, kept = threading.Event(), threading.Event()
    prepare = conversation_dal.prepare_conversation

    def slow(**kwargs: Any) -> Any:
        keeping.set()
        assert kept.wait(WAIT_S)
        return prepare(**kwargs)

    monkeypatch.setattr(chat, "prepare_conversation", slow)
    conversation_id = str(uuid.uuid4())

    response = _asking(client, conversation_id)
    assert keeping.wait(WAIT_S)
    stopped = _stop(client, conversation_id)
    kept.set()

    assert stopped.json() == {"cancelled": True}
    assert [event["type"] for event in _events(response().text)] == ["stopped"]
    assert pool.replaced == [unused] and not unused.waiting.is_set()
    _until(lambda: len(_messages(client, conversation_id)) == 2)
    assert _messages(client, conversation_id) == [
        ("user", "How many orders?"),
        (conversation_dal.STOPPED, ""),
    ]


def test_a_stop_marks_its_own_question_when_another_is_kept_before_the_mark(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Stop frees the conversation before its mark is written, so another
    tab's question is kept, and answered, between the stopped question and
    the mark: the mark names the stopped question, not the one before it."""
    stopped, answering = Worker(), Worker()
    answering.gate.set()
    _pool(monkeypatch, stopped, answering)
    marking, asked = threading.Event(), threading.Event()
    persist = conversation_dal.persist_stopped

    def late(**kwargs: Any) -> None:
        marking.set()
        assert asked.wait(WAIT_S)
        persist(**kwargs)

    monkeypatch.setattr(chat, "persist_stopped", late)
    conversation_id = str(uuid.uuid4())

    response = _asking(client, conversation_id)
    assert stopped.waiting.wait(WAIT_S)
    stops: list[Any] = []
    stopping = threading.Thread(
        target=lambda: stops.append(_stop(client, conversation_id)), daemon=True
    )
    stopping.start()
    assert marking.wait(WAIT_S)
    other_tab = client.post(
        "/api/chat/completions",
        json={"question": "Which orders shipped?", "conversation_id": conversation_id},
        headers=_sent_by(ASKER),
    )
    asked.set()
    stopping.join(WAIT_S)
    stopped.gate.set()

    assert stops[0].json() == {"cancelled": True}
    assert "stopped" in [event["type"] for event in _events(response().text)]
    assert "result" in [event["type"] for event in _events(other_tab.text)]
    found = client.get(f"/api/conversations/{conversation_id}", headers=_signed(ASKER))
    messages = found.json()["messages"]
    assert [(m["role"], m["content"]) for m in messages] == [
        ("user", "How many orders?"),
        ("user", "Which orders shipped?"),
        ("assistant", "The wwi desk took 12 orders."),
        (conversation_dal.STOPPED, ""),
    ]
    assert messages[-1]["stops"] == messages[0]["id"]
    assert [turn.question for turn in conversation_dal._history(conversation_id)] == [
        "Which orders shipped?"
    ]

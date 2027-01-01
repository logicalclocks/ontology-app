# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The app's chat as the agent asks it, and a turn run against it."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest

from auto_ontology.agent import link
from auto_ontology.agent import turn as turns
from auto_ontology.agent.app import (
    SESSION_STATE,
    announce,
    only_on_the_chat_page,
    run_turn,
    session_of,
    system_directory,
)
from auto_ontology.agent.engine import Engine, EngineError, conversation_of

MESSAGE = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
SESSION = "s3ss10n-of-the-scientists-page"


def _sse(*events: Any) -> bytes:
    lines = [f"data: {json.dumps(event)}\n\n" for event in events]
    return ("".join(lines) + ": heartbeat\n\ndata: [DONE]\n\n").encode()


@pytest.fixture
def system(tmp_path: Path) -> Path:
    link.ensure_key(tmp_path)
    link.write_address(
        tmp_path, link.Address("http://app-svc:8080", "https://host/app/")
    )
    return tmp_path


class _App:
    """The app's chat routes, recording what the agent sent."""

    def __init__(self, completions: httpx.Response) -> None:
        self.completions = completions
        self.requests: list[httpx.Request] = []
        self.cancelled: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/api/chat/cancel":
            self.cancelled.append(request.url.params["conversation_id"])
            return httpx.Response(200, json={"cancelled": True})
        return self.completions


def _asked(
    engine: Engine, question: str = "How many?", session: str | None = SESSION
) -> list[dict[str, Any]]:
    async def run() -> list[dict[str, Any]]:
        return [
            event
            async for event in engine.ask(
                question,
                member="scientist",
                conversation=conversation_of("t-1"),
                session=session,
            )
        ]

    return asyncio.run(run())


def test_a_question_is_signed_for_its_member_and_names_the_apps_conversation(
    system: Path,
) -> None:
    app = _App(httpx.Response(200, content=_sse({"type": "step", "node": "plan"})))
    engine = Engine(system, transport=httpx.MockTransport(app))

    events = _asked(engine)

    assert events == [{"type": "step", "node": "plan"}]
    request = app.requests[0]
    assert str(request.url) == "http://app-svc:8080/api/chat/completions"
    assert json.loads(request.content) == {
        "question": "How many?",
        "conversation_id": str(conversation_of("t-1")),
    }
    assert request.headers["x-auto-ontology-source"] == "agent"
    assert link.verify(request.headers, link.read_key(system)) == "scientist"
    assert request.headers[link.SESSION_HEADER] == SESSION


def test_a_question_without_a_session_carries_none(system: Path) -> None:
    app = _App(httpx.Response(200, content=_sse({"type": "step", "node": "plan"})))

    _asked(Engine(system, transport=httpx.MockTransport(app)), session=None)

    assert link.SESSION_HEADER not in app.requests[0].headers


class _Run:
    def __init__(self, state: Any) -> None:
        self.state = state


@pytest.mark.parametrize(
    ("state", "found"),
    [
        ({SESSION_STATE: SESSION, "other": 1}, SESSION),
        ({}, None),
        (None, None),
        ([SESSION], None),
        ({SESSION_STATE: 7}, None),
        ({SESSION_STATE: ""}, None),
        ({SESSION_STATE: "two\nlines"}, None),
    ],
)
def test_the_session_is_read_from_the_runs_state(state: Any, found: str | None) -> None:
    assert session_of(_Run(state)) == found


def test_the_agents_conversation_names_one_conversation_of_the_app() -> None:
    assert conversation_of("t-1") == conversation_of("t-1")
    assert conversation_of("t-1") != conversation_of("t-2")
    assert isinstance(conversation_of("member-tag-1f0c"), uuid.UUID)


def test_a_question_the_app_refuses_says_why(system: Path) -> None:
    app = _App(httpx.Response(409, json={"detail": "Conversation in progress"}))
    engine = Engine(system, transport=httpx.MockTransport(app))

    with pytest.raises(EngineError, match="Conversation in progress") as refused:
        _asked(engine)

    assert refused.value.status == 409


def test_an_app_that_never_started_or_is_down_is_named(tmp_path: Path) -> None:
    with pytest.raises(EngineError, match="has not started"):
        _asked(Engine(tmp_path))

    link.ensure_key(tmp_path)
    link.write_address(tmp_path, link.Address("http://app-svc:8080"))

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(EngineError, match="not answering"):
        _asked(Engine(tmp_path, transport=httpx.MockTransport(down)))


def test_a_question_and_its_stop_wait_a_bounded_time_for_the_app(
    system: Path,
) -> None:
    app = _App(httpx.Response(200, content=_sse({"type": "stopped"})))
    engine = Engine(system, transport=httpx.MockTransport(app))

    _asked(engine)
    asyncio.run(
        engine.stop(
            member="scientist", conversation=conversation_of("t-1"), session=SESSION
        )
    )

    asked, stopped = (request.extensions["timeout"] for request in app.requests)
    assert asked["read"] is not None
    assert all(wait is not None and wait < asked["read"] for wait in stopped.values())


class _Steps:
    def __init__(self) -> None:
        self.seen: list[str] = []

    async def open(self, opened: turns.Opened) -> None:
        self.seen.append(f"open {opened.node}")

    async def close(self, closed: turns.Closed) -> None:
        self.seen.append(f"close {closed.key}")


def _events() -> bytes:
    return _sse(
        {
            "type": "step",
            "node": "semantic_plan",
            "label": "Planning",
            "phase": "start",
        },
        {"type": "step", "node": "semantic_plan", "label": "Planning", "phase": "end"},
        {
            "type": "result",
            "message_id": MESSAGE,
            "answer": {"response": "12.", "sql_response_from_db": [{"n": "12"}]},
        },
        {"type": "charts", "content": "table", "sql_response": "[]"},
    )


def test_a_turn_streams_the_answer_then_its_whole_reply(system: Path) -> None:
    app = _App(httpx.Response(200, content=_events()))
    engine = Engine(system, transport=httpx.MockTransport(app))
    steps = _Steps()

    async def run() -> list[Any]:
        return [
            part
            async for part in run_turn(
                engine,
                "How many?",
                member="scientist",
                thread="t-1",
                session=SESSION,
                steps=steps,
            )
        ]

    parts = asyncio.run(run())

    assert steps.seen == ["open semantic_plan", "close semantic_plan-1"]
    reply = parts[-1]
    assert isinstance(reply, turns.Reply)
    assert "".join(parts[:-1]) == reply.text
    assert reply.text.startswith("12.\n\n[Open this answer in the ontology app](")
    assert f"https://host/app/#/chat?focus={conversation_of('t-1')}" in reply.text
    assert app.cancelled == []


def test_a_turn_cut_short_stops_the_apps_work_on_it(system: Path) -> None:
    app = _App(httpx.Response(200, content=_events()))
    engine = Engine(system, transport=httpx.MockTransport(app))

    async def run() -> None:
        turn = run_turn(
            engine,
            "How many?",
            member="scientist",
            thread="t-1",
            session=SESSION,
            steps=_Steps(),
        )
        assert await anext(turn) == "12."
        await turn.aclose()

    asyncio.run(run())

    assert app.cancelled == [str(conversation_of("t-1"))]
    assert link.verify(app.requests[-1].headers, link.read_key(system)) == "scientist"
    assert app.requests[-1].headers[link.SESSION_HEADER] == SESSION


def test_a_refused_turn_replies_with_the_reason_and_stops_nothing(
    system: Path,
) -> None:
    app = _App(httpx.Response(409, json={"detail": "The semantic layer is not built"}))
    engine = Engine(system, transport=httpx.MockTransport(app))

    async def run() -> list[Any]:
        return [
            part
            async for part in run_turn(
                engine,
                "How many?",
                member="scientist",
                thread="t-1",
                session=SESSION,
                steps=_Steps(),
            )
        ]

    (reply,) = asyncio.run(run())

    assert reply.failed and reply.text == "The semantic layer is not built"
    assert app.cancelled == []


def test_a_question_without_a_session_is_refused_with_where_to_ask_it(
    system: Path,
) -> None:
    """The Hopsworks agent panel, another agent and an evaluation reach the
    agent without a chat page's session: the app is not asked."""
    app = _App(httpx.Response(200, content=_events()))
    engine = Engine(system, transport=httpx.MockTransport(app))

    async def run() -> list[Any]:
        return [
            part
            async for part in run_turn(
                engine,
                "How many?",
                member="scientist",
                thread="t-1",
                session=None,
                steps=_Steps(),
            )
        ]

    (reply,) = asyncio.run(run())

    assert reply.failed and app.requests == []
    assert reply.text == only_on_the_chat_page("https://host/app/")
    assert "Chat page (https://host/app/#/chat)" in reply.text
    # The agent's chat page renews its session on the app's own refusal.
    assert reply.text.startswith("The ontology app keeps no member token of yours")
    assert "Chat page, which" in only_on_the_chat_page(None)


def test_a_system_is_found_in_its_owners_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOPSFS_USER_HOME_DIR", str(tmp_path))

    assert system_directory("bank-ontology") == tmp_path / "bank-ontology"
    assert system_directory("/hopsfs/Users/a/bank") == Path("/hopsfs/Users/a/bank")


def test_an_agent_deployment_records_itself_for_the_app(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("DEPLOYMENT_NAME", raising=False)
    announce(tmp_path)
    assert link.read_agent(tmp_path) is None

    monkeypatch.setenv("DEPLOYMENT_NAME", "bankontologyagent")
    announce(tmp_path)
    assert link.read_agent(tmp_path) == "bankontologyagent"


@pytest.mark.parametrize(
    ("error", "changes", "said"),
    [
        (httpx.ConnectError("refused"), True, "is not answering"),
        (httpx.ReadTimeout("slow"), True, "may be in the ontology already"),
        (httpx.ReadTimeout("slow"), False, "did not answer in time"),
    ],
)
def test_a_change_the_app_did_not_confirm_is_not_said_to_have_failed(
    system: Path, error: httpx.HTTPError, changes: bool, said: str
) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise error

    engine = Engine(system, transport=httpx.MockTransport(fail))

    with pytest.raises(EngineError, match=said):
        asyncio.run(
            engine.call(
                "POST", "/api/x", member="sara", session=SESSION, changes=changes
            )
        )


def test_a_body_the_app_refuses_says_which_field(system: Path) -> None:
    detail = [{"loc": ["body", "limit"], "msg": "Input should be at most 1000"}]
    refused = httpx.Response(422, json={"detail": detail})
    engine = Engine(system, transport=httpx.MockTransport(lambda _: refused))

    with pytest.raises(EngineError, match="body.limit: Input should be at most 1000"):
        asyncio.run(
            engine.call("POST", "/api/graph/query", member="sara", session=SESSION)
        )

# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""Whether the agent's chat is served: the link the app keeps, and the chat
app Hopsworks has for the agent; and the member tokens it keeps for the
agent's questions."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.agent import link
from auto_ontology.hopsworks import identity
from auto_ontology.server import authz, graph_binding
from auto_ontology.server.agent_chat import router, service, turns
from auto_ontology.server.entities.tests.test_router import KEY, _signed


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(router.router, prefix="/api")
    return TestClient(app)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    monkeypatch.setenv("HOSTNAME", "pythonapp-shop--bank-6bb464f989-6c8gc")
    service.start(tmp_path)
    yield tmp_path
    service.stop()


def test_starting_keeps_the_link(started: Path) -> None:
    assert service.key() == link.read_key(started)
    assert link.read_address(started) == link.Address(
        "http://pythonapp-shop--bank-svc:8080"
    )
    service.stop()
    assert service.key() is None


def test_a_system_without_an_agent_serves_its_own_chat(
    client: TestClient, started: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    monkeypatch.setattr(service, "_lookup", asked.append)

    assert client.get("/api/agent-chat").json() == {"enabled": False, "page": None}
    assert asked == [], "Hopsworks is not asked about an agent that never started"


def test_the_agents_chat_app_is_framed_while_it_serves(
    client: TestClient, started: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    link.write_agent(started, "bankagent")
    found = {"bankagent": service.ChatApp("bankagent_chat", True)}
    asked: list[str] = []

    def lookup(deployment: str) -> service.ChatApp | None:
        asked.append(deployment)
        return found.get(deployment)

    monkeypatch.setattr(service, "_lookup", lookup)

    assert client.get("/api/agent-chat").json() == {
        "enabled": True,
        "page": "../bankagent_chat/",
    }
    # Asked once for a while: every Chat page opened does not ask Hopsworks again.
    assert client.get("/api/agent-chat").json()["enabled"] is True
    assert asked == ["bankagent"]


@pytest.mark.parametrize(
    "app", [None, service.ChatApp("bankagent_chat", False)], ids=["none", "stopped"]
)
def test_an_agent_without_a_serving_chat_app_leaves_the_apps_own_chat(
    client: TestClient,
    started: Path,
    monkeypatch: pytest.MonkeyPatch,
    app: service.ChatApp | None,
) -> None:
    link.write_agent(started, "bankagent")
    monkeypatch.setattr(service, "_lookup", lambda deployment: app)

    assert client.get("/api/agent-chat").json() == {"enabled": False, "page": None}


def test_what_hopsworks_said_is_asked_again_after_a_while(
    started: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    link.write_agent(started, "bankagent")
    answers = [None, service.ChatApp("bankagent_chat", True)]
    monkeypatch.setattr(service, "_lookup", lambda deployment: answers.pop(0))
    clock = [100.0]
    monkeypatch.setattr(service.time, "monotonic", lambda: clock[0])

    assert service.chat_app() is None
    clock[0] += service.CACHE_SECONDS - 1
    assert service.chat_app() is None
    clock[0] += 2
    assert service.chat_app() == service.ChatApp("bankagent_chat", True)


def test_a_hopsworks_that_does_not_answer_leaves_the_apps_own_chat(
    client: TestClient, started: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    link.write_agent(started, "bankagent")

    def down(deployment: str) -> service.ChatApp | None:
        raise ConnectionError("no route to Hopsworks")

    monkeypatch.setattr(service, "_lookup", down)

    assert client.get("/api/agent-chat").json() == {"enabled": False, "page": None}


# -- the member's token for the agent's questions ------------------------------------


@pytest.fixture
def members(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """The app behind the proxy's signatures, with its route permissions."""
    monkeypatch.setenv(identity.KEY_ENV, KEY)
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    roles = {"ann": "editor", "bob": "editor", "olle": "reader"}
    monkeypatch.setattr(identity.member_roles, "role", roles.get)
    app = FastAPI(dependencies=[Depends(authz.authorize)])
    app.add_middleware(authz.IdentityMiddleware)
    app.include_router(router.router, prefix="/api")
    turns.forget()
    yield TestClient(app)
    turns.forget()


def _keep(
    client: TestClient, user: str, token: str | None, body: dict[str, str] | None = None
) -> Any:
    headers = _signed(user) | ({authz.TOKEN_HEADER: token} if token else {})
    return client.post("/api/agent-chat/turn", json=body or {}, headers=headers)


def test_the_chat_page_has_the_callers_token_kept_under_its_session(
    members: TestClient,
) -> None:
    kept = _keep(members, "ann", "t-1")

    assert kept.status_code == 200, kept.text
    session = kept.json()["session"]
    assert kept.json() == {"session": session, "seconds": turns.KEEP_SECONDS}
    assert turns.token("ann", session) == "t-1"

    again = _keep(members, "ann", "t-2", {"session": session})
    assert again.json()["session"] == session
    assert turns.token("ann", session) == "t-2"


def test_a_session_of_another_member_gets_the_caller_a_new_one(
    members: TestClient,
) -> None:
    anns = _keep(members, "ann", "t-ann").json()["session"]

    bobs = _keep(members, "bob", "t-bob", {"session": anns}).json()["session"]

    assert bobs != anns
    assert turns.token("ann", anns) == "t-ann"
    assert turns.token("bob", bobs) == "t-bob"


def test_without_a_token_nothing_is_kept(members: TestClient) -> None:
    refused = _keep(members, "ann", None)
    assert refused.status_code == 401
    assert "no member token" in refused.json()["detail"]
    assert turns._kept == {}


def test_a_member_who_may_not_chat_keeps_none(members: TestClient) -> None:
    assert _keep(members, "olle", "t-1").status_code == 403
    assert turns._kept == {}


def test_the_route_is_in_both_route_tables() -> None:
    route = "POST /api/agent-chat/turn"
    assert authz.route_permissions()[route] == {"chat:use"}
    assert graph_binding.route_graph()[route] == graph_binding.NONE

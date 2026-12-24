# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The chat agent as a caller of the app: for whom, on which routes, under
which member's chat page session, and with which member's token."""

from __future__ import annotations

import hashlib
import hmac
import time
from collections.abc import Iterator

import pytest
from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.testclient import TestClient

from auto_ontology.agent import link
from auto_ontology.hopsworks import identity
from auto_ontology.server import authz
from auto_ontology.server.agent_chat import router as agent_chat
from auto_ontology.server.agent_chat import service, turns

APP_KEY = "app-secret"
AGENT_KEY = "agent-secret"


def _proxy_signed(username: str) -> dict[str, str]:
    now = int(time.time())
    signature = hmac.new(
        APP_KEY.encode(), f"{username}\n{now}".encode(), hashlib.sha256
    ).hexdigest()
    return {
        "X-Hopsworks-User": username,
        "X-Hopsworks-User-Time": str(now),
        "X-Hopsworks-User-Signature": signature,
    }


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv(identity.KEY_ENV, APP_KEY)
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    roles = {
        "owner": "admin",
        "scientist": "editor",
        "analyst": "editor",
        "observer": "reader",
    }
    monkeypatch.setattr(identity.member_roles, "role", roles.get)
    monkeypatch.setattr(service, "_key", AGENT_KEY)
    monkeypatch.setattr(
        authz,
        "route_permissions",
        lambda: {
            "POST /api/chat/completions": frozenset({"chat:use"}),
            "POST /api/chat/cancel": frozenset({"conversation:write"}),
            "POST /api/custom-analyses/suggestions": frozenset({"chat:use"}),
            "POST /api/agent-chat/turn": frozenset({"chat:use"}),
            "GET /api/terms": frozenset({"catalog:read"}),
        },
    )
    app = FastAPI(dependencies=[Depends(authz.authorize)])
    app.add_middleware(authz.IdentityMiddleware)
    api = APIRouter()

    @api.post("/chat/completions")
    def chat(request: Request) -> dict:
        caller = authz.current_caller(request)
        return {"username": caller.username, "role": caller.role}

    @api.post("/custom-analyses/suggestions")
    def token(request: Request) -> dict:
        return {"token": authz.member_token(request)}

    @api.post("/chat/cancel")
    def cancel() -> dict:
        return {"cancelled": False}

    @api.get("/terms")
    def terms() -> list:
        return []

    app.include_router(api, prefix="/api")
    app.include_router(agent_chat.router, prefix="/api")
    turns.forget()
    yield TestClient(app)
    turns.forget()


def _opened(client: TestClient, member: str, token: str) -> str:
    """The session of a chat page ``member`` opened, through the proxy."""
    kept = client.post(
        "/api/agent-chat/turn",
        json={},
        headers={**_proxy_signed(member), authz.TOKEN_HEADER: token},
    )
    assert kept.status_code == 200, kept.text
    return kept.json()["session"]


def _agent(member: str, session: str | None = None) -> dict[str, str]:
    """The headers of a request the agent makes for ``member``."""
    headers = link.sign(member, AGENT_KEY)
    if session is not None:
        headers[link.SESSION_HEADER] = session
    return headers


def test_the_agent_asks_as_the_member_it_names_with_their_role(
    client: TestClient,
) -> None:
    scientists = _opened(client, "scientist", "t-scientist")
    owners = _opened(client, "owner", "t-owner")

    response = client.post(
        "/api/chat/completions", headers=_agent("scientist", scientists)
    )

    assert response.status_code == 200
    assert response.json() == {"username": "scientist", "role": "editor"}
    stopped = client.post("/api/chat/cancel", headers=_agent("owner", owners))
    assert stopped.status_code == 200


def test_the_agent_calls_the_chat_routes_only(client: TestClient) -> None:
    owners = _opened(client, "owner", "t-owner")

    response = client.get("/api/terms", headers=_agent("owner", owners))

    assert response.status_code == 401
    assert "may not call this route" in response.json()["detail"]


def test_a_member_the_project_does_not_have_is_refused(client: TestClient) -> None:
    session = turns.keep("stranger", "t-stranger")

    response = client.post("/api/chat/completions", headers=_agent("stranger", session))

    assert response.status_code == 403


def test_the_members_own_permissions_decide(client: TestClient) -> None:
    # An Observer may not chat, whoever asks for them.
    session = turns.keep("observer", "t-observer")

    response = client.post("/api/chat/completions", headers=_agent("observer", session))

    assert response.status_code == 403
    assert "chat:use" in response.json()["detail"]


def test_a_bad_agent_signature_is_refused_even_beside_the_proxys(
    client: TestClient,
) -> None:
    owners = _opened(client, "owner", "t-owner")
    forged = {**link.sign("owner", "not-the-key"), link.SESSION_HEADER: owners}

    response = client.post(
        "/api/chat/completions", headers={**_proxy_signed("observer"), **forged}
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "bad signature"


def test_an_app_that_keeps_no_key_takes_no_agent_signature(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    owners = _opened(client, "owner", "t-owner")
    monkeypatch.setattr(service, "_key", None)

    response = client.post("/api/chat/completions", headers=_agent("owner", owners))

    assert response.status_code == 401
    assert "no chat agent" in response.json()["detail"]


def test_the_app_proxys_signature_still_names_a_member(client: TestClient) -> None:
    response = client.post("/api/chat/completions", headers=_proxy_signed("owner"))

    assert response.status_code == 200
    assert response.json() == {"username": "owner", "role": "admin"}


# -- the session and the token a question of the agent runs with -----------------


def _token(client: TestClient, headers: dict[str, str]) -> object:
    return client.post("/api/custom-analyses/suggestions", headers=headers)


def test_each_question_runs_with_the_token_kept_under_its_members_session(
    client: TestClient,
) -> None:
    scientists = _opened(client, "scientist", "t-scientist")
    analysts = _opened(client, "analyst", "t-analyst")

    mine = _token(client, _agent("scientist", scientists))
    theirs = _token(client, _agent("analyst", analysts))

    assert mine.json() == {"token": "t-scientist"}
    assert theirs.json() == {"token": "t-analyst"}
    again = client.post(
        "/api/agent-chat/turn",
        json={"session": scientists},
        headers={**_proxy_signed("scientist"), authz.TOKEN_HEADER: "t-scientist-2"},
    )
    assert again.json()["session"] == scientists
    assert _token(client, _agent("scientist", scientists)).json() == {
        "token": "t-scientist-2"
    }


@pytest.mark.parametrize(
    "path", ["/api/custom-analyses/suggestions", "/api/chat/completions"]
)
def test_a_question_under_another_members_session_is_refused_whatever_it_names(
    client: TestClient, path: str
) -> None:
    """The analyst's question carries the analyst's own session; naming the
    scientist, or no session, or one the app never made, it runs as nobody."""
    _opened(client, "scientist", "t-scientist")
    analysts = _opened(client, "analyst", "t-analyst")

    for headers in (
        _agent("scientist", analysts),
        _agent("scientist"),
        _agent("scientist", "a-session-the-app-never-made"),
    ):
        refused = client.post(path, headers=headers)

        assert refused.status_code == 401, headers
        assert "keeps no member token of yours" in refused.json()["detail"]
        assert "t-scientist" not in refused.text and "t-analyst" not in refused.text


def test_a_question_stops_only_under_its_members_session(client: TestClient) -> None:
    _opened(client, "scientist", "t-scientist")
    analysts = _opened(client, "analyst", "t-analyst")

    refused = client.post("/api/chat/cancel", headers=_agent("scientist", analysts))

    assert refused.status_code == 401


def test_a_session_ends_with_its_page(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [1000.0]
    monkeypatch.setattr(turns, "_now", lambda: now[0])
    scientists = _opened(client, "scientist", "t-scientist")

    now[0] += turns.KEEP_SECONDS

    refused = _token(client, _agent("scientist", scientists))
    assert refused.status_code == 401


def test_a_token_on_the_agents_own_request_is_not_taken(client: TestClient) -> None:
    """The agent reaches the app beside the proxy, which strips what a
    client sends under the header: only the proxy's requests carry one."""
    sent = {"X-Hopsworks-User-Token": "t-forged"}
    assert _token(client, {**_agent("scientist"), **sent}).status_code == 401
    scientists = _opened(client, "scientist", "t-kept")
    assert _token(client, {**_agent("scientist", scientists), **sent}).json() == {
        "token": "t-kept"
    }

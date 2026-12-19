# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The chat agent as a caller of the app: for whom, on which routes, and with
which member's token."""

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
    roles = {"owner": "admin", "scientist": "editor", "observer": "reader"}
    monkeypatch.setattr(identity.member_roles, "role", roles.get)
    monkeypatch.setattr(service, "_key", AGENT_KEY)
    monkeypatch.setattr(
        authz,
        "route_permissions",
        lambda: {
            "POST /api/chat/completions": frozenset({"chat:use"}),
            "POST /api/chat/cancel": frozenset({"conversation:write"}),
            "POST /api/custom-analyses/suggestions": frozenset({"chat:use"}),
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
    def token(request: Request, conversation_id: str | None = None) -> dict:
        return {"token": authz.member_token(request, conversation_id)}

    @api.post("/chat/cancel")
    def cancel() -> dict:
        return {"cancelled": False}

    @api.get("/terms")
    def terms() -> list:
        return []

    app.include_router(api, prefix="/api")
    turns.forget()
    yield TestClient(app)
    turns.forget()


def test_the_agent_asks_as_the_member_it_names_with_their_role(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/chat/completions", headers=link.sign("scientist", AGENT_KEY)
    )

    assert response.status_code == 200
    assert response.json() == {"username": "scientist", "role": "editor"}
    stopped = client.post("/api/chat/cancel", headers=link.sign("owner", AGENT_KEY))
    assert stopped.status_code == 200


def test_the_agent_calls_the_chat_routes_only(client: TestClient) -> None:
    response = client.get("/api/terms", headers=link.sign("owner", AGENT_KEY))

    assert response.status_code == 401
    assert "may not call this route" in response.json()["detail"]


def test_a_member_the_project_does_not_have_is_refused(client: TestClient) -> None:
    response = client.post(
        "/api/chat/completions", headers=link.sign("stranger", AGENT_KEY)
    )

    assert response.status_code == 403


def test_the_members_own_permissions_decide(client: TestClient) -> None:
    # An Observer may not chat, whoever asks for them.
    response = client.post(
        "/api/chat/completions", headers=link.sign("observer", AGENT_KEY)
    )

    assert response.status_code == 403
    assert "chat:use" in response.json()["detail"]


def test_a_bad_agent_signature_is_refused_even_beside_the_proxys(
    client: TestClient,
) -> None:
    forged = link.sign("owner", "not-the-key")

    response = client.post(
        "/api/chat/completions", headers={**_proxy_signed("observer"), **forged}
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "bad signature"


def test_an_app_that_keeps_no_key_takes_no_agent_signature(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service, "_key", None)

    response = client.post(
        "/api/chat/completions", headers=link.sign("owner", AGENT_KEY)
    )

    assert response.status_code == 401
    assert "no chat agent" in response.json()["detail"]


def test_the_app_proxys_signature_still_names_a_member(client: TestClient) -> None:
    response = client.post("/api/chat/completions", headers=_proxy_signed("owner"))

    assert response.status_code == 200
    assert response.json() == {"username": "owner", "role": "admin"}


# -- the token a question of the agent runs with ---------------------------------


def _token(client: TestClient, member: str, query: str = "", **headers: str) -> object:
    return client.post(
        f"/api/custom-analyses/suggestions{query}",
        headers={**link.sign(member, AGENT_KEY), **headers},
    )


def test_the_agents_question_for_a_member_uses_the_token_kept_for_them(
    client: TestClient,
) -> None:
    turns.keep("scientist", "t-any")
    turns.keep("scientist", "t-c1", "c1")

    assert _token(client, "scientist").json() == {"token": "t-any"}
    assert _token(client, "scientist", "?conversation_id=c1").json() == {
        "token": "t-c1"
    }
    assert _token(client, "scientist", "?conversation_id=c2").json() == {
        "token": "t-any"
    }


def test_the_agents_question_for_a_member_without_a_kept_token_is_refused(
    client: TestClient,
) -> None:
    turns.keep("scientist", "t-any")

    refused = _token(client, "owner")

    assert refused.status_code == 401
    assert "keeps no member token of yours" in refused.json()["detail"]
    assert "t-any" not in refused.text


def test_a_token_kept_for_one_conversation_answers_no_other(client: TestClient) -> None:
    turns.keep("scientist", "t-c1", "c1")
    assert _token(client, "scientist", "?conversation_id=c2").status_code == 401


def test_a_token_on_the_agents_own_request_is_not_taken(client: TestClient) -> None:
    """The agent reaches the app beside the proxy, which strips what a
    client sends under the header: only the proxy's requests carry one."""
    sent = {"X-Hopsworks-User-Token": "t-forged"}
    assert _token(client, "scientist", **sent).status_code == 401
    turns.keep("scientist", "t-kept")
    assert _token(client, "scientist", **sent).json() == {"token": "t-kept"}

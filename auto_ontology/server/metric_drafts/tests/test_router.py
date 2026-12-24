# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The draft routes (plan D43): only the asker reads and confirms a draft,
a confirmation names the hash chat showed, can be repeated, answers the
question and adds the answer to the conversation it was asked in, and its
mirror of the served build names no member (plan D41); and both routes are
in the route tables."""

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

from auto_ontology.dal import schema as s
from auto_ontology.dal.metric_drafts import insert_draft
from auto_ontology.hopsworks import identity, semantic_publish
from auto_ontology.hopsworks.semantic_project import Project
from auto_ontology.retrieval.semantic_chat import drafts
from auto_ontology.retrieval.semantic_chat.drafts import Confirmer
from auto_ontology.retrieval.semantic_chat.tests.support import (
    FakeAsk,
    FakeClock,
    chat,
    draft,
    wwi_system,
)
from auto_ontology.server import authz, graph_binding
from auto_ontology.server.chat.conversation_dal import create_conversation
from auto_ontology.server.conversations import router as conversations
from auto_ontology.server.metric_drafts import router as drafts_router
from auto_ontology.store import context, cypher, lease
from auto_ontology.store.testing import AppGraph

KEY = "app-secret"
ASKER, OTHER = "scientist", "other_scientist"
NAME = "sales_products.stock_value"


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


def _as(username: str) -> dict[str, str]:
    """What Hopsworks sends with a request of ``username``."""
    return {**_signed(username), authz.TOKEN_HEADER: f"token-of-{username}"}


@pytest.fixture(autouse=True)
def require_store(chat_directory: Any) -> Iterator[None]:
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")
    from auto_ontology.dal.session import store

    store().query_write(s.metric_drafts.delete())
    yield
    store().query_write(s.metric_drafts.delete())


@pytest.fixture
def system(monkeypatch: pytest.MonkeyPatch) -> Any:
    fake, _ = wwi_system()
    fake.rows = lambda statement: [{"stock_value": 1234.5}]
    the_chat = chat(fake, FakeAsk([]))
    monkeypatch.setattr(
        drafts_router,
        "confirmer",
        lambda request: Confirmer(
            open_project=lambda: Project(fake),
            answer=the_chat.run_record,
            clock=FakeClock(),
            wait_seconds=0,
        ),
    )
    return fake


def _client(
    monkeypatch: pytest.MonkeyPatch, graph: AppGraph | None = None
) -> TestClient:
    monkeypatch.setenv(identity.KEY_ENV, KEY)
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    monkeypatch.setattr(
        identity.member_roles,
        "role",
        lambda user: "reader" if user == "reader" else "editor",
    )
    app = FastAPI(dependencies=[Depends(authz.authorize)])
    app.add_middleware(authz.IdentityMiddleware)
    if graph is not None:
        graph_binding.install(
            app, graph.service, lease_name=graph.lease_name, holder="app"
        )
    app.include_router(drafts_router.router, prefix="/api")
    app.include_router(conversations.router, prefix="/api")
    return TestClient(app)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    return _client(monkeypatch)


def _stored(conversation_id: str | None = None) -> dict[str, Any]:
    text = drafts.render(draft())
    return insert_draft(
        asker=ASKER,
        conversation_id=conversation_id,
        name=NAME,
        definition=text,
        definition_hash=drafts.digest(text),
        words=drafts.words(draft()),
        question="What is the value of the stock on hand?",
        query={"table": "sales_products", "metrics": ["stock_value"]},
    )


def _confirm(client: TestClient, row: dict[str, Any], user: str = ASKER) -> Any:
    return client.post(
        f"/api/metric-drafts/{row['id']}/confirm",
        json={"hash": row["definition_hash"]},
        headers=_as(user),
    )


def test_only_the_asker_reads_a_draft(client: TestClient, system: Any) -> None:
    row = _stored()

    mine = client.get(f"/api/metric-drafts/{row['id']}", headers=_signed(ASKER))
    theirs = client.get(f"/api/metric-drafts/{row['id']}", headers=_signed(OTHER))

    assert mine.status_code == 200
    view = mine.json()["data"]["draft"]
    assert (view["name"], view["label"], view["state"]) == (
        NAME,
        "Stock value",
        "pending_confirmation",
    )
    assert view["hash"] == row["definition_hash"]
    assert mine.json()["data"]["answer"] is None
    assert theirs.status_code == 404


def test_a_confirmation_answers_and_adds_the_answer_to_the_conversation(
    client: TestClient, system: Any
) -> None:
    conversation = create_conversation(ASKER, "stock")
    row = _stored(conversation["id"])

    response = _confirm(client, row)

    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert data["draft"]["state"] == "completed"
    assert json.loads(data["answer"]["sql_response_from_db"][0]) == [
        {"stock_value": 1234.5}
    ]
    assert data["answer"]["semantic_query"]["request"]["metrics"] == ["stock_value"]
    ran = [call[:2] for call in system.gateway_calls()]
    assert ran[-2:] == [
        ("sql", f"token-of-{ASKER}"),
        ("execute", f"token-of-{ASKER}"),
    ]
    messages = client.get(
        f"/api/conversations/{conversation['id']}", headers=_signed(ASKER)
    ).json()["messages"]
    assert [m["role"] for m in messages] == ["assistant", "assistant"]
    assert messages[0]["sql_code"] == data["answer"]["sql_code"]
    assert messages[0]["semantic_query"]["request"]["metrics"] == ["stock_value"]
    assert json.loads(messages[1]["sql_response"]) == [{"stock_value": 1234.5}]

    again = _confirm(client, row)

    assert again.status_code == 200
    assert again.json()["data"]["draft"]["state"] == "completed"
    assert (
        len(
            client.get(
                f"/api/conversations/{conversation['id']}", headers=_signed(ASKER)
            ).json()["messages"]
        )
        == 2
    ), "a repeated confirmation adds nothing"


def test_the_mirror_after_a_confirmation_is_the_app_s_write_not_the_asker_s(
    app_graph: AppGraph, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The drafted metric, what it reads and whatever else the mirror of the
    new build changes are stamped by the write's operation, as the app's
    semantic watch stamps them, so the asker's name never reaches the graph."""
    with app_graph.seed():
        fake, _ = wwi_system()
    fake.rows = lambda statement: [{"stock_value": 1234.5}]
    monkeypatch.setattr(semantic_publish, "system_project", lambda: Project(fake))
    client = _client(monkeypatch, app_graph)
    before = app_graph.service.head.generation

    response = _confirm(client, _stored())

    assert response.status_code == 200, response.text
    assert response.json()["data"]["draft"]["state"] == "completed"
    assert app_graph.service.head.generation == before + 1
    with context.reading(app_graph.service):
        [metric] = cypher.read(
            "MATCH (m:Metric) WHERE m.name = $name RETURN properties(m) AS p",
            name=NAME,
        )
        reads = cypher.read(
            "MATCH (m:Metric)-[r:READS]->() WHERE m.name = $name\n"
            "RETURN properties(r) AS p",
            name=NAME,
        )
        stamped = {row["by"] for row in cypher.read("MATCH (n) RETURN n.by AS by")} | {
            row["by"] for row in cypher.read("MATCH ()-[r]->() RETURN r.by AS by")
        }
    assert metric["p"]["origin"] == "drafted"
    assert len(reads) == 3
    for found in [metric["p"], *(row["p"] for row in reads)]:
        assert (found["src"], found["src_ref"]) == ("semantic_layer", "build 101")
        assert found["by"] == found["gen"], "stamped by the write's operation"
    assert ASKER not in stamped


def test_a_confirmation_of_another_hash_or_member_is_refused(
    client: TestClient, system: Any
) -> None:
    row = _stored()

    other_hash = client.post(
        f"/api/metric-drafts/{row['id']}/confirm",
        json={"hash": "0" * 64},
        headers=_as(ASKER),
    )
    other_member = _confirm(client, row, OTHER)
    unknown = client.post(
        f"/api/metric-drafts/{uuid.uuid4()}/confirm",
        json={"hash": row["definition_hash"]},
        headers=_as(ASKER),
    )

    assert (other_hash.status_code, other_member.status_code, unknown.status_code) == (
        409,
        404,
        404,
    )
    assert not [c for c in system.calls if c[0] == "save_file"]


def test_while_another_draft_is_added_the_confirmation_says_when_to_retry(
    client: TestClient, system: Any
) -> None:
    row = _stored()

    with lease.held(drafts.LEASE, holder="another draft"):
        response = _confirm(client, row)

    assert response.status_code == 409
    assert int(response.headers["Retry-After"]) >= 1
    assert "another drafted metric" in response.json()["detail"]


def test_a_confirmation_without_a_member_token_adds_nothing(
    client: TestClient, system: Any
) -> None:
    row = _stored()

    refused = client.post(
        f"/api/metric-drafts/{row['id']}/confirm",
        json={"hash": row["definition_hash"]},
        headers=_signed(ASKER),
    )

    assert refused.status_code == 401
    assert "no member token" in refused.json()["detail"]
    assert not [c for c in system.calls if c[0] in ("save_file", "compile")]
    read = client.get(f"/api/metric-drafts/{row['id']}", headers=_signed(ASKER))
    assert read.json()["data"]["draft"]["state"] == "pending_confirmation"


def test_a_reader_may_not_confirm(client: TestClient, system: Any) -> None:
    row = _stored()

    assert _confirm(client, row, "reader").status_code == 403


def test_the_routes_are_in_both_route_tables() -> None:
    permissions = authz.route_permissions()
    kinds = graph_binding.route_graph()

    assert permissions["GET /api/metric-drafts/{}"] == {"chat:use"}
    assert permissions["POST /api/metric-drafts/{}/confirm"] == {"chat:use"}
    assert kinds["GET /api/metric-drafts/{}"] == graph_binding.NONE
    assert kinds["POST /api/metric-drafts/{}/confirm"] == graph_binding.MANUAL

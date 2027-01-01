# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""``POST /api/agent/semantic`` through the app's identity check and route
permissions, against the fake gateway serving the wwi project: every read is
the member's, and a question without a live session reads nothing."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.agent import link
from auto_ontology.hopsworks import identity
from auto_ontology.hopsworks.semantic_project import Catalog
from auto_ontology.hopsworks.tests.semantic_fakes import FakeSemanticProject
from auto_ontology.retrieval.semantic_chat.tests.support import (
    FakeAsk,
    chat,
    wwi_system,
)
from auto_ontology.server import authz
from auto_ontology.server.agent_chat import service as agent_chat
from auto_ontology.server.agent_chat import turns
from auto_ontology.server.agent_semantic import router as semantic
from auto_ontology.server.dashboard import service

AGENT_KEY = "ab" * 32
SCIENTIST, OBSERVER = "sara", "olle"
BY_STATUS = "SELECT status, AGG(order_count) AS n FROM sales_orders GROUP BY 1"


@pytest.fixture
def system(monkeypatch: pytest.MonkeyPatch) -> FakeSemanticProject:
    fake, _ = wwi_system()
    the_chat = chat(fake, FakeAsk([]))
    monkeypatch.setattr(service, "chat", lambda: the_chat)
    return fake


@pytest.fixture
def client(system: FakeSemanticProject, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv(identity.KEY_ENV, "app-secret")
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    monkeypatch.setattr(
        identity.member_roles, "role", {SCIENTIST: "editor", OBSERVER: "reader"}.get
    )
    monkeypatch.setattr(agent_chat, "key", lambda: AGENT_KEY)
    app = FastAPI(dependencies=[Depends(authz.authorize)])
    app.add_middleware(authz.IdentityMiddleware)
    app.include_router(semantic.router, prefix="/api")
    return TestClient(app)


def _read(client: TestClient, who: str = SCIENTIST, **body: Any) -> Any:
    session = turns.keep(who, f"token-of-{who}")
    return client.post(
        "/api/agent/semantic",
        json=body,
        headers={**link.sign(who, AGENT_KEY), link.SESSION_HEADER: session},
    )


def test_a_statement_runs_as_the_member_and_says_the_metrics_it_reads(
    client: TestClient, system: FakeSemanticProject
) -> None:
    system.rows = lambda statement: [{"status": s, "n": 1} for s in ("a", "b", "c")]

    found = _read(client, read="rows", sql=BY_STATUS, limit=2)

    assert found.status_code == 200, found.text
    assert found.json() == {
        "metrics": ["sales_orders.order_count"],
        "columns": ["status", "n"],
        "rows": [{"status": "a", "n": 1}, {"status": "b", "n": 1}],
        "truncated": True,
    }
    calls = system.gateway_calls()
    assert [call[0] for call in calls] == ["catalog", "execute"]
    assert {call[1] for call in calls} == {f"token-of-{SCIENTIST}"}


def test_the_metrics_and_a_tables_fields_are_listed(client: TestClient) -> None:
    metrics = _read(client, read="metrics").json()["metrics"]
    assert "sales_orders.order_count" in {metric["name"] for metric in metrics}

    table = _read(client, read="table", table="sales_orders").json()
    assert "order_count" in {metric["name"] for metric in table["metrics"]}
    assert "status" in {field["name"] for field in table["fields"]}

    missing = _read(client, read="table", table="nothing")
    assert missing.status_code == 404
    assert "sales_orders" in missing.json()["detail"]


def test_the_tables_the_member_may_read_are_listed_those_without_metrics_too(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    count = {"name": "order_count", "kind": "metric"}
    catalog = Catalog.read(
        {
            "tables": [
                {"name": "orders", "description": "Orders.", "fields": [count]},
                {"name": "cities", "type": "DATASET", "fields": [{"name": "city_id"}]},
            ]
        }
    )
    asked = []
    served = SimpleNamespace(served=lambda token: (asked.append(token), catalog))
    monkeypatch.setattr(service, "chat", lambda: served)

    found = _read(client, read="tables")

    assert found.status_code == 200, found.text
    assert found.json() == {
        "tables": [
            {"name": "orders", "type": "dataset", "description": "Orders."},
            {"name": "cities", "type": "dataset"},
        ]
    }
    assert asked == [f"token-of-{SCIENTIST}"]
    missing = _read(client, read="table", table="nothing")
    assert missing.json()["detail"].endswith("Its tables: orders, cities")


def test_a_statement_the_layer_refuses_is_told_with_its_reason(
    client: TestClient,
) -> None:
    refused = _read(client, read="rows", sql="SELECT AGG(nothing) FROM sales_orders")

    assert refused.status_code == 502
    assert "nothing" in refused.json()["detail"]


def test_nothing_is_read_without_a_live_session_or_the_right_to_chat(
    client: TestClient, system: FakeSemanticProject
) -> None:
    signed = client.post(
        "/api/agent/semantic",
        json={"read": "metrics"},
        headers=link.sign(SCIENTIST, AGENT_KEY),
    )
    assert signed.status_code == 401
    assert _read(client, OBSERVER, read="metrics").status_code == 403
    assert system.gateway_calls() == []


def test_a_read_names_what_it_reads(client: TestClient) -> None:
    assert _read(client, read="table").status_code == 422
    assert _read(client, read="rows", sql=" ").status_code == 422

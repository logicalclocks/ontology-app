# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request identity and route permissions."""

from __future__ import annotations

import hashlib
import hmac
import time

import pytest
from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.testclient import TestClient

from auto_ontology.hopsworks import identity
from auto_ontology.server import authz

KEY = "app-secret"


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


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv(identity.KEY_ENV, KEY)
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    roles = {"owner": "admin", "scientist": "editor", "observer": "reader"}
    monkeypatch.setattr(identity.member_roles, "role", roles.get)
    monkeypatch.setattr(
        identity.member_roles,
        "profile",
        lambda u: (
            {"id": u, "name": u.title(), "email": f"{u}@x"} if u in roles else None
        ),
    )
    monkeypatch.setattr(
        authz,
        "route_permissions",
        lambda: {
            "GET /api/terms": frozenset({"catalog:read"}),
            "GET /api/terms/token": frozenset({"catalog:read"}),
            "POST /api/chat/completions": frozenset({"chat:use"}),
            "GET /api/columns/{}": frozenset({"catalog:read"}),
            "GET /api/tags": frozenset({"catalog:read"}),
        },
    )
    app = FastAPI(dependencies=[Depends(authz.authorize)])
    app.add_middleware(authz.IdentityMiddleware)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    # As create_app does: FastAPI 0.141 keeps an included router unflattened, so the
    # matched route carries "/terms", not "/api/terms".
    api = APIRouter()

    @api.get("/terms")
    def terms() -> list:
        return []

    @api.post("/chat/completions")
    def chat() -> dict:
        return {"answer": "42"}

    @api.get("/columns/{table_id}")
    def columns(table_id: str) -> dict:
        return {
            "data": [
                {
                    "name": "email",
                    "sample_values": '["a@b"]',
                    "links": [
                        {"source_sample_values": ["1"], "target_sample_values": ["2"]}
                    ],
                }
            ]
        }

    @api.get("/terms/token")
    def token(request: Request) -> dict:
        return {"token": authz.member_token(request)}

    @api.get("/tags")
    def tags() -> dict:
        return {
            "data": [
                {"id": "t1", "created_by": "owner", "modified_by": None},
                {"id": "t2", "created_by": "gone", "modified_by": "scientist"},
            ]
        }

    @api.post("/semantic-compilation/trigger")
    def unlisted() -> dict:
        return {"status": "accepted"}

    app.include_router(api, prefix="/api")
    return TestClient(app)


def test_the_readiness_probe_needs_no_caller(client: TestClient) -> None:
    assert client.get("/health").status_code == 200


def test_an_unsigned_request_is_refused(client: TestClient) -> None:
    assert client.get("/api/terms").status_code == 401


def test_a_non_member_is_forbidden(client: TestClient) -> None:
    assert client.get("/api/terms", headers=_signed("stranger")).status_code == 403


def test_a_reader_can_read_but_not_chat(client: TestClient) -> None:
    assert client.get("/api/terms", headers=_signed("observer")).status_code == 200
    response = client.post("/api/chat/completions", headers=_signed("observer"))
    assert response.status_code == 403
    assert "chat:use" in response.json()["detail"]


def test_an_editor_can_chat(client: TestClient) -> None:
    assert (
        client.post("/api/chat/completions", headers=_signed("scientist")).status_code
        == 200
    )


def test_an_unlisted_route_is_admin_only(client: TestClient) -> None:
    path = "/api/semantic-compilation/trigger"
    assert client.post(path, headers=_signed("scientist")).status_code == 403
    assert client.post(path, headers=_signed("owner")).status_code == 200


def test_readers_never_see_sample_values(client: TestClient) -> None:
    reader = client.get("/api/columns/t1", headers=_signed("observer")).json()
    editor = client.get("/api/columns/t1", headers=_signed("scientist")).json()
    assert "sample_values" not in reader["data"][0]
    assert reader["data"][0]["links"] == [{}]
    assert editor["data"][0]["sample_values"] == '["a@b"]'
    assert editor["data"][0]["links"] == [
        {"source_sample_values": ["1"], "target_sample_values": ["2"]}
    ]


def test_the_dev_caller_is_refused_once_an_identity_key_is_set(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ONTOLOGY_DEV_USER", "dev")
    assert client.get("/api/terms").status_code == 401
    monkeypatch.delenv(identity.KEY_ENV)
    assert client.get("/api/terms").status_code == 200


def test_tag_authors_are_resolved_to_project_members(client: TestClient) -> None:
    rows = client.get("/api/tags", headers=_signed("observer")).json()["data"]
    assert rows[0]["created_by_user"] == {
        "id": "owner",
        "name": "Owner",
        "email": "owner@x",
    }
    assert rows[0]["modified_by_user"] is None
    assert rows[1]["created_by_user"] is None
    assert rows[1]["modified_by_user"]["name"] == "Scientist"


def test_a_failed_member_lookup_costs_only_the_author_name(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(username: str) -> None:
        raise ConnectionError("Hopsworks unreachable")

    monkeypatch.setattr(identity.member_roles, "profile", down)
    response = client.get("/api/tags", headers=_signed("owner"))
    assert response.status_code == 200
    assert response.json()["data"][0]["created_by_user"] is None


def test_a_request_carries_the_member_token_hopsworks_sent_with_it(
    client: TestClient,
) -> None:
    path = "/api/terms/token"
    sent = {**_signed("scientist"), "X-Hopsworks-User-Token": "t-1"}
    assert client.get(path, headers=sent).json() == {"token": "t-1"}
    # The next request without one is not given it.
    missing = client.get(path, headers=_signed("scientist"))
    assert missing.status_code == 401
    assert "no member token for the semantic layer" in missing.json()["detail"]
    empty = {**_signed("scientist"), "X-Hopsworks-User-Token": ""}
    assert client.get(path, headers=empty).status_code == 401
    # A token names nobody: the signature does.
    unsigned = client.get(path, headers={"X-Hopsworks-User-Token": "t-1"})
    assert unsigned.status_code == 401


@pytest.mark.parametrize(
    ("role", "readable"), [("admin", True), ("editor", True), ("reader", False)]
)
def test_who_may_read_a_columns_values(role: str, readable: bool) -> None:
    caller = identity.Caller(username="m", role=role)

    assert authz.may_read_values(caller) is readable


def test_the_systems_owner_holds_the_cypher_permission_whatever_the_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``GET /api/me`` lists it for a Data owner and for the system's owner
    as a Data scientist, and for no other Data scientist or Observer."""
    from auto_ontology.server.users.router import me

    monkeypatch.setenv(identity.HOME_ENV, "/hopsfs/Users/meb10000")
    held = {
        (who, role): "cypher:query" in me(identity.Caller(who, role))["permissions"]
        for who, role in (
            ("meb10000", "editor"),
            ("meb10000", "reader"),
            ("anna", "admin"),
            ("sara", "editor"),
            ("olle", "reader"),
        )
    }
    assert held == {
        ("meb10000", "editor"): True,
        ("meb10000", "reader"): True,
        ("anna", "admin"): True,
        ("sara", "editor"): False,
        ("olle", "reader"): False,
    }
    # Deleting documents' files is the owner's alone: no role grants it.
    assert authz.has_permission(
        identity.Caller("meb10000", "editor"), "document:delete"
    )
    assert not authz.has_permission(identity.Caller("anna", "admin"), "document:delete")
    monkeypatch.delenv(identity.HOME_ENV)
    assert not authz.has_permission(
        identity.Caller("meb10000", "editor"), "cypher:query"
    )

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How a request reaches the graph (switch design 3.1): the route table, and
a write through a running graph service.

The write tests serve probe routes of their own from a graph service of the
test's (``app_graph``).
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any
from unittest import mock

import pytest
from fastapi import APIRouter, Depends, FastAPI, HTTPException
from fastapi.routing import APIRoute, BaseRoute
from fastapi.testclient import TestClient

from auto_ontology.server import authz, graph_binding
from auto_ontology.server.graph_binding import READ, WRITE
from auto_ontology.store import context, lease, serving
from auto_ontology.store.errors import LeaseLostError
from auto_ontology.store.testing import AppGraph

#: Why a route's kind is not the one its method suggests (GET reads, every
#: other method writes).
_RONDB = "reads or writes RonDB only"
_CHATS = "reads or writes a conversation's row in RonDB and the chat files"
_DASHBOARD = "reads or writes the tiles' rows in RonDB and their result files"
_NO_STORE = "touches no store: identity, project members, or a job start"
_COMMANDS = "reads or writes the command history in RonDB and the previews held"
_POST_READS = "a POST that only reads the graph"
_DASHBOARD_QUERY = _DASHBOARD + ", and asks the semantic layer"
_ALIAS_DECISION = (
    "checks the edit on the accepted generation, then holds the writer lease "
    "while it rewrites alias rows in Hopsworks feature groups, which the "
    "resolve job rewrites under the same lease"
)
EXCEPTIONS: dict[str, str] = {
    "GET /api/agent-chat": "whether this process runs the agent's chat server",
    "POST /api/agent-chat/turn": "the member tokens this process keeps in memory",
    "POST /api/agent/semantic": "reads the semantic layer only",
    "GET /api/analytics": "reads the chat files only",
    "GET /api/ui/messages": "the UI's catalog, read as the app started",
    "GET /api/chat/watch": "the chat runs this process holds",
    "POST /api/chat/cancel": "the chat runs this process holds",
    "GET /api/context/review": "reads the agent's feedback and traces in Hopsworks",
    "GET /api/context/tree": "reads the files of the newest project copy",
    "GET /api/context/tree/file": "reads the files of the newest project copy",
    "DELETE /api/agent/changes/{}": "the changes this process holds",
    "POST /api/agent/changes/{}/confirm": (
        "claims the change before its write, and holds it again when that fails"
    ),
    "POST /api/agent/context": "writes a guide only, and else reads",
    "POST /api/agent/operations": (
        "resolves the names in its own write and publishes it once, as "
        "POST /api/commands/apply does"
    ),
    "POST /api/chat/completions": (
        _POST_READS + "; the transcript is in the chat files"
    ),
    "GET /api/configurations/distinct-value-probing": _RONDB,
    "PUT /api/configurations/distinct-value-probing": _RONDB,
    "GET /api/configurations/entity-resolution-pii": _RONDB,
    "PUT /api/configurations/entity-resolution-pii": _RONDB,
    "GET /api/configurations/pii-detection": _RONDB,
    "PUT /api/configurations/pii-detection": _RONDB,
    "GET /api/configurations/semantic-compilation": _RONDB,
    "PUT /api/configurations/semantic-compilation": _RONDB + ", and a job start",
    "GET /api/configurations/sql-query-timeout": _RONDB,
    "PUT /api/configurations/sql-query-timeout": _RONDB,
    "GET /api/configurations/visualization": _RONDB,
    "PUT /api/configurations/visualization": _RONDB,
    "GET /api/conversations": _RONDB,
    "POST /api/conversations": _RONDB,
    "GET /api/conversations/{}": _CHATS,
    "PATCH /api/conversations/{}": _RONDB,
    "DELETE /api/conversations/{}": _CHATS,
    "POST /api/conversations/{}/messages": _CHATS,
    "GET /api/custom-prompts": _RONDB,
    "POST /api/custom-prompts": _RONDB,
    "GET /api/custom-prompts/{}": _RONDB,
    "PATCH /api/custom-prompts/{}": _RONDB,
    "DELETE /api/custom-prompts/{}": _RONDB,
    "POST /api/custom-analyses/validate": _POST_READS,
    "POST /api/custom-analyses/{}/run": _POST_READS + ", and asks the semantic layer",
    "POST /api/custom-analyses/bulk": (
        "a write of its own: its answer says whether the compile job started "
        "after the acceptance"
    ),
    "POST /api/custom-analyses/{}/certify": (
        "a write of its own: its answer says whether the compile job started "
        "after the acceptance"
    ),
    "POST /api/custom-analyses/{}/reject": (
        "a write of its own: its answer says whether the compile job started "
        "after the acceptance"
    ),
    "GET /api/metric-drafts/{}": _RONDB,
    "GET /api/commands/history": _COMMANDS,
    "DELETE /api/commands/history": _COMMANDS,
    "POST /api/commands/cancel": _COMMANDS,
    "POST /api/commands/stop": _COMMANDS + ", and the commands this process reads",
    "POST /api/commands/apply": (
        "a write of its own: the history entry follows the write's outcome, "
        "the generation it was accepted as, or the preview held again when it "
        "failed"
    ),
    "GET /api/dashboard": _DASHBOARD,
    "POST /api/dashboard/tiles": _DASHBOARD_QUERY,
    "PATCH /api/dashboard/tiles/{}": _DASHBOARD,
    "DELETE /api/dashboard/tiles/{}": _DASHBOARD,
    "POST /api/dashboard/tiles/{}/refresh": _DASHBOARD_QUERY,
    "POST /api/documents/{}/scan": (
        "reads the documents in the graph and writes an owner's request to RonDB"
    ),
    "PUT /api/documents/{}/kinds": (
        "reads the documents in the graph and writes an owner's request to RonDB"
    ),
    # Adding documents touches ontology.yaml, the project's files and the
    # jobs, never the graph.
    "GET /api/documents/entries": "ontology.yaml, the project's files, the jobs",
    "POST /api/documents/entries": "ontology.yaml and the jobs",
    "DELETE /api/documents/entries": "ontology.yaml",
    "POST /api/documents/run": "the jobs",
    "POST /api/documents/remove": (
        "ontology.yaml and the jobs; a dry run reads the graph and takes a "
        "write of its own that it discards"
    ),
    "POST /api/documents/delete": (
        "the requests in RonDB, ontology.yaml and the jobs; it reads the graph "
        "for the documents' paths, and a dry run takes a write of its own that "
        "it discards"
    ),
    "POST /api/documents/files/count": "the project's files",
    "POST /api/documents/classify": "the project's files and the fast model",
    "POST /api/documents/patterns": "the project's files and the fast model",
    "GET /api/project-files": "the project's files",
    "POST /api/metric-drafts/{}/confirm": (
        "saves and compiles in the semantic layer under its own lease, then "
        "mirrors the served build in a write of its own"
    ),
    "POST /api/model/export": _POST_READS,
    "POST /api/model/import": (
        "async: reads its body on the event loop, then writes in a worker "
        "thread, or hands a large document to the import job"
    ),
    "POST /api/question-entity-coverage": _POST_READS,
    "POST /api/search/global-search": _POST_READS,
    "POST /api/search/global-search/count": _POST_READS,
    "POST /api/sql-attributes/validate": _POST_READS,
    # Changing the sources touches ontology.yaml and the ingest job, which
    # writes the catalog; the routes ask Hopsworks what a source may select.
    "GET /api/sources/available/tables": "ontology.yaml and what Hopsworks lists",
    "GET /api/sources/available/feature-groups": (
        "ontology.yaml and what Hopsworks lists"
    ),
    "POST /api/sources": "ontology.yaml, what Hopsworks lists and the jobs",
    "PUT /api/sources": "ontology.yaml, what Hopsworks lists and the jobs",
    "DELETE /api/sources": "ontology.yaml and the jobs",
    "POST /api/sources/ingest": "the jobs",
    "POST /api/terms/{}/entities/merge": _ALIAS_DECISION,
    "POST /api/terms/{}/entities/{}/split": _ALIAS_DECISION,
    "POST /api/semantic-compilation/reset": _NO_STORE,
    "POST /api/semantic-compilation/trigger": _NO_STORE,
    "GET /api/health": "probes the stores itself, unauthenticated",
    "GET /api/health/live": _NO_STORE,
    "GET /api/me": _NO_STORE,
    "GET /api/owners": _NO_STORE,
    "GET /api/graph": (
        "reads the generation the graph service serves, and the history's head"
    ),
    "GET /api/graph/history": "reads the history and lists the graph store's root",
    "GET /api/graph/stores": (
        "pins the served generation for the owner and finds the project's copy"
    ),
    "POST /api/commands/interpret": (
        "reads what the view shows and proposes the command's operations, writing "
        "nothing"
    ),
    "POST /api/graph/query": (
        "reads the served generation or the project's copy on a reader thread, "
        "never writes"
    ),
    "POST /api/graph/restore": (
        "publishes a checkpoint under the lease, which it takes itself as a job does"
    ),
}


def _app_routes() -> dict[str, str]:
    """Every ``/api`` route of the app, as ``route_key`` names it, to its
    method."""
    from auto_ontology.server.__main__ import create_app

    found: dict[str, str] = {}
    for route_path, methods in _api_routes(create_app().routes):
        path = authz._PARAMETER.sub("{}", route_path)
        if not path.startswith("/api/"):
            continue
        for method in methods:
            found[f"{method} {path}"] = method
    return found


def _api_routes(routes: list[BaseRoute]) -> Iterator[tuple[str, set[str]]]:
    """The path, an included router's prefix applied, and the methods of
    every API route of ``routes``."""
    try:
        from fastapi.routing import iter_route_contexts
    except ImportError:
        # fastapi 0.136 has no route contexts: include_router copies a
        # router's routes into the app, prefix applied.
        for route in routes:
            if isinstance(route, APIRoute):
                yield route.path, route.methods
        return
    for route in iter_route_contexts(routes):
        if isinstance(route.original_route, APIRoute):
            yield route.path, route.methods


def test_every_api_route_is_listed_once_with_a_kind() -> None:
    routes = _app_routes()
    table = graph_binding.route_graph()
    assert sorted(set(routes) - set(table)) == []
    assert sorted(set(table) - set(routes)) == []
    assert set(table.values()) <= graph_binding.KINDS


def test_a_kind_other_than_the_methods_is_an_explained_exception() -> None:
    table = graph_binding.route_graph()
    unexplained = sorted(
        key
        for key, kind in table.items()
        if kind != (READ if key.startswith("GET ") else WRITE) and key not in EXCEPTIONS
    )
    assert unexplained == []
    stale = sorted(
        key
        for key in EXCEPTIONS
        if table.get(key) == (READ if key.startswith("GET ") else WRITE)
    )
    assert stale == []


def test_a_write_a_reader_may_reach_is_gated_on_its_edit_check() -> None:
    """A write whose route permissions a reader holds checks the edit on the
    accepted generation before it takes the lease."""
    table = graph_binding.route_graph()
    readable = {
        key
        for key, needed in authz.route_permissions().items()
        if all(permission.endswith(":read") for permission in needed)
    }
    writes = {key for key, kind in table.items() if kind == WRITE}
    assert sorted((writes & readable) - set(graph_binding.EDIT_GATES)) == []
    assert set(graph_binding.EDIT_GATES) <= writes


# ---------------------------------------------------------------------------
# Through a running graph service
# ---------------------------------------------------------------------------

_TABLE = {
    "GET /api/probe": READ,
    "GET /api/probe/async": READ,
    "POST /api/probe/{}": WRITE,
    "POST /api/probe/{}/refused": WRITE,
    "PATCH /api/probe/{}": WRITE,
}


def _names() -> list[str]:
    rows = context.graph().read("MATCH (p:Probe) RETURN p.name AS name")
    return sorted(row["name"] for row in rows)


def _create(name: str) -> None:
    context.graph().write("CREATE (:Probe {name: $name})", {"name": name})


class _Probe:
    def __init__(self, graph: AppGraph) -> None:
        self.graph = graph
        #: What each effect saw: the probe names and the served generation.
        self.effects: list[tuple[list[str], int]] = []

    def effect(self) -> None:
        self.effects.append((_names(), self.graph.service.head.generation))


def _router(probe: _Probe) -> APIRouter:
    router = APIRouter()

    @router.get("/probe")
    def read() -> list[str]:
        return _names()

    @router.get("/probe/async")
    async def read_async() -> list[str]:
        return _names()

    @router.post("/probe/{name}")
    def write(name: str) -> dict[str, bool]:
        _create(name)
        context.after_commit(probe.effect)
        return {"written": True}

    @router.post("/probe/{name}/refused")
    def refused(name: str) -> None:
        _create(name)
        context.after_commit(probe.effect)
        raise HTTPException(status_code=409, detail="refused after writing")

    @router.patch("/probe/{name}")
    def gated(name: str) -> None:
        _create(name)

    @router.get("/unlisted")
    def unlisted() -> None:
        return None

    return router


@pytest.fixture
def probe(
    app_graph: AppGraph, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[TestClient, _Probe]]:
    monkeypatch.setattr(graph_binding, "route_graph", lambda: _TABLE)
    probe = _Probe(app_graph)
    app = FastAPI(dependencies=[Depends(graph_binding.bind_graph, scope="function")])
    graph_binding.register_handlers(app)
    graph_binding.install(
        app, app_graph.service, lease_name=app_graph.lease_name, holder="app"
    )
    app.include_router(_router(probe), prefix="/api")
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, probe


def test_a_read_sees_the_served_generation_in_sync_and_async_routes(
    probe: tuple[TestClient, _Probe],
) -> None:
    client, probe_ = probe
    with probe_.graph.seed():
        _create("orders")
    assert client.get("/api/probe").json() == ["orders"]
    assert client.get("/api/probe/async").json() == ["orders"]


def test_a_write_is_published_and_its_effects_run_after_the_acceptance(
    probe: tuple[TestClient, _Probe],
) -> None:
    client, probe_ = probe
    before = probe_.graph.service.head.generation

    response = client.post("/api/probe/orders")

    assert response.status_code == 200
    assert probe_.graph.service.head.generation == before + 1
    # The effect read the accepted generation that holds the write.
    assert probe_.effects == [(["orders"], before + 1)]
    assert client.get("/api/probe").json() == ["orders"]


def test_an_http_exception_after_a_write_publishes_nothing(
    probe: tuple[TestClient, _Probe],
) -> None:
    client, probe_ = probe
    before = probe_.graph.service.head

    response = client.post("/api/probe/orders/refused")

    assert response.status_code == 409
    assert probe_.graph.service.head == before
    assert probe_.effects == []
    assert client.get("/api/probe").json() == []


@pytest.mark.parametrize(
    ("raised", "status"),
    [(LeaseLostError("lost the lease"), 503), (RuntimeError("upload failed"), 500)],
)
def test_a_publish_that_fails_answers_with_an_error_and_runs_no_effect(
    probe: tuple[TestClient, _Probe],
    raised: Exception,
    status: int,
) -> None:
    client, probe_ = probe
    before = probe_.graph.service.head

    def failing(*args: Any, **kwargs: Any) -> None:
        raise raised

    with mock.patch.object(serving, "publish", failing):
        response = client.post("/api/probe/orders")

    assert response.status_code == status
    assert probe_.graph.service.head == before
    assert probe_.effects == []
    # The write mutex and the lease were given back.
    assert client.post("/api/probe/later").status_code == 200


def test_a_write_while_a_job_holds_the_lease_is_refused_at_once_with_retry_after(
    probe: tuple[TestClient, _Probe],
) -> None:
    client, probe_ = probe
    before = probe_.graph.service.head
    with lease.held(probe_.graph.lease_name, "compile#7@job", poll_seconds=0.05):
        started = time.monotonic()
        response = client.post("/api/probe/orders")
        waited = time.monotonic() - started

    assert response.status_code == 423
    retry = int(response.headers["Retry-After"])
    assert 1 <= retry <= lease.LEASE_SECONDS
    assert response.json()["holder"] == "compile#7@job"
    assert response.json()["retry_after"] == retry
    assert waited < serving.WRITE_DEADLINE_SECONDS / 2
    assert probe_.graph.service.head == before
    # A read is never refused.
    assert client.get("/api/probe").status_code == 200


def test_an_edit_gate_refuses_before_the_write_is_entered(
    probe: tuple[TestClient, _Probe], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, probe_ = probe
    checked: list[tuple[str, bool]] = []

    def enforce(request: Any, subject: str, missing: str) -> None:
        # The gate reads the accepted generation, never a candidate.
        checked.append((subject, context.graph() is not None))
        raise HTTPException(status_code=403, detail="no")

    def entered(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the write was entered")

    monkeypatch.setitem(
        graph_binding.EDIT_GATES,
        "PATCH /api/probe/{}",
        graph_binding._path("name", "Probe {!r} not found"),
    )
    monkeypatch.setattr(graph_binding, "enforce_edit_of", enforce)
    monkeypatch.setattr(probe_.graph.service, "writing", entered)

    assert client.patch("/api/probe/orders").status_code == 403
    assert checked == [("orders", True)]


def test_an_api_route_missing_from_the_table_is_refused(
    probe: tuple[TestClient, _Probe],
) -> None:
    client, _ = probe
    response = client.get("/api/unlisted")
    assert response.status_code == 500
    assert "route_graph.json" in response.json()["detail"]


def test_the_lease_handler_names_no_expiry_it_does_not_know() -> None:
    from auto_ontology.store.errors import LeaseHeldError

    response = graph_binding.lease_held(None, LeaseHeldError("pipeline", holder="app"))  # type: ignore[arg-type]
    assert response.status_code == 423
    assert response.headers["Retry-After"] == str(graph_binding.BUSY_RETRY_SECONDS)


def test_the_readiness_check_names_the_served_generation(app_graph: AppGraph) -> None:
    from auto_ontology.server.health.checks import check_graph

    assert check_graph(app_graph.service) == {"status": "ok", "generation": "1"}
    assert check_graph(None)["status"] == "error"


def test_a_caller_the_route_permissions_refuse_never_enters_a_write(
    app_graph: AppGraph, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``authorize`` runs before the binding, as ``create_app`` orders them."""
    import hashlib
    import hmac

    from auto_ontology.hopsworks import identity

    monkeypatch.setenv(identity.KEY_ENV, "app-secret")
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    monkeypatch.setattr(identity.member_roles, "role", {"observer": "reader"}.get)
    monkeypatch.setattr(
        authz, "route_permissions", lambda: {"POST /api/probe/{}": {"catalog:edit"}}
    )
    monkeypatch.setattr(graph_binding, "route_graph", lambda: _TABLE)

    def entered(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the write was entered")

    monkeypatch.setattr(app_graph.service, "writing", entered)
    from auto_ontology.server.__main__ import create_app

    ordered = [
        Depends(authz.authorize),
        Depends(graph_binding.bind_graph, scope="function"),
    ]
    assert [d.dependency for d in create_app().router.dependencies] == [
        d.dependency for d in ordered
    ]
    app = FastAPI(dependencies=ordered)
    app.add_middleware(authz.IdentityMiddleware)
    graph_binding.install(app, app_graph.service)
    app.include_router(_router(_Probe(app_graph)), prefix="/api")
    now = str(int(time.time()))
    signature = hmac.new(
        b"app-secret", f"observer\n{now}".encode(), hashlib.sha256
    ).hexdigest()
    headers = {
        "X-Hopsworks-User": "observer",
        "X-Hopsworks-User-Time": now,
        "X-Hopsworks-User-Signature": signature,
    }
    response = TestClient(app).post("/api/probe/orders", headers=headers)
    assert response.status_code == 403

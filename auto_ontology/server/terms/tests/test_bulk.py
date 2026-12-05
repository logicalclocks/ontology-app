# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""``POST /api/terms/bulk`` and the Terms list's review fields, through the
app's identity check and route permissions: against the session's store,
and against a graph service of the test's own for what one write publishes."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.dal import documents as graph
from auto_ontology.dal.tests.builders import Ontology, built
from auto_ontology.documents.items import Citation, Extraction, TermItem
from auto_ontology.documents.model import document_id
from auto_ontology.documents.writes import DocumentInfo, build
from auto_ontology.hopsworks import identity
from auto_ontology.server import authz, graph_binding
from auto_ontology.server.entities.tests.test_router import KEY, _signed
from auto_ontology.server.terms import router as terms
from auto_ontology.store import context, history
from auto_ontology.store import lease as leases
from auto_ontology.store.testing import AppGraph

OWNER, EDITOR, READER = "owner", "editor", "reader"
PATH = "Resources/wwi_documents/wwi_glossary.md"


@pytest.fixture(autouse=True)
def require_store() -> None:
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")


def _app(monkeypatch: pytest.MonkeyPatch, app_graph: AppGraph | None = None) -> FastAPI:
    monkeypatch.setenv(identity.KEY_ENV, KEY)
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    roles = {OWNER: "admin", EDITOR: "editor", READER: "reader"}
    monkeypatch.setattr(identity.member_roles, "role", roles.get)
    dependencies = [Depends(authz.authorize)]
    if app_graph is not None:
        dependencies.append(Depends(graph_binding.bind_graph, scope="function"))
    app = FastAPI(dependencies=dependencies)
    app.add_middleware(authz.IdentityMiddleware)
    graph_binding.register_handlers(app)
    if app_graph is not None:
        graph_binding.install(
            app, app_graph.service, lease_name=app_graph.lease_name, holder="app"
        )
    app.include_router(terms.router, prefix="/api")
    return app


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    return TestClient(_app(monkeypatch))


@pytest.fixture
def ontology() -> Iterator[Ontology]:
    yield from built()


@pytest.fixture
def desk(ontology: Ontology) -> dict[str, str]:
    """The wwi order desk: ``Order`` from data, for the ``orders`` table, and
    ``Backorder`` and ``Pick wave`` from its glossary."""
    schema = ontology.schema(ontology.database(f"wwi-{ontology.prefix}"))
    order = ontology.term("Order", represents=[ontology.table(schema, "orders")])
    cited = Citation("p1", "A backorder waits for stock.")
    extraction = Extraction(
        terms=[
            TermItem("Backorder", "An order line that waits for stock.", (), cited),
            TermItem("Pick wave", "Orders picked together.", (), cited),
        ]
    )
    _write(extraction)
    made = {item["name"]: item["id"] for item in graph.list_items(kinds=["Term"])}
    return {"Order": order, **made}


def _write(extraction: Extraction) -> None:
    info = DocumentInfo(document_id(PATH), PATH, "wwi_glossary.md", ("glossary",), "v1")
    graph.write_document(build(info, extraction, graph.snapshot()), 1)


def _listed(client: TestClient, **params: Any) -> dict[str, dict[str, Any]]:
    answer = client.get("/api/terms", params=params, headers=_signed(READER))
    assert answer.status_code == 200, answer.text
    return {term["name"]: term for term in answer.json()["terms"]}


def _bulk(client: TestClient, action: str, ids: list[str], who: str = EDITOR) -> Any:
    return client.post(
        "/api/terms/bulk", json={"action": action, "ids": ids}, headers=_signed(who)
    )


def test_the_list_says_where_each_term_comes_from_and_filters_on_certified(
    client: TestClient, desk: dict[str, str]
) -> None:
    listed = _listed(client)
    assert (listed["Order"]["source"], listed["Order"]["state"]) == ("semantic", None)
    assert (listed["Backorder"]["source"], listed["Backorder"]["state"]) == (
        "document",
        "extracted",
    )

    graph.certify("Term", desk["Pick wave"], by=EDITOR)

    assert "Pick wave" in _listed(client, certified="true")
    assert "Pick wave" not in _listed(client, certified="false")
    assert {"Order", "Backorder"} <= set(_listed(client, certified="false"))
    assert _listed(client)["Pick wave"]["state"] == "certified"


def test_certify_decides_a_documents_term_and_certifies_one_from_data(
    client: TestClient, desk: dict[str, str]
) -> None:
    asked = [desk["Backorder"], "no-such-term", desk["Order"], desk["Backorder"]]

    answer = _bulk(client, "certify", asked)

    assert answer.status_code == 200, answer.text
    assert answer.json()["data"] == {
        "done": [desk["Backorder"], desk["Order"]],
        "skipped": [{"id": "no-such-term", "reason": terms.NOT_FOUND}],
    }
    listed = _listed(client, certified="true")
    assert listed["Backorder"]["state"] == "certified"
    assert listed["Order"]["certification"] == "certified"
    (backorder,) = [
        item
        for item in graph.list_items(kinds=["Term"])
        if item["id"] == desk["Backorder"]
    ]
    assert (backorder["state"], backorder["decided_by"]) == ("certified", EDITOR)
    detail = client.get(f"/api/terms/{desk['Order']}", headers=_signed(READER))
    assert detail.json()["data"]["modified_by"] == EDITOR


def test_remove_rejects_a_documents_term_for_good_and_keeps_one_from_data(
    client: TestClient, desk: dict[str, str]
) -> None:
    answer = _bulk(client, "remove", [desk["Order"], desk["Backorder"]])

    assert answer.status_code == 200, answer.text
    assert answer.json()["data"] == {
        "done": [desk["Backorder"]],
        "skipped": [{"id": desk["Order"], "reason": terms.FROM_DATA}],
    }
    listed = _listed(client)
    assert "Backorder" not in listed
    assert {"Order", "Pick wave"} <= set(listed)

    cited = Citation("p1", "A backorder waits for stock.")
    _write(
        Extraction(
            terms=[TermItem("Backorder", "An order line that waits.", (), cited)]
        )
    )
    assert "Backorder" not in _listed(client)


def test_a_reader_may_not_and_the_request_is_bounded(
    client: TestClient, desk: dict[str, str]
) -> None:
    assert _bulk(client, "certify", [desk["Order"]], who=READER).status_code == 403
    assert _bulk(client, "delete", [desk["Order"]]).status_code == 422
    assert _bulk(client, "certify", []).status_code == 422
    too_many = [f"t{n}" for n in range(terms.BULK_LIMIT + 1)]
    assert _bulk(client, "certify", too_many).status_code == 422
    assert "Order" in _listed(client, certified="false")


# ---------------------------------------------------------------------------
# One write of the app's graph service
# ---------------------------------------------------------------------------


@pytest.fixture
def served(
    app_graph: AppGraph, monkeypatch: pytest.MonkeyPatch
) -> Callable[[], TestClient]:
    app = _app(monkeypatch, app_graph)
    with app_graph.seed():
        context.graph().write(
            "UNWIND range(1, $n) AS n\n"
            "CREATE (:Term {id: 'd' + toString(n), name: 'Term ' + toString(n),"
            " source: 'document', state: 'extracted'})",
            {"n": terms.BULK_LIMIT},
        )
    return lambda: TestClient(app)


def _certified(app_graph: AppGraph) -> int:
    with app_graph.service.reading() as view:
        (row,) = view.read(
            "MATCH (t:Term {state: 'certified'}) WHERE t.name_certified"
            " RETURN count(t) AS n"
        )
    return row["n"]


def test_two_hundred_terms_are_one_publication(
    served: Callable[[], TestClient], app_graph: AppGraph
) -> None:
    before = history.head(app_graph.lineage.store).generation
    ids = [f"d{n}" for n in range(1, terms.BULK_LIMIT + 1)]

    answer = _bulk(served(), "certify", ids)

    assert answer.status_code == 200, answer.text
    assert answer.json()["data"]["done"] == ids
    assert history.head(app_graph.lineage.store).generation == before + 1
    assert _certified(app_graph) == terms.BULK_LIMIT


def test_a_jobs_lease_refuses_the_write(
    served: Callable[[], TestClient], app_graph: AppGraph
) -> None:
    head = history.head(app_graph.lineage.store)

    with leases.held(app_graph.lease_name, "documents#3@job", poll_seconds=0.05):
        refused = _bulk(served(), "certify", ["d1", "d2"])

    assert refused.status_code == 423
    assert refused.json()["holder"] == "documents#3@job"
    assert history.head(app_graph.lineage.store) == head
    assert _certified(app_graph) == 0

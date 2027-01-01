# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""``POST /api/agent/operations`` through the app's identity check, route
permissions and graph binding, on the wwi order desk's handbook."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from auto_ontology.agent import link
from auto_ontology.dal import commands as dal
from auto_ontology.dal import document_requests
from auto_ontology.dal import settings as settings_dal
from auto_ontology.hopsworks import identity
from auto_ontology.server import authz, graph_binding
from auto_ontology.server.agent_chat import service as agent_chat
from auto_ontology.server.agent_chat import turns
from auto_ontology.server.agent_operations import router as operations
from auto_ontology.documents.model import document_id
from auto_ontology.server.commands.tests import desk
from auto_ontology.server.entities.tests.test_router import KEY, _signed
from auto_ontology.store import context, cypher, history
from auto_ontology.store.testing import AppGraph
from auto_ontology.vectors import bound as bound_vectors
from auto_ontology.vectors import render

AGENT_KEY = "ab" * 32
OWNER, EDITOR, READER = "ann", "sara", "olle"


def _by_agent(who: str) -> dict[str, str]:
    """The headers of the agent's request for ``who``, whose page is live."""
    session = turns.keep(who, f"token-of-{who}")
    return {**link.sign(who, AGENT_KEY), link.SESSION_HEADER: session}


@pytest.fixture
def client(app_graph: AppGraph, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv(identity.KEY_ENV, KEY)
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    monkeypatch.setattr(
        identity.member_roles,
        "role",
        {OWNER: "admin", EDITOR: "editor", READER: "reader"}.get,
    )
    monkeypatch.setattr(agent_chat, "key", lambda: AGENT_KEY)
    app = FastAPI(
        dependencies=[
            Depends(authz.authorize),
            Depends(graph_binding.bind_graph, scope="function"),
        ]
    )
    app.add_middleware(authz.IdentityMiddleware)
    graph_binding.register_handlers(app)
    graph_binding.install(
        app, app_graph.service, lease_name=app_graph.lease_name, holder="app"
    )
    app.include_router(operations.router, prefix="/api")
    with app_graph.seed():
        desk.write()
    return TestClient(app)


def _changed(client: TestClient, who: str = EDITOR, **body: Any) -> Any:
    return client.post(
        "/api/agent/operations",
        json={"reason": "the member asked", **body},
        headers=_by_agent(who),
    )


def _generation(app_graph: AppGraph) -> int:
    return history.head(app_graph.lineage.store).generation


def _read(app_graph: AppGraph, read: Any) -> Any:
    with context.reading(app_graph.service):
        return read()


def test_the_agents_changes_are_one_generation(
    client: TestClient, app_graph: AppGraph
) -> None:
    before = _generation(app_graph)
    (backorder,) = [t for t in _read(app_graph, dal.terms) if t["name"] == "Backorder"]
    assert backorder["synonyms"], "the fixture's Backorder has other names to keep"

    written = _changed(
        client,
        OWNER,
        terms=[{"op": "add_term", "name": "Short pick", "text": "A pick with gaps."}],
        processes=[
            {"op": "add_step", "process": "Picking", "text": "Seal the box."},
            {"op": "add_rule", "process": "Picking", "text": "Seal every box."},
        ],
        synonyms=[{"term": "restorder", "add": ["back order"]}],
        acronyms=[{"name": "SKU", "description": "Stock keeping unit."}],
    )

    assert written.status_code == 200, written.text
    data = written.json()["data"]
    assert data["skipped"] == []
    assert len(data["done"]) == 5
    assert data["generation"] == before + 1 == _generation(app_graph)
    terms = {t["name"]: t for t in _read(app_graph, dal.terms)}
    assert "Short pick" in terms
    assert terms["Backorder"]["synonyms"] == [*backorder["synonyms"], "back order"]
    assert _read(app_graph, lambda: settings_dal.find_acronym("SKU")) is not None
    (picking,) = [p for p in _read(app_graph, dal.processes) if p["name"] == "Picking"]
    assert picking["steps"][-1]["text"] == "Seal the box."


def test_a_name_that_matches_nothing_changes_nothing(
    client: TestClient, app_graph: AppGraph
) -> None:
    before = _generation(app_graph)

    refused = _changed(
        client,
        OWNER,
        acronyms=[{"name": "SKU", "description": "Stock keeping unit."}],
        processes=[{"op": "add_step", "process": "Packing", "text": "Weigh it."}],
    )

    assert refused.status_code == 422, refused.text
    assert "Nothing was changed" in refused.json()["detail"]
    assert _generation(app_graph) == before
    assert _read(app_graph, lambda: settings_dal.find_acronym("SKU")) is None


def test_an_acronym_that_exists_changes_nothing(client: TestClient) -> None:
    assert _changed(
        client, OWNER, acronyms=[{"name": "SKU", "description": "x"}]
    ).is_success

    again = _changed(client, OWNER, acronyms=[{"name": "SKU", "description": "y"}])

    assert again.status_code == 422
    assert "SKU" in again.json()["detail"]


def test_a_member_who_may_not_edit_changes_nothing_through_the_agent(
    client: TestClient,
) -> None:
    body = {"acronyms": [{"name": "SKU", "description": "Stock keeping unit."}]}

    assert _changed(client, READER, **body).status_code == 403
    by_proxy = client.post(
        "/api/agent/operations",
        json={"reason": "r", **body},
        headers=_signed(READER),
    )
    assert by_proxy.status_code == 403


def test_a_call_that_asks_nothing_is_refused(client: TestClient) -> None:
    assert _changed(client).status_code == 422


def test_other_names_are_added_beside_those_of_the_term_and_taken_by_name() -> None:
    edit = operations.Synonyms(
        term="Backorder", add=["back order", "Late line"], remove=["RESTORDER"]
    )

    assert edit.applied(["restorder", "late line"]) == ["late line", "back order"]
    with pytest.raises(ValidationError):
        operations.Synonyms(term="Backorder")


def test_an_editor_adds_no_acronym_and_the_rest_of_the_call_is_not_written(
    client: TestClient, app_graph: AppGraph
) -> None:
    """An editor's role lets them read acronyms only, as on the Settings page."""
    before = _generation(app_graph)

    refused = _changed(
        client,
        terms=[{"op": "add_term", "name": "Short pick", "text": "A pick with gaps."}],
        acronyms=[{"name": "SKU", "description": "Stock keeping unit."}],
    )

    assert refused.status_code == 403, refused.text
    assert _generation(app_graph) == before
    assert "Short pick" not in {t["name"] for t in _read(app_graph, dal.terms)}


def test_two_edits_of_one_terms_other_names_are_both_kept(
    client: TestClient, app_graph: AppGraph
) -> None:
    (backorder,) = [t for t in _read(app_graph, dal.terms) if t["name"] == "Backorder"]

    written = _changed(
        client,
        synonyms=[
            {"term": "Backorder", "add": ["back order"]},
            {"term": "restorder", "add": ["late line"]},
        ],
    )

    assert written.status_code == 200, written.text
    (after,) = [t for t in _read(app_graph, dal.terms) if t["name"] == "Backorder"]
    assert after["synonyms"] == [*backorder["synonyms"], "back order", "late line"]


def test_other_names_of_a_term_the_same_call_deletes_are_skipped(
    client: TestClient,
) -> None:
    """A Term a member added, which no document states, is deleted."""
    added = _changed(
        client, terms=[{"op": "add_term", "name": "Short pick", "text": "A pick."}]
    )
    assert added.status_code == 200, added.text

    written = _changed(
        client,
        terms=[{"op": "remove_term", "name": "Short pick"}],
        synonyms=[{"term": "Short pick", "add": ["gap pick"]}],
    )

    assert written.status_code == 200, written.text
    assert written.json()["data"]["skipped"] == [
        {
            "summary": "Changed the other names of Short pick",
            "reason": "the Term is gone",
        }
    ]


def test_an_acronym_named_twice_changes_nothing(
    client: TestClient, app_graph: AppGraph
) -> None:
    before = _generation(app_graph)

    refused = _changed(
        client,
        OWNER,
        acronyms=[
            {"name": "SKU", "description": "Stock keeping unit."},
            {"name": "SKU", "description": "Shelf keeping unit."},
        ],
    )

    assert refused.status_code == 422, refused.text
    assert "named twice: SKU" in refused.json()["detail"]
    assert _generation(app_graph) == before


def test_a_synonym_change_refreshes_what_reads_the_terms_names(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A column attribute's text holds its Term's other names."""
    refreshed = []
    monkeypatch.setattr(
        bound_vectors, "refresh", lambda ids, **kw: refreshed.append((ids, kw))
    )

    _changed(client, synonyms=[{"term": "Backorder", "add": ["back order"]}])

    ((ids, options),) = refreshed
    assert len(ids[render.TERM]) == 1 and options == {"dependents": True}


def _a_policy(app_graph: AppGraph) -> None:
    with app_graph.seed():
        cypher.write("MATCH (d:Document) SET d.kinds = ['policy']")


def test_only_a_data_owner_adds_a_rule_to_a_policys_process(
    client: TestClient, app_graph: AppGraph
) -> None:
    rule = {"op": "add_rule", "process": "Picking", "text": "Seal every pallet."}
    assert _changed(client, processes=[rule]).status_code == 200
    _a_policy(app_graph)
    before = _generation(app_graph)
    other = {**rule, "text": "Weigh every pallet."}

    refused = _changed(client, processes=[other])

    assert refused.status_code == 403, refused.text
    assert "policy" in refused.json()["detail"]
    assert _generation(app_graph) == before
    waits = _changed(client, OWNER, processes=[other])
    assert waits.status_code == 200 and waits.json()["data"]["waiting"]
    assert _generation(app_graph) == before


def test_a_document_an_owner_asked_to_read_as_a_policy_is_one_already(
    client: TestClient, app_graph: AppGraph
) -> None:
    """Before the documents job reads it so, its rules are a Data owner's."""
    document_requests.set_kinds(document_id(desk.PATH), desk.PATH, ["policy"], by=OWNER)
    try:
        rule = {"op": "add_rule", "process": "Picking", "text": "Weigh it."}
        assert _changed(client, processes=[rule]).status_code == 403
    finally:
        document_requests.set_kinds(document_id(desk.PATH), desk.PATH, None, by=OWNER)

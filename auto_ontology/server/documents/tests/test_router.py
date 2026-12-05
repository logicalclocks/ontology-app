# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The review routes of what documents state, through the app's identity
check and route permissions, against the session's store."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.dal import commands
from auto_ontology.dal import documents as graph
from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store
from auto_ontology.documents.guard import Guard
from auto_ontology.documents.items import (
    Citation,
    Extraction,
    ProcessItem,
    RelationItem,
    StepItem,
    TermItem,
)
from auto_ontology.documents.model import document_id
from auto_ontology.documents.writes import DocumentInfo, build
from auto_ontology.hopsworks import identity
from auto_ontology.server import authz
from auto_ontology.server.documents import router as documents
from auto_ontology.server.entities.tests.test_router import KEY, _signed

OWNER, EDITOR, READER = "owner", "editor", "reader"
VISION_REFUSAL = documents._vision_refusal
PATH = "Resources/docs/guide.md"


@pytest.fixture(autouse=True)
def require_store() -> Iterator[None]:
    """The requests a test makes are RonDB rows, which outlive its graph:
    they go after it, so no later documents job reads them."""
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")
    yield
    store().query_write(s.document_requests.delete())


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv(identity.KEY_ENV, KEY)
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    roles = {OWNER: "admin", EDITOR: "editor", READER: "reader"}
    monkeypatch.setattr(identity.member_roles, "role", roles.get)
    monkeypatch.setattr(documents, "_store", lambda: None)
    app = FastAPI(dependencies=[Depends(authz.authorize)])
    app.add_middleware(authz.IdentityMiddleware)
    app.include_router(documents.router, prefix="/api")
    return TestClient(app)


@pytest.fixture
def stated() -> None:
    cited = Citation("p1", "A backorder is a kind of order line.")
    extraction = Extraction(
        terms=[
            TermItem("Backorder", "An order line that waits.", (), cited),
            TermItem("Order line", "One product on an order.", (), cited),
        ],
        relations=[RelationItem("IS_A", "Backorder", "Order line", cited)],
        processes=[
            ProcessItem(
                "Closing a month",
                (
                    StepItem(
                        1, "The clerk exports.", Citation("p2", "The clerk exports.")
                    ),
                ),
                Citation("p2", "The clerk exports."),
            )
        ],
    )
    info = DocumentInfo(document_id(PATH), PATH, "guide.md", ("glossary",), "h")
    graph.write_document(build(info, extraction, graph.snapshot()), 1)


def test_a_reader_lists_what_documents_state_without_quotes(client, stated) -> None:
    listed = client.get("/api/documents", headers=_signed(READER))
    assert listed.status_code == 200, listed.text
    (document,) = listed.json()["data"]
    assert (document["path"], document["items"]["extracted"]) == (PATH, 5)

    def backorder(who: str) -> dict:
        items = client.get(
            "/api/documents/items?kind=Term,IS_A&state=extracted", headers=_signed(who)
        )
        assert items.status_code == 200, items.text
        found = {(i["kind"], i["name"]): i for i in items.json()["data"]}
        assert set(found) == {
            ("Term", "Backorder"),
            ("Term", "Order line"),
            ("IS_A", "Backorder IS_A Order line"),
        }
        (citation,) = found[("Term", "Backorder")]["citations"]
        return citation

    seen = backorder(READER)
    assert (seen["document_id"], seen["path"]) == (document_id(PATH), PATH)
    assert (seen["quote"], seen["passage_id"]) == (None, None)
    quoted = backorder(EDITOR)
    assert quoted["quote"] == "A backorder is a kind of order line."
    assert quoted["passage_id"] == "p1"
    bad = client.get("/api/documents/items?state=proposed", headers=_signed(READER))
    assert bad.status_code == 422


def test_an_editor_certifies_and_rejects_and_a_reader_may_not(client, stated) -> None:
    (process,) = graph.list_items(kinds=["Process"])
    path = f"/api/documents/items/Process/{process['id']}"

    refused = client.post(f"{path}/certify", headers=_signed(READER))
    assert refused.status_code == 403

    certified = client.post(f"{path}/certify", headers=_signed(EDITOR))
    assert certified.status_code == 200, certified.text
    body = certified.json()["data"]
    assert (body["state"], body["decided_by"]) == ("certified", EDITOR)

    (relation,) = graph.list_items(kinds=["IS_A"])
    rejected = client.post(
        f"/api/documents/items/IS_A/{relation['id']}/reject", headers=_signed(OWNER)
    )
    assert rejected.json()["data"]["state"] == "rejected"

    missing = client.post(
        "/api/documents/items/Process/nope/reject", headers=_signed(OWNER)
    )
    assert missing.status_code == 404
    unknown = client.post("/api/documents/items/Table/x/reject", headers=_signed(OWNER))
    assert unknown.status_code == 422


def test_a_rejected_is_a_that_would_close_a_cycle_is_not_certified(
    client, stated
) -> None:
    (relation,) = graph.list_items(kinds=["IS_A"])
    path = f"/api/documents/items/IS_A/{relation['id']}"
    assert client.post(f"{path}/reject", headers=_signed(EDITOR)).status_code == 200
    terms = {item["name"]: item["id"] for item in graph.list_items(kinds=["Term"])}
    commands.add_link(
        commands.IS_A,
        (commands.TERM, terms["Order line"]),
        (commands.TERM, terms["Backorder"]),
        by=EDITOR,
    )

    refused = client.post(f"{path}/certify", headers=_signed(EDITOR))

    assert refused.status_code == 409, refused.text
    assert refused.json()["detail"] == "It would close a cycle of IS_A."
    (kept,) = [i for i in graph.list_items(kinds=["IS_A"]) if i["id"] == relation["id"]]
    assert kept["state"] == "rejected"


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch):
    """The wwi documents read by the documents job, the returns notice's
    page without text skipped, behind the routes' store."""
    from auto_ontology.documents.tests.world import ROOT, World

    made = World()
    made.run([{"path": ROOT, "kinds": ["guide"]}])
    store = made.store()
    monkeypatch.setattr(documents, "_store", lambda: store)
    monkeypatch.setattr(documents, "_vision_refusal", lambda: None)
    return made


def _by_name(client: TestClient) -> dict[str, dict]:
    listed = client.get("/api/documents", headers=_signed(READER))
    assert listed.status_code == 200, listed.text
    return {d["name"]: d for d in listed.json()["data"]}


def test_a_reader_lists_each_documents_pages_kinds_and_requests(client, world) -> None:
    found = _by_name(client)

    assert len(found) == 5
    notice = found["wwi_returns_notice.pdf"]
    assert (notice["kinds"], notice["status"], notice["format"]) == (
        ["guide"],
        "read",
        "pdf",
    )
    pages = [notice[f"pages{part}"] for part in ("", "_with_text", "_scanned")]
    assert pages + [notice["pages_skipped"], notice["pages_failed"]] == [2, 1, 0, 1, 0]
    assert notice["scan_requested"] is False and notice["passages"] > 0
    # A reader is not told how many were rejected.
    assert notice["items"] == {"extracted": 0, "certified": 0}
    assert found["wwi_handbook.md"]["pages"] == 0


def test_an_editor_asks_for_a_scan_which_the_next_run_does(client, world) -> None:
    from auto_ontology.documents.tests.world import NOTICE, ROOT

    notice = document_id(NOTICE)
    refused = client.post(f"/api/documents/{notice}/scan", headers=_signed(READER))
    assert refused.status_code == 403

    asked = client.post(f"/api/documents/{notice}/scan", headers=_signed(EDITOR))
    assert asked.status_code == 200, asked.text
    body = asked.json()["data"]
    assert (body["scan_requested"], body["scan_requested_by"]) == (True, EDITOR)
    assert _by_name(client)["wwi_returns_notice.pdf"]["scan_requested"] is True

    from auto_ontology.dal import document_requests

    report = world.run(
        [{"path": ROOT, "kinds": ["guide"]}], requests=document_requests.requests()
    )
    assert (report.scanned, report.scans_done) == (1, [notice])
    assert document_requests.scans_done(report.scans_done) == 1
    assert _by_name(client)["wwi_returns_notice.pdf"]["scan_requested"] is False

    done = client.post(f"/api/documents/{notice}/scan", headers=_signed(OWNER))
    assert done.status_code == 409
    assert done.json()["detail"] == (
        "wwi_returns_notice.pdf has no page without text left to scan"
    )
    missing = client.post(f"/api/documents/{'0' * 32}/scan", headers=_signed(OWNER))
    assert missing.status_code == 404


def test_a_scan_is_refused_at_once_when_no_model_reads_images(
    client, world, monkeypatch: pytest.MonkeyPatch
) -> None:
    import copy

    from auto_ontology.documents.tests.world import NOTICE
    from auto_ontology.hopsworks.config import parse
    from auto_ontology.hopsworks.tests.test_config import DOCUMENT

    external = copy.deepcopy(DOCUMENT)
    external["llm"] = {"mode": "external", "model": "a-text-model"}
    monkeypatch.setattr(documents, "_config", lambda: parse(external))
    monkeypatch.delenv("LLM_URL", raising=False)
    monkeypatch.setattr(documents, "_vision_refusal", VISION_REFUSAL)

    refused = client.post(
        f"/api/documents/{document_id(NOTICE)}/scan", headers=_signed(OWNER)
    )

    assert refused.status_code == 409
    detail = refused.json()["detail"]
    assert detail.startswith("pages without text are not scanned: llm mode is external")
    assert detail.endswith(
        "Set llm.vision_model in ontology.yaml to a model that reads images "
        "(now llm.model)."
    )
    assert _by_name(client)["wwi_returns_notice.pdf"]["scan_requested"] is False


def test_a_scan_reads_the_vision_model_ontology_yaml_names_now(
    client, world, monkeypatch: pytest.MonkeyPatch
) -> None:
    import copy

    from auto_ontology.documents.tests.world import NOTICE
    from auto_ontology.hopsworks import config
    from auto_ontology.hopsworks.tests.test_config import DOCUMENT

    def named(model: str) -> config.OntologyConfig:
        found = copy.deepcopy(DOCUMENT)
        found["llm"] = {"mode": "external", "model": "a-text-model"}
        found["llm"]["vision_model"] = model
        return config.parse(found)

    now = [named("openai/gpt-5.4")]
    monkeypatch.setattr(config, "current", lambda: now[0])
    monkeypatch.delenv("LLM_URL", raising=False)
    monkeypatch.setattr(documents, "_vision_refusal", VISION_REFUSAL)
    scan = f"/api/documents/{document_id(NOTICE)}/scan"

    first = client.post(scan, headers=_signed(OWNER)).json()["detail"]
    now[0] = named("openai/gpt-4o")
    second = client.post(scan, headers=_signed(OWNER)).json()["detail"]

    assert first.endswith("(now openai/gpt-5.4).")
    assert second.endswith("(now openai/gpt-4o).")


def test_kinds_given_back_to_the_entry_show_at_once(
    client, world, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After ``PUT kinds`` with null the document shows its entry's kinds
    at once, not the owner's kinds the last run read it as until the next
    run."""
    import copy

    from auto_ontology.dal import document_requests
    from auto_ontology.documents.tests.world import ROOT
    from auto_ontology.hopsworks.config import parse
    from auto_ontology.hopsworks.tests.test_config import DOCUMENT

    entries = [{"path": ROOT, "kinds": ["guide"]}]
    configured = copy.deepcopy(DOCUMENT)
    configured["documents"] = entries
    monkeypatch.setattr(documents, "_config", lambda: parse(configured))
    path = f"/api/documents/{document_id(f'{ROOT}/wwi_order_guide.docx')}/kinds"
    glossary = client.put(path, json={"kinds": ["glossary"]}, headers=_signed(OWNER))
    assert glossary.status_code == 200, glossary.text
    world.run(entries, requests=document_requests.requests())
    assert _by_name(client)["wwi_order_guide.docx"]["kinds"] == ["glossary"]

    back = client.put(path, json={"kinds": None}, headers=_signed(OWNER)).json()

    assert (back["data"]["kinds"], back["data"]["kinds_set_by"]) == (["guide"], None)
    assert _by_name(client)["wwi_order_guide.docx"]["kinds"] == ["guide"]


def test_an_editor_changes_a_documents_kinds_and_a_reader_may_not(
    client, world
) -> None:
    from auto_ontology.documents.tests.world import ROOT

    guide = document_id(f"{ROOT}/wwi_order_guide.docx")
    path = f"/api/documents/{guide}/kinds"
    both = {"kinds": ["guide", "glossary"]}
    assert client.put(path, json=both, headers=_signed(READER)).status_code == 403
    for wrong in ({"kinds": []}, {"kinds": ["manual"]}):
        assert client.put(path, json=wrong, headers=_signed(EDITOR)).status_code == 422

    changed = client.put(path, json=both, headers=_signed(EDITOR))
    assert changed.status_code == 200, changed.text
    body = changed.json()["data"]
    assert (body["kinds"], body["kinds_set_by"]) == (["glossary", "guide"], EDITOR)

    back = client.put(path, json={"kinds": None}, headers=_signed(OWNER)).json()
    assert (back["data"]["kinds"], back["data"]["kinds_set_by"]) == (["guide"], None)


def test_each_document_says_where_it_is_on_its_way_into_the_ontology(
    client, world, monkeypatch: pytest.MonkeyPatch
) -> None:
    import copy

    from auto_ontology.documents.extract import EXTRACTION_VERSION
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.documents.tests.world import NOTICE, ROOT
    from auto_ontology.hopsworks.config import parse
    from auto_ontology.hopsworks.tests.test_config import DOCUMENT
    from auto_ontology.jobs.documents import extract_and_write

    configured = copy.deepcopy(DOCUMENT)
    configured["documents"] = [
        {"path": ROOT, "kinds": ["guide"], "exclude": ["notices/*"]}
    ]
    monkeypatch.setattr(documents, "_config", lambda: parse(configured))

    found = _by_name(client)
    assert {d["state"] for n, d in found.items() if n != "wwi_returns_notice.pdf"} == {
        "pending"
    }
    assert found["wwi_returns_notice.pdf"]["state"] == "removing"
    assert found["wwi_handbook.md"]["extracted_at"] is None

    extract_and_write(world.last, oracle_model())
    handbook = _by_name(client)["wwi_handbook.md"]
    assert handbook["state"] == "indexed"
    assert handbook["extraction_version"] == EXTRACTION_VERSION
    assert handbook["extracted_at"] is not None

    guide = document_id(f"{ROOT}/wwi_order_guide.docx")
    other = client.put(
        f"/api/documents/{guide}/kinds",
        json={"kinds": ["other"]},
        headers=_signed(EDITOR),
    )
    assert other.status_code == 200, other.text
    assert other.json()["data"]["kinds"] == ["other"]
    mixed = client.put(
        f"/api/documents/{guide}/kinds",
        json={"kinds": ["other", "guide"]},
        headers=_signed(EDITOR),
    )
    assert mixed.status_code == 422
    assert "other stands alone" in mixed.json()["detail"]

    monkeypatch.setattr(documents, "_store", lambda: None)
    assert {d["state"] for d in _by_name(client).values()} == {None}
    assert NOTICE.endswith("wwi_returns_notice.pdf")


class _Open(Guard):
    """The guard before it looked below an entry or at an entry's
    subdirectories: what a system upgraded from then may have read."""

    def entry(self, path: str, recursive: bool = True) -> str:
        return path

    def refusal(self, path: str) -> str | None:
        return None


def _graph_only(path: str, term: str) -> None:
    cited = Citation("p1", f"{term} is a word of the wwi order desk.")
    info = DocumentInfo(
        document_id(path), path, path.rsplit("/", 1)[-1], ("glossary",), "h"
    )
    extraction = Extraction(terms=[TermItem(term, "A wwi word.", (), cited)])
    graph.write_document(build(info, extraction, graph.snapshot()), 1)


def test_a_document_the_guard_refuses_now_is_listed_nowhere_even_in_no_entry(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read before the guard looked below an entry: a wwi guide with a % in
    its name, the owner's desk notes under an entry of the owner's whole
    home, which holds the system's directory, and another member's notes,
    whose older notes only the graph holds. None is listed or answered,
    with their entries in ontology.yaml or after those are removed, when
    the owner's desk notes are in no entry and are listed as leaving, as a
    wwi guide only the graph holds is."""
    import copy

    from auto_ontology.documents.tests.world import ROOT, World
    from auto_ontology.hopsworks.config import parse
    from auto_ontology.hopsworks.tests.test_config import DOCUMENT

    hidden = f"{ROOT}/50%-wwi_order_guide.md"
    desk = "Users/meb10000/desk/wwi_desk_notes.md"
    notes = "Users/colleague/private/wwi_notes.md"
    older = "Users/colleague/private/wwi_notes_2025.md"
    gone = f"{ROOT}/wwi_order_guide_2025.md"
    entries = [
        {"path": ROOT, "kinds": ["guide"]},
        {"path": "Users/meb10000", "kinds": ["guide"]},
        {"path": "Users/colleague/private", "kinds": ["guide"]},
    ]
    world = World()
    for path in (hidden, desk, notes):
        world.files.put(path, b"# Desk\nThe wwi order desk opens at eight.\n")
    assert world.run(entries, guard=_Open(None, None)).read == 8
    _graph_only(older, "Backorder")
    _graph_only(gone, "Order line")
    store = world.store()
    fixtures = set(store.documents()) - {document_id(p) for p in (hidden, desk, notes)}
    assert len(fixtures) == 5
    monkeypatch.setattr(documents, "_store", lambda: store)
    monkeypatch.setattr(
        documents, "_guard", lambda: Guard("Users/meb10000/sales-ontology", "meb10000")
    )
    configured = copy.deepcopy(DOCUMENT)
    monkeypatch.setattr(documents, "_config", lambda: parse(configured))

    def listed() -> dict[str, str]:
        found = client.get("/api/documents", headers=_signed(OWNER))
        assert found.status_code == 200, found.text
        return {d["id"]: d["state"] for d in found.json()["data"]}

    configured["documents"] = entries
    assert listed() == {
        **dict.fromkeys(fixtures, "pending"),
        document_id(gone): "removing",
    }
    for path in (hidden, desk, notes, older):
        kinds = client.put(
            f"/api/documents/{document_id(path)}/kinds",
            json={"kinds": ["guide"]},
            headers=_signed(OWNER),
        )
        assert kinds.status_code == 404, path

    configured["documents"] = entries[:1]
    leaving = {document_id(gone): "removing", document_id(desk): "removing"}
    assert listed() == {**dict.fromkeys(fixtures, "pending"), **leaving}

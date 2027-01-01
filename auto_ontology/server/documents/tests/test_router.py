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
    RuleItem,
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


def _no_gateway(models: dict[str, str]) -> None:
    from auto_ontology.hopsworks.models import ModelConfigError

    raise ModelConfigError("the LLM gateway is not available on this cluster")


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


def test_a_statement_of_a_deleted_file_is_cited_without_a_link_to_it(
    client, stated, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.dal import document_requests

    monkeypatch.setattr(documents, "_project_id", lambda: 119)

    def link() -> str | None:
        items = client.get("/api/documents/items?kind=Term", headers=_signed(READER))
        assert items.status_code == 200, items.text
        return items.json()["data"][0]["citations"][0]["link"]

    assert link() == "/p/119/settings/fb/path/Resources/docs?file=guide.md"
    document_requests.ask_delete({document_id(PATH): PATH}, ["statements"], by=OWNER)
    assert link() is not None
    document_requests.files_deleted([document_id(PATH)])
    assert link() is None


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


def test_only_a_data_owner_decides_a_rule_of_a_policy(client) -> None:
    rule = "Refunds above 700 need a second signature."
    cited = Citation("p1", rule)
    for name, kinds in (("guide.md", ("guide",)), ("policy.md", ("policy",))):
        path = f"Resources/docs/{name}"
        info = DocumentInfo(document_id(path), path, name, kinds, "h")
        extraction = Extraction(rules=[RuleItem(rule, cited)])
        graph.write_document(build(info, extraction, graph.snapshot()), 1)

    def reject(name: str, who: str) -> int:
        (rule_item,) = graph.list_items(
            kinds=["BusinessRule"], document_id=document_id(f"Resources/docs/{name}")
        )
        rule_id = rule_item["id"]
        return client.post(
            f"/api/documents/items/BusinessRule/{rule_id}/reject",
            headers=_signed(who),
        ).status_code

    assert reject("guide.md", EDITOR) == 200
    assert reject("policy.md", EDITOR) == 403
    assert reject("policy.md", OWNER) == 200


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

    on_gateway = copy.deepcopy(DOCUMENT)
    on_gateway["llm"] = {"mode": "gateway", "model": "a-text-model"}
    monkeypatch.setattr(documents, "_config", lambda: parse(on_gateway))
    monkeypatch.setattr("auto_ontology.hopsworks.models._gateway", _no_gateway)
    monkeypatch.setattr(documents, "_vision_refusal", VISION_REFUSAL)

    refused = client.post(
        f"/api/documents/{document_id(NOTICE)}/scan", headers=_signed(OWNER)
    )

    assert refused.status_code == 409
    detail = refused.json()["detail"]
    assert detail.startswith(
        "pages without text are not scanned: the LLM gateway is not available"
    )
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
        found["llm"] = {"mode": "gateway", "model": "a-text-model"}
        found["llm"]["vision_model"] = model
        return config.parse(found)

    now = [named("openai/gpt-5.4")]
    monkeypatch.setattr(config, "current", lambda: now[0])
    monkeypatch.setattr("auto_ontology.hopsworks.models._gateway", _no_gateway)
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


def test_a_document_of_an_auto_entry_shows_what_the_app_classified_it_as(
    client, world, monkeypatch: pytest.MonkeyPatch
) -> None:
    import copy

    from auto_ontology.documents.model import EntryKinds
    from auto_ontology.documents.tests.world import ROOT
    from auto_ontology.hopsworks.config import parse
    from auto_ontology.hopsworks.tests.test_config import DOCUMENT

    configured = copy.deepcopy(DOCUMENT)
    configured["documents"] = [{"path": ROOT, "kinds": ["auto"]}]
    monkeypatch.setattr(documents, "_config", lambda: parse(configured))
    reason = "3 of 5 of its files read as glossary"
    found = {ROOT: EntryKinds(("glossary",), reason)}
    monkeypatch.setattr(documents.entry_kinds, "classified", lambda: found)

    guide = _by_name(client)["wwi_order_guide.docx"]
    assert guide["kinds"] == ["glossary"]
    assert guide["app_classification"] == {
        "state": "classified",
        "kinds": ["glossary"],
        "reason": reason,
        "classified_at": None,
    }

    path = f"/api/documents/{guide['id']}/kinds"
    auto = client.put(path, json={"kinds": ["auto"]}, headers=_signed(OWNER))
    assert auto.status_code == 422
    chosen = client.put(path, json={"kinds": ["guide"]}, headers=_signed(OWNER))
    assert (
        chosen.json()["data"]["kinds"],
        chosen.json()["data"]["app_classification"],
    ) == (
        ["guide"],
        None,
    )

    found[ROOT] = EntryKinds(None, "the fast model did not answer")
    client.put(path, json={"kinds": None}, headers=_signed(OWNER))
    back = _by_name(client)["wwi_order_guide.docx"]
    assert back["kinds"] == ["other"]
    assert back["app_classification"]["state"] == "unclassified"

    # One answer is the model's own reason, which may quote the file: shown
    # only to a member who may read the passages.
    found[ROOT] = EntryKinds(("guide",), "Steps of Wide World Importers' order desk")

    def reason(member: str) -> str | None:
        listed = client.get("/api/documents", headers=_signed(member)).json()["data"]
        (guide,) = [d for d in listed if d["name"] == "wwi_order_guide.docx"]
        return guide["app_classification"]["reason"]

    assert reason(READER) is None
    assert (
        reason(EDITOR) == reason(OWNER) == "Steps of Wide World Importers' order desk"
    )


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


def test_only_a_data_owner_makes_a_document_a_policy_or_a_policy_else(
    client, world
) -> None:
    from auto_ontology.documents.tests.world import ROOT

    guide = document_id(f"{ROOT}/wwi_order_guide.docx")
    path = f"/api/documents/{guide}/kinds"
    policy = {"kinds": ["policy"]}
    assert client.put(path, json=policy, headers=_signed(EDITOR)).status_code == 403

    assert client.put(path, json=policy, headers=_signed(OWNER)).status_code == 200
    guide_again = {"kinds": ["guide"]}
    assert (
        client.put(path, json=guide_again, headers=_signed(EDITOR)).status_code == 403
    )
    assert client.put(path, json=guide_again, headers=_signed(OWNER)).status_code == 200


def test_giving_back_kinds_that_make_a_policy_takes_a_data_owner(
    client, world, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.documents.tests.world import ROOT
    from auto_ontology.server.documents import router as documents_router

    guide = document_id(f"{ROOT}/wwi_order_guide.docx")
    path = f"/api/documents/{guide}/kinds"
    monkeypatch.setattr(documents_router, "_given_back", lambda path: ["policy"])

    back = {"kinds": None}
    assert client.put(path, json=back, headers=_signed(EDITOR)).status_code == 403
    assert client.put(path, json=back, headers=_signed(OWNER)).status_code == 200


def test_only_a_data_owner_asks_for_a_scan_of_a_policy(client, world) -> None:
    from auto_ontology.documents.tests.world import ROOT

    guide = document_id(f"{ROOT}/wwi_order_guide.docx")
    path = f"/api/documents/{guide}"
    policy = {"kinds": ["policy"]}
    assert client.put(f"{path}/kinds", json=policy, headers=_signed(OWNER)).is_success

    assert client.post(f"{path}/scan", headers=_signed(EDITOR)).status_code == 403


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


def test_a_document_whose_file_is_deleted_says_so_and_what_stays_of_it(
    client, world, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner asks for the notice's file to be deleted, its passages
    kept: it is ``deleting`` until the documents job ran, then ``deleted``
    with what stays, without a link to its file, and neither scanned nor
    read as other kinds; with nothing kept, it leaves the list."""
    import copy

    from auto_ontology.dal import document_requests
    from auto_ontology.documents.tests.world import NOTICE, ROOT
    from auto_ontology.hopsworks.config import parse
    from auto_ontology.hopsworks.tests.test_config import DOCUMENT

    entries = [{"path": ROOT, "kinds": ["guide"]}]
    configured = copy.deepcopy(DOCUMENT)
    configured["documents"] = entries
    monkeypatch.setattr(documents, "_config", lambda: parse(configured))
    notice = document_id(NOTICE)

    document_requests.ask_delete(
        {notice: NOTICE},
        ["passages"],
        by=OWNER,
        file_ids={notice: world.files.inode(NOTICE)},
    )
    asked = _by_name(client)["wwi_returns_notice.pdf"]
    assert (asked["state"], asked["delete_requested_by"]) == ("deleting", OWNER)
    assert (asked["kept"], asked["file_deleted_at"]) == (None, None)

    report = world.run(entries, requests=document_requests.requests())
    assert report.files_deleted == [notice] and NOTICE not in world.files.files
    document_requests.files_deleted(report.files_deleted)

    deleted = _by_name(client)["wwi_returns_notice.pdf"]
    assert (deleted["state"], deleted["kept"]) == ("deleted", ["passages"])
    assert deleted["file_deleted_at"] is not None and deleted["link"] is None
    assert deleted["passages"] > 0
    # Not counted as indexed, though its row still says read.
    row = world.store().documents()[notice]
    request = document_requests.requests()[notice]
    assert documents._state(row, NOTICE, None, (), None) != "deleted"
    assert documents._state(row, NOTICE, None, (), request) == "deleted"
    scan = client.post(f"/api/documents/{notice}/scan", headers=_signed(OWNER))
    kinds = client.put(
        f"/api/documents/{notice}/kinds",
        json={"kinds": ["other"]},
        headers=_signed(OWNER),
    )
    assert (scan.status_code, kinds.status_code) == (409, 409)
    assert "is deleted, or about to be" in scan.json()["detail"]

    document_requests.ask_delete({notice: NOTICE}, [], by=OWNER)
    last = world.run(entries, requests=document_requests.requests())
    assert last.removed == 1
    document_requests.forget([notice])
    assert "wwi_returns_notice.pdf" not in _by_name(client)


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


def test_the_count_is_the_indexed_documents_the_list_shows(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    import copy

    from auto_ontology.documents.tests.world import ROOT, World
    from auto_ontology.hopsworks.config import parse
    from auto_ontology.hopsworks.tests.test_config import DOCUMENT

    def counted() -> int | None:
        found = client.get("/api/documents/count", headers=_signed(READER))
        assert found.status_code == 200, found.text
        return found.json()["data"]["indexed"]

    assert counted() is None

    notes = "Users/colleague/private/wwi_notes.md"
    entries = [
        {"path": ROOT, "kinds": ["other"]},
        {"path": "Users/colleague/private", "kinds": ["other"]},
    ]
    world = World()
    world.files.put(f"{ROOT}/wwi_broken.pdf", b"not a PDF")
    world.files.put(notes, b"# Notes\nThe wwi order desk opens at eight.\n")
    world.run(entries, guard=_Open(None, None))
    _graph_only(f"{ROOT}/wwi_order_guide_2025.md", "Order line")
    store = world.store()
    monkeypatch.setattr(documents, "_store", lambda: store)
    monkeypatch.setattr(
        documents, "_guard", lambda: Guard("Users/meb10000/sales-ontology", "meb10000")
    )
    configured = copy.deepcopy(DOCUMENT)
    configured["documents"] = entries
    monkeypatch.setattr(documents, "_config", lambda: parse(configured))

    listed = client.get("/api/documents", headers=_signed(READER)).json()["data"]
    states = sorted(d["state"] for d in listed)
    assert states.count("failed") == 1 and states.count("removing") == 1
    assert notes not in {d["path"] for d in listed}
    assert counted() == states.count("indexed") == len(listed) - 2


class _Passages:
    """A passages feature group that holds none and remembers what it was
    asked for."""

    def __init__(self) -> None:
        self.asked: set[str] = set()

    def passages_by_id(self, wanted: set[str]) -> list:
        self.asked |= set(wanted)
        return []


GUIDE = "Resources/wwi/wwi_order_guide.md"
NOTES = "Users/colleague/private/wwi_notes.md"


def _guide_and_notes(
    monkeypatch: pytest.MonkeyPatch, guide: Extraction, notes: Extraction
) -> _Passages:
    """What the wwi order guide and another member's wwi notes state,
    written before the guard refused the notes' entry, behind the routes'
    configuration, guard and passages feature group."""
    import copy

    from auto_ontology.hopsworks.config import parse
    from auto_ontology.hopsworks.tests.test_config import DOCUMENT

    for path, extraction in ((GUIDE, guide), (NOTES, notes)):
        info = DocumentInfo(
            document_id(path), path, path.rsplit("/", 1)[-1], ("glossary",), "h"
        )
        graph.write_document(build(info, extraction, graph.snapshot()), 1)
    assert any(document_id(NOTES) in i["documents"] for i in graph.list_items())
    configured = copy.deepcopy(DOCUMENT)
    configured["documents"] = [
        {"path": GUIDE.rsplit("/", 1)[0], "kinds": ["glossary"]},
        {"path": NOTES.rsplit("/", 1)[0], "kinds": ["glossary"]},
    ]
    monkeypatch.setattr(documents, "_config", lambda: parse(configured))
    monkeypatch.setattr(
        documents, "_guard", lambda: Guard("Users/meb10000/sales-ontology", "meb10000")
    )
    passages = _Passages()
    monkeypatch.setattr(documents, "_store", lambda: passages)
    return passages


def _shows_no_notes(response) -> None:
    assert response.status_code == 200, response.text
    assert NOTES not in response.text and document_id(NOTES) not in response.text
    assert "wwi notes passage" not in response.text and "notes-" not in response.text


def _at(place: str, number: int) -> Citation:
    return Citation(f"{place}-p{number}", f"wwi {place} passage {number}.")


def _terms() -> tuple[Extraction, Extraction]:
    """The guide and the notes both state Backorder; only the notes state
    Credit hold and that it is a kind of backorder."""
    guide = Extraction(
        terms=[
            TermItem("Backorder", "An order line that waits.", (), _at("guide", 1)),
            TermItem("Order line", "One product on an order.", (), _at("guide", 2)),
        ],
        relations=[RelationItem("IS_A", "Backorder", "Order line", _at("guide", 1))],
    )
    notes = Extraction(
        terms=[
            TermItem("Backorder", "Waits for stock.", (), _at("notes", 7)),
            TermItem("Credit hold", "An order held for credit.", (), _at("notes", 8)),
        ],
        relations=[RelationItem("IS_A", "Credit hold", "Backorder", _at("notes", 8))],
    )
    return guide, notes


def test_the_items_a_refused_document_states_are_listed_without_it(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Documents settings page asks for every statement: Backorder is
    listed with the guide alone, the notes' own statements are not listed,
    and none of the notes' passages is read."""
    passages = _guide_and_notes(monkeypatch, *_terms())

    listed = client.get("/api/documents/items", headers=_signed(EDITOR))

    _shows_no_notes(listed)
    found = {item["name"]: item for item in listed.json()["data"]}
    assert listed.json()["count"] == len(found)
    assert "Credit hold" not in found and "Credit hold IS_A Backorder" not in found
    backorder = found["Backorder"]
    assert backorder["documents"] == [document_id(GUIDE)]
    assert [(c["path"], c["quote"]) for c in backorder["citations"]] == [
        (GUIDE, "wwi guide passage 1.")
    ]
    assert passages.asked == {"guide-p1", "guide-p2"}


def test_the_exploration_graph_draws_no_refused_document(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Exploration page's Semantic layer draws the guide, Backorder and
    Order line and the guide's IS_A, each citing the guide alone; the
    notes, Credit hold and the notes' IS_A are not drawn."""
    passages = _guide_and_notes(monkeypatch, *_terms())

    drawn = client.get("/api/documents/graph", headers=_signed(EDITOR))

    _shows_no_notes(drawn)
    found = drawn.json()["data"]
    nodes = {(n["kind"], n["name"]): n for n in found["nodes"]}
    assert set(nodes) == {
        ("Document", "wwi_order_guide.md"),
        ("Term", "Backorder"),
        ("Term", "Order line"),
    }
    names = {n["id"]: n["name"] for n in found["nodes"]}
    links = {
        (link["kind"], names[link["source"]], names[link["target"]])
        for link in found["links"]
    }
    assert links == {
        ("IS_A", "Backorder", "Order line"),
        ("CITES", "Backorder", "wwi_order_guide.md"),
        ("CITES", "Order line", "wwi_order_guide.md"),
    }
    cited = {
        (c["document_id"], c["quote"])
        for item in nodes[("Term", "Backorder")]["items"]
        for c in item["citations"]
    }
    assert cited == {(document_id(GUIDE), "wwi guide passage 1.")}
    assert passages.asked == {"guide-p1", "guide-p2"}


def test_the_processes_view_lists_no_refused_document(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guide and the notes each state a process of the order clerk and
    a business rule. The Processes view lists the guide's process, whose
    order clerk cites the guide alone, and the guide's rule; not the
    notes'."""

    def stated(place: str, process: str, step: str, rule: str) -> Extraction:
        at = _at(place, 1)
        return Extraction(
            processes=[
                ProcessItem(
                    process,
                    (StepItem(1, step, at, role="Order clerk", role_citation=at),),
                    at,
                )
            ],
            rules=[RuleItem(rule, _at(place, 2))],
        )

    passages = _guide_and_notes(
        monkeypatch,
        stated(
            "guide",
            "Taking an order",
            "The order clerk enters the order.",
            "An order over 10,000 USD waits for a credit check.",
        ),
        stated(
            "notes",
            "Holding for credit",
            "The order clerk holds the order.",
            "A held order is released within a day.",
        ),
    )

    listed = client.get("/api/documents/processes", headers=_signed(EDITOR))

    _shows_no_notes(listed)
    body = listed.json()
    (process,) = body["data"]
    assert (process["name"], process["documents"]) == (
        "Taking an order",
        [document_id(GUIDE)],
    )
    (step,) = process["steps"]
    (clerk,) = step["roles"]
    assert clerk["name"] == "Order clerk"
    assert [c["document_id"] for c in clerk["via"]["citations"]] == [document_id(GUIDE)]
    assert [(r["name"], r["documents"]) for r in body["rules"]] == [
        ("An order over 10,000 USD waits for a credit check.", [document_id(GUIDE)])
    ]
    assert passages.asked == {"guide-p1", "guide-p2"}


def test_a_decision_answers_without_a_refused_document_and_leaves_its_own(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Certifying Backorder, which the guide and the notes state, answers
    with the guide's citation alone. Credit hold and the notes' IS_A, which
    only the notes state, are not found and are left as they were."""
    passages = _guide_and_notes(monkeypatch, *_terms())
    stated = {(i["kind"], i["name"]): i for i in graph.list_items()}
    notes_only = [
        stated[("Term", "Credit hold")],
        stated[("IS_A", "Credit hold IS_A Backorder")],
    ]

    certified = client.post(
        f"/api/documents/items/Term/{stated[('Term', 'Backorder')]['id']}/certify",
        headers=_signed(EDITOR),
    )

    _shows_no_notes(certified)
    body = certified.json()["data"]
    assert (body["state"], body["documents"]) == ("certified", [document_id(GUIDE)])
    assert [c["quote"] for c in body["citations"]] == ["wwi guide passage 1."]
    assert passages.asked == {"guide-p1"}
    for item in notes_only:
        for decision in ("certify", "reject"):
            answer = client.post(
                f"/api/documents/items/{item['kind']}/{item['id']}/{decision}",
                headers=_signed(EDITOR),
            )
            assert answer.status_code == 404, (item["name"], decision)
            assert answer.json() == {"detail": "Statement not found"}
    after = {i["id"]: i["state"] for i in graph.list_items()}
    assert [after[i["id"]] for i in notes_only] == ["extracted"] * 2

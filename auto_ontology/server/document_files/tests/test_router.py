# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""Adding documents from the app, through the app's identity check and route
permissions: the project's files behind the path guard, the counts, the fast
model's kinds and patterns, and ontology.yaml's entries with the documents
job, over the wwi order desk's documents."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.documents.guard import Guard
from auto_ontology.documents.model import document_id
from auto_ontology.documents.tests.fakes import Files, dataset_files
from auto_ontology.hopsworks import identity, ontology_yaml
from auto_ontology.hopsworks.tests.system_files import (
    NEXT_RUN,
    ingest_job,
    job_api,
    system_directory,
)
from auto_ontology.server import authz
from auto_ontology.server.document_files import router as files_router
from auto_ontology.server.entities.tests.test_router import KEY, _signed

OWNER, SCIENTIST, OBSERVER = "meb10000", "scientist", "observer"
SYSTEM = "Users/meb10000/sales-ontology"
ROOT = "Resources/wwi_documents"
FIXTURES = Path(__file__).parents[3] / "documents" / "tests" / "fixtures" / "wwi"
WHEN = datetime(2026, 12, 1, tzinfo=UTC)
GUARD = Guard(SYSTEM, OWNER)


class Model:
    """The system's fast model, answering each schema as ``answers`` says;
    ``asked`` keeps the schema, the system message and the user message."""

    def __init__(self, **answers: Any) -> None:
        self.answers = answers
        self.asked: list[tuple[str, str, str]] = []

    def __call__(self, messages: list[Any], schema: Any) -> Any:
        self.asked.append(
            (schema.__name__, str(messages[0].content), str(messages[1].content))
        )
        found = self.answers.get(schema.__name__)
        return None if found is None else schema.model_validate(found)


@pytest.fixture
def files(monkeypatch: pytest.MonkeyPatch) -> Files:
    """The project's files: three wwi documents, a draft and a notice below
    them, a picture, the owner's own handbook, another member's notes and a
    file of the system's own directory."""
    found = Files()
    for name in ("wwi_glossary.pdf", "wwi_handbook.md", "wwi_order_guide.docx"):
        found.put(f"{ROOT}/{name}", (FIXTURES / name).read_bytes(), WHEN)
    found.put(f"{ROOT}/drafts/wwi_order_guide_draft.md", b"# Draft\n", WHEN)
    found.put(f"{ROOT}/notices/wwi_notice.txt", b"The desk closes at five.\n", WHEN)
    found.put(f"{ROOT}/logo.png", b"png", WHEN)
    found.put("Users/meb10000/handbooks/desk.md", b"# Desk\n", WHEN)
    found.put("Users/colleague/private/notes.md", b"# Notes\n", WHEN)
    found.put(f"{SYSTEM}/chats/1/message.md", b"an answer\n", WHEN)
    listed, _ = dataset_files(monkeypatch, found)
    monkeypatch.setattr(files_router, "_files", lambda: listed)
    return found


@pytest.fixture
def system(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return system_directory(
        tmp_path,
        monkeypatch,
        documents=[{"path": ROOT, "kinds": ["glossary", "guide"]}],
    )


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, files: Files, system: Path) -> TestClient:
    monkeypatch.setenv(identity.KEY_ENV, KEY)
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    roles = {OWNER: "admin", SCIENTIST: "editor", OBSERVER: "reader"}
    monkeypatch.setattr(identity.member_roles, "role", roles.get)
    monkeypatch.setattr(files_router, "_guard", lambda: GUARD)
    monkeypatch.setattr(files_router, "_rows", lambda: {})
    app = FastAPI(dependencies=[Depends(authz.authorize)])
    app.add_middleware(authz.IdentityMiddleware)
    app.include_router(files_router.router, prefix="/api")
    return TestClient(app)


def test_a_data_owner_browses_the_project_behind_the_guard(client) -> None:
    owner = _signed(OWNER)
    root = client.get("/api/project-files", headers=owner)
    assert root.status_code == 200, root.text
    assert [(i["path"], i["dir"]) for i in root.json()["data"]] == [
        ("Resources", True),
        ("Users", True),
    ]
    users = client.get("/api/project-files?path=Users", headers=owner).json()
    assert ([i["path"] for i in users["data"]], users["count"]) == (
        ["Users/meb10000"],
        1,
    )
    home = client.get("/api/project-files?path=Users/meb10000", headers=owner).json()
    assert [i["path"] for i in home["data"]] == ["Users/meb10000/handbooks"]
    listed = client.get(f"/api/project-files?path={ROOT}", headers=owner).json()
    assert {(i["name"], i["dir"]) for i in listed["data"]} >= {
        ("wwi_glossary.pdf", False),
        ("drafts", True),
    }

    other = client.get("/api/project-files?path=Users/colleague", headers=owner)
    assert other.status_code == 403
    assert "a member's home" in other.json()["detail"]
    assert (
        client.get("/api/project-files?path=Resources/gone", headers=owner).status_code
        == 404
    )
    for member in (SCIENTIST, OBSERVER):
        refused = client.get("/api/project-files", headers=_signed(member))
        assert refused.status_code == 403


def test_a_count_follows_recursion_patterns_and_the_cap(client, monkeypatch) -> None:
    owner = _signed(OWNER)
    every = client.post(
        "/api/documents/files/count",
        json={"path": ROOT, "exclude": ["*draft*"]},
        headers=owner,
    ).json()["data"]
    assert (every["files"], every["matched"], every["readable"]) == (6, 5, 4)
    assert every["by_extension"] == {"pdf": 1, "md": 1, "docx": 1, "txt": 1}
    assert every["passages_estimate"] >= 4
    assert "drafts/wwi_order_guide_draft.md" in every["left_out_sample"]

    flat = client.post(
        "/api/documents/files/count",
        json={"path": ROOT, "recursive": False, "include": ["*.pdf"]},
        headers=owner,
    ).json()["data"]
    assert (flat["files"], flat["matched_sample"]) == (4, ["wwi_glossary.pdf"])

    monkeypatch.setattr(files_router, "MAX_FILES", 2)
    cut = client.post(
        "/api/documents/files/count", json={"path": ROOT}, headers=owner
    ).json()["data"]
    assert (cut["files"], cut["truncated"]) == (2, True)

    home = client.post(
        "/api/documents/files/count", json={"path": "Users/meb10000"}, headers=owner
    )
    assert home.status_code == 403
    assert "holds the system's own directory" in home.json()["detail"]


def test_classify_sends_the_text_or_the_names_and_keeps_what_was_asked(
    client, monkeypatch
) -> None:
    model = Model(
        FileKinds={
            "files": [
                {
                    "path": f"{ROOT}/wwi_glossary.pdf",
                    "kind": "glossary",
                    "reason": "Terms",
                },
                {"path": f"{ROOT}/wwi_handbook.md", "kind": "both", "reason": "Both"},
                {"path": f"{ROOT}/wwi_handbook.md", "kind": "other", "reason": "Again"},
                {"path": "Resources/never_asked.md", "kind": "guide", "reason": "No"},
            ]
        }
    )
    monkeypatch.setattr(files_router, "_ask", model)
    paths = [f"{ROOT}/wwi_glossary.pdf", f"{ROOT}/wwi_handbook.md"]
    answered = client.post(
        "/api/documents/classify", json={"paths": paths}, headers=_signed(OWNER)
    )
    assert answered.status_code == 200, answered.text
    assert answered.json()["data"] == [
        {"path": paths[0], "kinds": ["glossary"], "reason": "Terms"},
        {"path": paths[1], "kinds": ["glossary", "guide"], "reason": "Both"},
    ]
    ((_, _, sent),) = model.asked
    assert "Backorder" in sent
    assert "Text:" in sent.split(f"File: {paths[1]}")[1]

    model.asked.clear()
    names = client.post(
        "/api/documents/classify",
        json={"paths": paths, "read_text": False},
        headers=_signed(OWNER),
    )
    assert names.status_code == 200
    ((_, _, sent),) = model.asked
    assert "Text:" not in sent and sent.count("(name only)") == 2

    model.answers.clear()
    silent = client.post(
        "/api/documents/classify", json={"paths": paths}, headers=_signed(OWNER)
    )
    assert silent.status_code == 409
    guarded = client.post(
        "/api/documents/classify",
        json={"paths": ["Users/colleague/private/notes.md"]},
        headers=_signed(OWNER),
    )
    assert guarded.status_code == 403
    assert len(model.asked) == 2


def test_patterns_are_made_of_words_and_names_and_counted(client, monkeypatch) -> None:
    model = Model(
        Patterns={
            "include": ["*.pdf", " *.md", "*.pdf"],
            "exclude": ["*draft*"],
            "explanation": "PDF and Markdown files, without drafts",
        }
    )
    monkeypatch.setattr(files_router, "_ask", model)
    found = client.post(
        "/api/documents/patterns",
        json={"path": ROOT, "request": "only the PDFs and Markdown, not drafts"},
        headers=_signed(OWNER),
    )
    assert found.status_code == 200, found.text
    data = found.json()["data"]
    assert (data["include"], data["exclude"]) == (["*.pdf", "*.md"], ["*draft*"])
    assert data["count"]["matched_sample"] == ["wwi_glossary.pdf", "wwi_handbook.md"]
    ((_, _, sent),) = model.asked
    assert "drafts/wwi_order_guide_draft.md" in sent
    assert "Backorder" not in sent


@pytest.mark.parametrize(
    ("include", "exclude", "problem"),
    [
        (["../*"], [], "leaves the directory"),
        (["*.pdf", "/etc/*"], [], "is absolute"),
        (["*.pdf"], [" "], "A pattern is empty"),
        (["*.pdf"], ["drafts/\x01*"], "control character"),
        ([f"{n}.pdf" for n in range(21)], [], "more than 20 patterns"),
        ([" ../*"], [], "leaves the directory"),
        (["*.pdf"], [" /wwi_*"], "is absolute"),
    ],
)
def test_a_proposal_with_a_pattern_an_entry_cannot_take_is_refused_whole(
    client, monkeypatch, include: list[str], exclude: list[str], problem: str
) -> None:
    """Dropping the sole include pattern would read every file of the
    directory, dropping an exclude pattern the files it left out."""
    model = Model(
        Patterns={"include": include, "exclude": exclude, "explanation": "Some"}
    )
    monkeypatch.setattr(files_router, "_ask", model)
    refused = client.post(
        "/api/documents/patterns",
        json={"path": ROOT, "request": "only the notices"},
        headers=_signed(OWNER),
    )
    assert refused.status_code == 409, refused.text
    assert problem in refused.json()["detail"]
    assert "Try other words" in refused.json()["detail"]


@pytest.mark.parametrize(
    ("include", "exclude", "problem"),
    [
        (["../*"], [], "leaves the directory"),
        ([], ["/wwi_*"], "is absolute"),
        ([""], [], "A pattern is empty"),
        (["*.pdf", ""], [], "A pattern is empty"),
        (["x" * 201], [], "longer than 200 characters"),
        ([], ["a\tb"], "control character"),
        (["*.pdf\n"], [], "A pattern starts or ends with a space."),
        ([" *.pdf"], [], "A pattern starts or ends with a space."),
        (["*.pdf "], [], "A pattern starts or ends with a space."),
        (["\t*.pdf"], [], "A pattern starts or ends with a space."),
        ([], ["drafts/*\t"], "A pattern starts or ends with a space."),
        ([], ["\u00a0drafts/*"], "A pattern starts or ends with a space."),
        (["*.pdf\u00a0"], [], "A pattern starts or ends with a space."),
        (["\u00a0"], [], "A pattern is empty"),
    ],
)
def test_a_pattern_an_entry_cannot_take_is_refused_by_every_route(
    client, system: Path, monkeypatch, include, exclude, problem
) -> None:
    job_api(monkeypatch, ingest_job())
    before = (system / "ontology.yaml").read_text()
    selection = {"path": ROOT, "include": include, "exclude": exclude}
    counted = client.post(
        "/api/documents/files/count", json=selection, headers=_signed(OWNER)
    )
    assert counted.status_code == 422, counted.text
    assert problem in counted.json()["detail"]
    added = client.post(
        "/api/documents/entries",
        json={"entries": [{**selection, "kinds": ["guide"]}], "run": False},
        headers=_signed(OWNER),
    )
    assert added.status_code == 422, added.text
    assert problem in added.json()["detail"]
    assert ROOT in added.json()["detail"]
    assert (system / "ontology.yaml").read_text() == before
    longest = client.post(
        "/api/documents/files/count",
        json={"path": ROOT, "include": ["*" + "x" * 199]},
        headers=_signed(OWNER),
    )
    assert longest.status_code == 200, longest.text


def test_a_pattern_is_matched_and_written_as_it_was_given(
    client, files: Files, system: Path, monkeypatch
) -> None:
    """A space inside a pattern is part of it, as the factory form keeps
    it."""
    job_api(monkeypatch, ingest_job())
    files.put(f"{ROOT}/wwi order guide.md", b"# Orders\n", WHEN)
    owner = _signed(OWNER)
    spaced = client.post(
        "/api/documents/files/count",
        json={"path": ROOT, "include": ["wwi order*"]},
        headers=owner,
    ).json()["data"]
    plain = client.post(
        "/api/documents/files/count",
        json={"path": ROOT, "include": ["wwi_order*"]},
        headers=owner,
    ).json()["data"]
    assert spaced["matched_sample"] == ["wwi order guide.md"]
    assert plain["matched_sample"] == ["wwi_order_guide.docx"]

    added = client.post(
        "/api/documents/entries",
        json={
            "entries": [
                {"path": ROOT, "kinds": ["guide"], "include": ["wwi order*"]},
            ],
            "run": False,
        },
        headers=owner,
    )
    assert added.status_code == 200, added.text
    written = yaml.safe_load((system / "ontology.yaml").read_text())
    (entry,) = [e for e in written["documents"] if e["path"] == ROOT]
    assert entry["include"] == ["wwi order*"]


def test_entries_are_written_and_the_documents_job_made_and_started(
    client, system: Path, monkeypatch
) -> None:
    api = job_api(monkeypatch, ingest_job())
    added = client.post(
        "/api/documents/entries",
        json={
            "entries": [
                {"path": f"{ROOT}/notices", "kinds": ["other"]},
                {
                    "path": ROOT,
                    "kinds": ["glossary", "guide"],
                    "recursive": False,
                    "exclude": ["*draft*"],
                },
            ]
        },
        headers=_signed(OWNER),
    )
    assert added.status_code == 200, added.text
    body = added.json()
    assert [
        (e["path"], e["kinds"], e["recursive"], e["exclude"]) for e in body["data"]
    ] == [
        (f"{ROOT}/notices", ["other"], True, []),
        (ROOT, ["glossary", "guide"], False, ["*draft*"]),
    ]
    stored = yaml.safe_load((system / "ontology.yaml").read_text())
    assert [e["path"] for e in stored["documents"]] == [f"{ROOT}/notices", ROOT]
    assert stored["documents"][1]["recursive"] is False
    assert stored["jobs"]["documents"] == "sales-ontology-documents"
    job = body["job"]
    assert (job["name"], job["created"], job["started"]) == (
        "sales-ontology-documents",
        True,
        True,
    )
    assert job["schedule"] == "0 30 2 * * ?"
    assert len(api.jobs["sales-ontology-documents"].executions) == 1

    for entries, status in [
        ([{"path": ROOT, "kinds": ["other", "guide"]}], 422),
        ([{"path": "Users/colleague/private", "kinds": ["guide"]}], 403),
    ]:
        refused = client.post(
            "/api/documents/entries", json={"entries": entries}, headers=_signed(OWNER)
        )
        assert refused.status_code == status, refused.text
    scientist = client.post(
        "/api/documents/entries",
        json={"entries": [{"path": ROOT, "kinds": ["guide"]}]},
        headers=_signed(SCIENTIST),
    )
    assert scientist.status_code == 403
    assert yaml.safe_load((system / "ontology.yaml").read_text()) == stored


def test_an_entry_meeting_another_edit_is_refused_and_one_is_removed(
    client, system: Path, monkeypatch
) -> None:
    job_api(monkeypatch, ingest_job())
    path = system / "ontology.yaml"
    before = path.read_text()
    reads: list[int] = []

    def changing(found: Path) -> str:
        reads.append(1)
        return before + f"# edit {len(reads)}\n"

    original = ontology_yaml.text
    monkeypatch.setattr(ontology_yaml, "text", changing)
    busy = client.post(
        "/api/documents/entries",
        json={"entries": [{"path": f"{ROOT}/notices", "kinds": ["other"]}]},
        headers=_signed(OWNER),
    )
    assert busy.status_code == 409
    assert path.read_text() == before
    monkeypatch.setattr(ontology_yaml, "text", original)

    gone = client.delete(f"/api/documents/entries?path={ROOT}", headers=_signed(OWNER))
    assert gone.status_code == 200, gone.text
    assert gone.json()["data"] == []
    assert "documents" in yaml.safe_load(path.read_text())
    assert yaml.safe_load(path.read_text())["documents"] == []
    missing = client.delete(
        f"/api/documents/entries?path={ROOT}", headers=_signed(OWNER)
    )
    assert missing.status_code == 404


def test_every_reader_sees_the_entries_with_what_waits_to_be_indexed(
    client, monkeypatch
) -> None:
    job_api(monkeypatch, ingest_job(), _documents_job())
    glossary = f"{ROOT}/wwi_glossary.pdf"
    handbook = f"{ROOT}/wwi_handbook.md"
    size = len((FIXTURES / "wwi_handbook.md").read_bytes())
    rows = {
        document_id(glossary): _row(
            glossary, len((FIXTURES / "wwi_glossary.pdf").read_bytes())
        ),
        document_id(handbook): _row(handbook, size - 1),
    }
    monkeypatch.setattr(files_router, "_rows", lambda: rows)
    listed = client.get("/api/documents/entries", headers=_signed(OBSERVER))
    assert listed.status_code == 200, listed.text
    (entry,) = listed.json()["data"]
    assert (entry["path"], entry["kinds"], entry["files"], entry["truncated"]) == (
        ROOT,
        ["glossary", "guide"],
        6,
        False,
    )
    assert entry["document_ids"] == sorted(rows)
    assert {(a["path"], a["change"]) for a in entry["available"]} == {
        (handbook, "changed"),
        (f"{ROOT}/wwi_order_guide.docx", "new"),
        (f"{ROOT}/drafts/wwi_order_guide_draft.md", "new"),
        (f"{ROOT}/notices/wwi_notice.txt", "new"),
    }
    job = listed.json()["job"]
    assert (job["name"], job["exists"], job["schedule"]) == (
        "sales-ontology-documents",
        True,
        "0 30 2 * * ?",
    )
    assert job["next_run"].startswith(NEXT_RUN.date().isoformat())

    run = client.post("/api/documents/run", headers=_signed(OWNER))
    assert run.status_code == 200, run.text
    assert (run.json()["job"]["created"], run.json()["job"]["started"]) == (False, True)
    assert (
        client.post("/api/documents/run", headers=_signed(OBSERVER)).status_code == 403
    )


def test_a_file_listed_in_milliseconds_waits_only_when_its_second_changed(
    client, files: Files, monkeypatch
) -> None:
    """The documents row keeps the modification time to the second, with or
    without a zone, while the dataset API lists it in milliseconds."""
    job_api(monkeypatch, ingest_job(), _documents_job())
    listed = datetime(2026, 12, 2, 14, 5, 30, 112000, tzinfo=UTC)
    kept = {
        f"{ROOT}/wwi_glossary.pdf": datetime(2026, 12, 2, 14, 5, 30, tzinfo=UTC),
        f"{ROOT}/wwi_handbook.md": datetime(2026, 12, 2, 14, 5, 30),
        f"{ROOT}/wwi_order_guide.docx": datetime(2026, 12, 2, 14, 5, 29),
    }
    rows = {}
    for path, modified in kept.items():
        data = files.files[path][0]
        files.put(path, data, listed)
        rows[document_id(path)] = _row(path, len(data), modified)
    monkeypatch.setattr(files_router, "_rows", lambda: rows)
    listing = client.get("/api/documents/entries", headers=_signed(OBSERVER))
    assert listing.status_code == 200, listing.text
    (entry,) = listing.json()["data"]
    assert {(a["path"], a["change"]) for a in entry["available"]} == {
        (f"{ROOT}/wwi_order_guide.docx", "changed"),
        (f"{ROOT}/drafts/wwi_order_guide_draft.md", "new"),
        (f"{ROOT}/notices/wwi_notice.txt", "new"),
    }


def _documents_job(**settings: Any) -> Any:
    """The documents job the app makes of the ingest job, scheduled, with
    ``settings`` changed."""
    from auto_ontology.hopsworks.tests.system_files import FakeJob

    made = ingest_job().config
    job = FakeJob(
        "sales-ontology-documents",
        {
            **made,
            "appPath": made["appPath"].replace("ingest.py", "documents.py"),
            **settings,
        },
    )
    job.schedule("0 30 2 * * ?")
    return job


def test_a_job_under_the_documents_jobs_name_that_is_not_the_systems_is_never_run(
    client, system: Path, monkeypatch
) -> None:
    foreign = _documents_job(appPath="/Projects/sales/Resources/wwi/report.py")
    api = job_api(monkeypatch, ingest_job(), foreign)
    before = (system / "ontology.yaml").read_text()
    owner = _signed(OWNER)

    run = client.post("/api/documents/run", headers=owner)
    assert run.status_code == 409, run.text
    assert "/Projects/sales/Resources/wwi/report.py" in run.json()["detail"]
    added = client.post(
        "/api/documents/entries",
        json={"entries": [{"path": f"{ROOT}/notices", "kinds": ["other"]}]},
        headers=owner,
    )
    assert added.status_code == 409, added.text
    listed = client.get("/api/documents/entries", headers=owner)
    assert listed.status_code == 200, listed.text
    job = listed.json()["job"]
    assert "not this system's documents job" in job["error"]
    assert (job["schedule"], job["next_run"]) == (None, None)
    assert foreign.executions == []
    assert api.created == []
    assert (system / "ontology.yaml").read_text() == before

    other_config = _documents_job(
        defaultArgs="--config Users/colleague/other-ontology/ontology.yaml"
    )
    job_api(monkeypatch, ingest_job(), other_config)
    assert client.post("/api/documents/run", headers=owner).status_code == 409
    assert other_config.executions == []

    # The launcher takes the last of two, a check of the first would pass.
    mine = ingest_job().config["defaultArgs"]
    other = "Users/colleague/other-ontology/ontology.yaml"
    recorded = (system / "system.yaml").read_text()
    for args in (
        f"{mine} --config {other}",
        f"{mine} --config={other}",
        f"{mine} {mine}",
        "--config",
    ):
        twice = _documents_job(defaultArgs=args)
        api = job_api(monkeypatch, ingest_job(), twice)
        for answer in (
            client.post("/api/documents/run", headers=owner),
            client.post(
                "/api/documents/entries",
                json={"entries": [{"path": f"{ROOT}/notices", "kinds": ["other"]}]},
                headers=owner,
            ),
        ):
            assert answer.status_code == 409, (args, answer.text)
        assert (twice.executions, twice.job_schedule.cron_expression) == (
            [],
            "0 30 2 * * ?",
        )
        assert api.created == []
        assert (system / "ontology.yaml").read_text() == before
        assert (system / "system.yaml").read_text() == recorded

    ours = _documents_job(
        defaultArgs="--scan-pages 50 --config="
        + (ingest_job().config["defaultArgs"].split()[-1])
    )
    job_api(monkeypatch, ingest_job(), ours)
    started = client.post("/api/documents/run", headers=owner)
    assert started.status_code == 200, started.text
    assert started.json()["job"]["started"] is True
    assert len(ours.executions) == 1
    written = yaml.safe_load((system / "ontology.yaml").read_text())
    assert written["jobs"]["documents"] == "sales-ontology-documents"


def test_the_picker_counts_what_it_shows_when_hidden_items_span_pages(
    client, files: Files, monkeypatch
) -> None:
    for name in ("aaron", "beata", "zoe", "zygmunt"):
        files.put(f"Users/{name}/notes.md", b"# Notes\n", WHEN)
    files.put(f"{SYSTEM}/wwi_documents/wwi_handbook.md", b"# Desk\n", WHEN)
    files.put("Users/meb10000/zz_orders.md", b"# Orders\n", WHEN)
    monkeypatch.setattr(files_router, "PAGE", 2)
    owner = _signed(OWNER)

    for limit in (1, 2, 10):
        users = client.get(
            "/api/project-files",
            params={"path": "Users", "limit": limit},
            headers=owner,
        ).json()
        assert (
            [i["path"] for i in users["data"]],
            users["count"],
            users["has_more"],
        ) == (["Users/meb10000"], 1, False), limit
    later = client.get(
        "/api/project-files", params={"path": "Users", "offset": 1}, headers=owner
    ).json()
    assert (later["data"], later["count"], later["has_more"]) == ([], 1, False)

    # The home lists handbooks, the system directory (hidden) and zz_orders.md.
    first = client.get(
        "/api/project-files",
        params={"path": "Users/meb10000", "limit": 1},
        headers=owner,
    ).json()
    assert (
        [i["path"] for i in first["data"]],
        first["count"],
        first["has_more"],
    ) == (["Users/meb10000/handbooks"], 2, True)
    every = client.get(
        "/api/project-files",
        params={"path": "Users/meb10000", "limit": 2},
        headers=owner,
    ).json()
    assert (
        [i["path"] for i in every["data"]],
        every["count"],
        every["has_more"],
    ) == (["Users/meb10000/handbooks", "Users/meb10000/zz_orders.md"], 2, False)
    second = client.get(
        "/api/project-files",
        params={"path": "Users/meb10000", "offset": 1, "limit": 5},
        headers=owner,
    ).json()
    assert ([i["path"] for i in second["data"]], second["count"]) == (
        ["Users/meb10000/zz_orders.md"],
        2,
    )
    documents = client.get(
        "/api/project-files",
        params={"path": f"{SYSTEM}/wwi_documents"},
        headers=owner,
    ).json()
    assert [i["name"] for i in documents["data"]] == ["wwi_handbook.md"]


def test_the_picker_claims_no_count_past_the_pages_it_read(
    client, files: Files, monkeypatch
) -> None:
    """A wwi directory whose first page holds ordinary files and whose
    second a name the guard hides: the first answer stops reading before
    it sees the hidden one, so it cannot know how many are shown."""
    picker = "Resources/wwi_picker"
    for name in ("a_orders.md", "b_orders.md", "c_orders.md", "zz%-draft.md"):
        files.put(f"{picker}/{name}", b"# Orders\n", WHEN)
    monkeypatch.setattr(files_router, "PAGE", 2)
    owner = _signed(OWNER)

    def page(offset: int, limit: int) -> tuple[list[str], int | None, bool]:
        found = client.get(
            "/api/project-files",
            params={"path": picker, "offset": offset, "limit": limit},
            headers=owner,
        ).json()
        return [i["name"] for i in found["data"]], found["count"], found["has_more"]

    assert page(0, 1) == (["a_orders.md"], None, True)
    assert page(0, 3) == (["a_orders.md", "b_orders.md", "c_orders.md"], 3, False)
    assert page(2, 1) == (["c_orders.md"], 3, False)


def test_the_systems_own_documents_directory_is_an_entry_like_any_other(
    client, files: Files, system: Path, monkeypatch
) -> None:
    """The wwi documents kept in the system directory, so that deleting the
    system deletes them, are listed and indexed; its data is not."""
    job_api(monkeypatch, ingest_job(), _documents_job())
    owned = f"{SYSTEM}/wwi_documents"
    files.put(f"{owned}/wwi_handbook.md", b"# Desk\n", WHEN)
    added = client.post(
        "/api/documents/entries",
        json={"entries": [{"path": owned, "kinds": ["guide"]}], "run": False},
        headers=_signed(OWNER),
    )
    assert added.status_code == 200, added.text
    for refused in (f"{SYSTEM}/chats", SYSTEM):
        answer = client.post(
            "/api/documents/entries",
            json={"entries": [{"path": refused, "kinds": ["guide"]}], "run": False},
            headers=_signed(OWNER),
        )
        assert answer.status_code == 403, answer.text
    listed = client.get("/api/documents/entries", headers=_signed(OBSERVER)).json()
    entry = next(e for e in listed["data"] if e["path"] == owned)
    assert entry["error"] is None
    assert [a["path"] for a in entry["available"]] == [f"{owned}/wwi_handbook.md"]


def test_a_child_the_guard_refuses_is_left_out_of_counts_patterns_and_entries(
    client, files: Files, monkeypatch
) -> None:
    """The picker hides a name with a % and a directory with a :; choosing
    the wwi directory that holds them counts, samples, offers and sends
    the model neither, and a direct choice of the file is refused."""
    job_api(monkeypatch, ingest_job(), _documents_job())
    hidden = f"{ROOT}/50%-complete.md"
    folder = f"{ROOT}/desk:archive"
    files.put(hidden, b"# Desk\n", WHEN)
    files.put(f"{folder}/wwi_orders.md", b"# Orders\n", WHEN)
    owner = _signed(OWNER)

    def named(paths: list[str]) -> bool:
        return any("50%" in path or "desk:archive" in path for path in paths)

    shown = client.get("/api/project-files", params={"path": ROOT}, headers=owner)
    assert not named([item["path"] for item in shown.json()["data"]])
    counted = client.post(
        "/api/documents/files/count", json={"path": ROOT}, headers=owner
    ).json()["data"]
    assert (counted["files"], counted["readable"]) == (6, 5)
    assert not named(counted["matched_sample"] + counted["left_out_sample"])
    model = Model(
        Patterns={"include": ["*.md"], "exclude": [], "explanation": "Markdown"}
    )
    monkeypatch.setattr(files_router, "_ask", model)
    proposed = client.post(
        "/api/documents/patterns",
        json={"path": ROOT, "request": "only the Markdown"},
        headers=owner,
    ).json()["data"]
    ((_, _, sent),) = model.asked
    assert not named([sent, *proposed["count"]["matched_sample"]])
    (entry,) = client.get("/api/documents/entries", headers=owner).json()["data"]
    assert entry["files"] == 6
    assert not named([available["path"] for available in entry["available"]])

    for path in (hidden, folder):
        direct = client.post(
            "/api/documents/files/count", json={"path": path}, headers=owner
        )
        assert direct.status_code == 403, direct.text


def test_a_stored_document_the_guard_refuses_now_is_not_on_its_entry(
    client, files: Files, system: Path, monkeypatch
) -> None:
    """Indexed before the guard looked below an entry: a wwi file with a %
    in its name under the allowed wwi directory, and another member's notes
    under an entry a hand-written ontology.yaml still names. The first
    entry shows its other documents; the refused one, its error and none."""
    from auto_ontology.hopsworks import config

    job_api(monkeypatch, ingest_job(), _documents_job())
    hidden = f"{ROOT}/50%-complete.md"
    notes = "Users/colleague/private/notes.md"
    glossary = f"{ROOT}/wwi_glossary.pdf"
    files.put(hidden, b"# Desk\n", WHEN)
    rows = {document_id(path): _row(path, 7) for path in (hidden, notes, glossary)}
    monkeypatch.setattr(files_router, "_rows", lambda: rows)
    document = yaml.safe_load((system / "ontology.yaml").read_text())
    document["documents"].append(
        {"path": "Users/colleague/private", "kinds": ["guide"]}
    )
    (system / "ontology.yaml").write_text(yaml.safe_dump(document, sort_keys=False))
    monkeypatch.setattr(config, "_current", None)

    listed = client.get("/api/documents/entries", headers=_signed(OBSERVER))

    assert listed.status_code == 200, listed.text
    allowed, refused = listed.json()["data"]
    assert (allowed["path"], allowed["error"]) == (ROOT, None)
    assert allowed["document_ids"] == [document_id(glossary)]
    assert refused["path"] == "Users/colleague/private"
    assert "in a member's home" in refused["error"]
    assert (refused["document_ids"], refused["available"]) == ([], [])


def _row(path: str, size: int, modified: datetime = WHEN) -> Any:
    return SimpleNamespace(
        document_id=document_id(path),
        path=path,
        size_bytes=size,
        modified_at=modified,
        status="read",
    )

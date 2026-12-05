# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The documents job over the wwi example documents, with the feature store,
the files, the embedding model and the vision model faked."""

from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime

import pytest

from auto_ontology.documents.guard import Guard
from auto_ontology.documents.model import SCAN, document_id
from auto_ontology.documents.scan import FAILED, SCANNED, SKIPPED, Reading
from auto_ontology.documents.sources import DOWNLOAD_CHUNK
from auto_ontology.documents.store import DocumentStore
from auto_ontology.documents.tests.fakes import ApiError, dataset_files, embedding
from auto_ontology.documents.tests.world import (
    ENTRIES,
    NOTICE,
    POLICY,
    ROOT,
    Vision,
    World,
)


@pytest.fixture
def world() -> World:
    return World()


def test_the_first_run_reads_splits_scans_and_embeds_every_document(world) -> None:
    report = world.run(ENTRIES)
    assert (report.documents, report.read, report.unchanged, report.failed) == (
        5,
        5,
        0,
        0,
    )
    store = world.store()
    rows = store.documents()
    assert {row.path for row in rows.values()} == set(world.files.files)
    notice = rows[document_id(NOTICE)]
    assert (notice.kinds, notice.pages, notice.pages_without_text) == ("guide", 2, 1)
    assert (notice.pages_scanned, notice.status) == (1, "read")
    assert rows[document_id(f"{ROOT}/wwi_handbook.md")].kinds == "glossary,guide"

    (record,) = store.pages(document_id(NOTICE))
    assert (record.page, record.state, record.model) == (2, SCANNED, "openai/gpt-5.4")
    scanned = [p for p in store.passages(document_id(NOTICE)) if p.origin == SCAN]
    assert [(p.page, p.text) for p in scanned] == [(2, POLICY)]

    total = sum(row.passages for row in rows.values())
    assert report.passages_written == report.passages_embedded == total
    assert (report.scanned, report.pages_scanned, report.scan_budget_left) == (
        1,
        1,
        199,
    )
    assert report.passages_waited == 0.0
    guide = store.passages(document_id(f"{ROOT}/wwi_order_guide.docx"))
    target = next(p for p in guide if "credit note" in p.text)
    hits = store.find_neighbors(embedding(f"{target.heading}\n\n{target.text}"), k=3)
    assert hits[0].passage.passage_id == target.passage_id
    assert (hits[0].passage.heading, hits[0].passage.page) == (target.heading, 0)
    assert sorted(report.changed) == sorted(rows)


def test_a_second_run_over_unchanged_files_reads_and_sends_nothing(world) -> None:
    world.run(ENTRIES)
    report = world.run(ENTRIES)
    assert (report.read, report.unchanged, report.passages_written) == (0, 5, 0)
    assert world.files.reads == []
    assert world.embedder.texts == []
    assert world.vision.sent == 1
    assert report.pages_scanned == 1


def test_files_listed_in_milliseconds_are_neither_read_nor_rewritten_again(
    world, monkeypatch
) -> None:
    """The online table keeps a modification time to the second."""
    listed = datetime(2026, 12, 2, 14, 5, 30, 112000, tzinfo=UTC)
    for path, (data, _) in list(world.files.files.items()):
        world.files.put(path, data, listed)
    world.run(ENTRIES)
    written: list = []
    write = DocumentStore.write_documents

    def recording(store: DocumentStore, rows: list) -> None:
        written.extend(rows)
        write(store, rows)

    monkeypatch.setattr(DocumentStore, "write_documents", recording)
    report = world.run(ENTRIES)
    assert (report.read, report.unchanged) == (0, 5)
    assert world.files.reads == []
    assert written == []


def test_a_changed_file_keeps_the_vectors_of_its_unchanged_passages(world) -> None:
    world.run(ENTRIES)
    path = f"{ROOT}/wwi_handbook.md"
    store = world.store()
    before = {p.passage_id: p for p in store.passages(document_id(path))}
    text = world.files.files[path][0].decode()
    changed = text.replace("One row per customer.", "One row per customer account.")
    world.files.put(path, changed.encode(), datetime(2026, 12, 2, tzinfo=UTC))

    report = world.run(ENTRIES)
    assert (report.read, report.unchanged) == (1, 4)
    assert report.passages_embedded == 1
    assert world.embedder.texts[0].endswith(
        "| `account_opened` | The day the customer's account was opened. |"
    )
    after = {p.passage_id: p for p in store.passages(document_id(path))}
    assert set(after) == set(before)


def test_a_removed_file_loses_its_passages_ledger_and_row(world) -> None:
    world.run(ENTRIES)
    del world.files.files[NOTICE]
    report = world.run(ENTRIES)
    assert report.removed == 1
    store = world.store()
    assert document_id(NOTICE) not in store.documents()
    assert store.passages(document_id(NOTICE)) == []
    assert store.pages(document_id(NOTICE)) == []
    assert report.passages_deleted == 2


def test_an_entry_that_cannot_be_listed_keeps_its_documents(world) -> None:
    world.run(ENTRIES)
    world.files.unlistable.add(f"{ROOT}/notices")
    report = world.run(ENTRIES)
    assert report.removed == 0
    assert document_id(NOTICE) in world.store().documents()
    assert report.failures == [
        {
            "path": f"{ROOT}/notices",
            "error": f"not listed: listing {ROOT}/notices failed",
        }
    ]


SYSTEM = "Users/meb10000/sales-ontology"
NOTES = "Users/colleague/private/wwi_notes.md"
CHAT = f"{SYSTEM}/chats/1/wwi_answer.md"
OWN = f"{SYSTEM}/wwi_documents/wwi_desk.md"


def test_an_entry_the_path_guard_refuses_is_a_failure_and_none_of_its_files_is_read(
    world,
) -> None:
    """A hand-written or older ontology.yaml cannot have another member's
    home, the system's chats or a full path read; the other entries are
    read, and the refused entry's documents are kept as an unlisted
    entry's are."""
    for path in (NOTES, CHAT, OWN):
        world.files.put(path, b"# Desk\nThe wwi order desk opens at eight.\n")
    refused = [
        {"path": "Users/colleague/private", "kinds": ["guide"]},
        {"path": f"{SYSTEM}/chats", "kinds": ["guide"]},
        {"path": f"Projects/sales/{ROOT}", "kinds": ["guide"]},
        {"path": "Users/meb10000", "kinds": ["guide"]},
    ]
    entries = [*ENTRIES, {"path": f"{SYSTEM}/wwi_documents", "kinds": ["guide"]}]
    lenient = Guard(SYSTEM, "colleague")
    world.run([*entries, refused[0]], guard=lenient)
    assert document_id(NOTES) in world.store().documents()

    # Listing one would fail it as not listed instead of refused.
    world.files.unlistable.update(entry["path"] for entry in refused)
    report = world.run([*entries, *refused], guard=Guard(SYSTEM, "meb10000"))

    assert [(f["path"], f["error"].split(":")[0]) for f in report.failures] == [
        (entry["path"], "refused") for entry in refused
    ]
    assert not {NOTES, CHAT} & set(world.files.reads)
    assert OWN in world.files.reads
    documents = world.store().documents()
    assert document_id(NOTES) in documents
    assert document_id(CHAT) not in documents
    assert document_id(NOTICE) in documents
    assert report.removed == 0


class _Lenient(Guard):
    """The guard before it looked below an entry: every child is read."""

    def refusal(self, path: str) -> str | None:
        return None


def test_a_child_the_guard_refuses_is_skipped_however_it_is_reached(
    world, monkeypatch
) -> None:
    """The picker hides a name with a % and a directory with a :, so the
    wwi directory that holds them reads neither, and lists nothing below
    the directory; one read before loses its documents. Named on its own,
    the file is a refused entry."""
    hidden = f"{ROOT}/50%-complete.md"
    folder = f"{ROOT}/desk:archive"
    archived = f"{folder}/wwi_orders.md"
    world.files.put(hidden, b"# Desk\nThe wwi order desk opens at eight.\n")
    world.files.put(archived, b"# Orders\nThe wwi order desk closes at five.\n")
    listed, api = dataset_files(monkeypatch, world.files)
    assert world.run(ENTRIES, files=listed, guard=_Lenient(None, None)).read == 7
    api.pages.clear()

    report = world.run(ENTRIES, files=listed)

    assert sorted(skipped["path"] for skipped in report.skipped) == [hidden, folder]
    assert all("not a path in the project" in s["reason"] for s in report.skipped)
    assert (report.documents, report.failures, report.removed) == (5, [], 2)
    assert world.files.reads == []
    assert folder not in {path for path, _ in api.pages}
    documents = world.store().documents()
    assert not {document_id(hidden), document_id(archived)} & set(documents)

    direct = world.run([{"path": hidden, "kinds": ["guide"]}], files=listed)
    assert [(f["path"], f["error"].split(":")[0]) for f in direct.failures] == [
        (hidden, "refused")
    ]
    assert direct.skipped == [] and world.files.reads == []


def test_a_stored_document_the_guard_refuses_now_is_never_read_for_extraction(
    world,
) -> None:
    """Upgraded from before the guard looked below an entry: a wwi guide
    with a % in its name, and another member's notes, were indexed and are
    due for extraction. While the guide's directory cannot be listed and
    the notes' entry is refused, both rows are kept, and extraction
    downloads neither and asks the model nothing; each is named in
    ``skipped``."""
    from auto_ontology.dal import documents as graph
    from auto_ontology.documents.guard import PathRefused
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.infra.mysql import store_configured
    from auto_ontology.jobs.documents import extract_and_write

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    desk = f"{ROOT}/desk"
    guide = f"{desk}/50%-wwi_order_guide.md"
    world.files.put(guide, b"# Order desk\nThe wwi order desk opens at eight.\n")
    world.files.put(NOTES, b"# Desk\nThe wwi order desk closes at five.\n")
    entries = [
        {"path": desk, "kinds": ["guide"]},
        {"path": "Users/colleague/private", "kinds": ["guide"]},
    ]
    assert world.run(entries, guard=_Lenient(SYSTEM, "colleague")).read == 2

    world.files.unlistable.add(desk)
    report = world.run(entries, guard=Guard(SYSTEM, "meb10000"))
    assert [(f["path"], f["error"].split(":")[0]) for f in report.failures] == [
        (desk, "not listed"),
        ("Users/colleague/private", "refused"),
    ]
    stored = world.store().documents()
    assert {document_id(guide), document_id(NOTES)} <= set(stored)
    with pytest.raises(PathRefused):
        world.last.pending(stored[document_id(guide)])

    model = oracle_model()
    extraction = extract_and_write(world.last, model, budget=10)

    assert world.files.reads == []
    assert (model.usage.calls, extraction["documents"]) == (0, 0)
    skipped = {s["path"]: s["reason"] for s in world.last.report.skipped}
    assert set(skipped) == {guide, NOTES}
    assert "not a path in the project" in skipped[guide]
    assert skipped[NOTES].startswith("its entry Users/colleague/private is refused")
    assert not {document_id(guide), document_id(NOTES)} & set(graph.extracted())


HANDBOOK = f"{ROOT}/wwi_handbook.md"
#: The handbook named on its own, with the notices.
NAMED = [{"path": HANDBOOK, "kinds": ["glossary", "guide"]}, ENTRIES[1]]


def test_a_named_file_that_is_gone_loses_its_documents_and_an_error_keeps_them(
    world, monkeypatch
) -> None:
    listed, api = dataset_files(monkeypatch, world.files)
    assert world.run(NAMED, files=listed).read == 2
    del world.files.files[HANDBOOK]
    notices = f"{ROOT}/notices"
    api.errors[notices] = ApiError(notices, 500, 110002)

    report = world.run(NAMED, files=listed)

    assert report.removed == 1 and report.passages_deleted > 0
    store = world.store()
    assert set(store.documents()) == {document_id(NOTICE)}
    assert store.passages(document_id(HANDBOOK)) == []
    assert store.passages(document_id(NOTICE)) != []
    assert [f["path"] for f in report.failures] == [notices]


def test_a_named_file_that_is_gone_leaves_the_graph(world, monkeypatch) -> None:
    from auto_ontology.dal import documents as graph
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.infra.mysql import store_configured
    from auto_ontology.jobs.documents import extract_and_write

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    listed, _ = dataset_files(monkeypatch, world.files)
    entries = NAMED[:1]
    world.run(entries, files=listed)
    extract_and_write(world.last, oracle_model())
    assert document_id(HANDBOOK) in graph.extracted()
    assert graph.list_items(kinds=["BusinessRule"]) != []

    del world.files.files[HANDBOOK]
    report = world.run(entries, files=listed)
    extraction = extract_and_write(world.last, oracle_model())

    assert (report.removed, report.failures) == (1, [])
    assert extraction["documents_removed"] == 1
    assert document_id(HANDBOOK) not in graph.extracted()
    assert graph.list_items() == []


def test_a_file_only_a_broader_entry_lists_keeps_its_documents_until_both_agree(
    world, monkeypatch
) -> None:
    """While the handbook is replaced, the dataset API finds nothing at its
    own entry's path and the listing of its directory still names it."""
    listed, api = dataset_files(monkeypatch, world.files)
    entries = [*ENTRIES, NAMED[0]]
    assert world.run(entries, files=listed).read == 5
    store = world.store()
    row = store.documents()[document_id(HANDBOOK)]
    passages = store.passages(document_id(HANDBOOK))
    api.errors[HANDBOOK] = ApiError(HANDBOOK)

    report = world.run(entries, files=listed)

    assert (report.removed, report.passages_deleted, report.read) == (0, 0, 0)
    assert (report.documents, report.failures) == (4, [])
    assert store.documents()[document_id(HANDBOOK)] == row
    assert store.passages(document_id(HANDBOOK)) == passages
    assert world.files.reads == [] and world.embedder.texts == []

    del api.errors[HANDBOOK]
    assert world.run(entries, files=listed).unchanged == 5

    del world.files.files[HANDBOOK]
    report = world.run(entries, files=listed)
    assert report.removed == 1 and report.passages_deleted == len(passages)
    assert document_id(HANDBOOK) not in store.documents()


def test_a_file_larger_than_the_largest_read_is_its_documents_error_only(
    world, monkeypatch
) -> None:
    big = f"{ROOT}/wwi_archive.md"
    world.files.put(big, b"# Archive\n\n" + b"Old orders. " * 10_000)
    report = world.run(ENTRIES, max_bytes=64_000)
    assert big not in world.files.reads
    assert (report.read, report.failed) == (5, 1)
    row = world.store().documents()[document_id(big)]
    assert (row.status, row.passages) == ("failed", 0)
    assert "more than the 64000 read" in row.error

    listed, api = dataset_files(monkeypatch, world.files)
    stale = f"{ROOT}/wwi_stale.md"
    world.files.put(stale, b"x" * (3 * DOWNLOAD_CHUNK))
    api.sizes[stale] = 100
    report = world.run(ENTRIES, files=listed, max_bytes=64_000)
    assert (report.read, report.unchanged, report.failed) == (0, 6, 1)
    (download,) = api.downloads
    assert download.taken <= DOWNLOAD_CHUNK
    assert report.failures == [
        {"path": stale, "error": "the file has more than the 64000 bytes read"}
    ]
    assert world.store().documents()[document_id(stale)].status == "failed"


def test_a_file_too_large_is_read_once_the_largest_read_allows_it(
    world, monkeypatch
) -> None:
    big = f"{ROOT}/wwi_archive.md"
    world.files.put(big, b"# Archive\n\n" + b"Old orders. " * 5_000)
    assert world.run(ENTRIES, max_bytes=40_000).failed == 1
    # Still too large: the listing tells, and nothing is downloaded.
    again = world.run(ENTRIES, max_bytes=50_000)
    assert (again.read, again.failed, world.files.reads) == (0, 1, [])
    row = world.store().documents()[document_id(big)]
    assert row.error == "the file has 60011 bytes, more than the 50000 read"
    # The same limit again: the rejection stands, as an unchanged file.
    same = world.run(ENTRIES, max_bytes=50_000)
    assert (same.read, same.unchanged, same.failed) == (0, 6, 0)

    report = world.run(ENTRIES, max_bytes=128_000)
    assert (report.read, report.unchanged, report.failed) == (1, 5, 0)
    row = world.store().documents()[document_id(big)]
    assert (row.status, row.error, row.passages > 0) == ("read", "", True)
    assert world.run(ENTRIES, max_bytes=128_000).unchanged == 6

    # A file found too large while downloading, its listed size stale.
    listed, api = dataset_files(monkeypatch, world.files)
    stale = f"{ROOT}/wwi_stale.md"
    world.files.put(stale, b"# Stale\n\n" + b"Old orders. " * 8_400)
    api.sizes[stale] = 100
    report = world.run(ENTRIES, files=listed, max_bytes=80_000)
    assert report.failures == [
        {"path": stale, "error": "the file has more than the 80000 bytes read"}
    ]
    assert world.run(ENTRIES, files=listed, max_bytes=80_000).failures == []
    report = world.run(ENTRIES, files=listed, max_bytes=128_000)
    assert report.failures == []
    row = world.store().documents()[document_id(stale)]
    assert (row.status, row.passages > 0) == ("read", True)


def test_an_unreadable_file_is_its_documents_error_only(world) -> None:
    world.files.put(f"{ROOT}/broken.pdf", b"%PDF-1.4 truncated")
    report = world.run(ENTRIES)
    assert (report.read, report.failed) == (5, 1)
    row = world.store().documents()[document_id(f"{ROOT}/broken.pdf")]
    assert (row.status, row.passages) == ("failed", 0)
    assert "cannot be read" in row.error
    again = world.run(ENTRIES)
    assert (again.read, again.unchanged, again.failed) == (0, 6, 0)


def test_a_page_is_skipped_until_a_scan_is_asked_then_scanned_once(world) -> None:
    entries = [{"path": ROOT, "kinds": ["guide"]}]
    report = world.run(entries)
    assert (report.pages_skipped, world.vision.sent) == (1, 0)
    (record,) = world.store().pages(document_id(NOTICE))
    assert record.state == SKIPPED

    report = world.run(entries, scan=[NOTICE])
    assert (report.read, report.scanned, report.pages_scanned) == (0, 1, 1)
    assert world.vision.sent == 1
    passages = world.store().passages(document_id(NOTICE))
    assert [p.text for p in passages if p.origin == SCAN] == [POLICY]

    report = world.run(entries, scan=[document_id(NOTICE)])
    assert (report.scanned, world.vision.sent) == (0, 1)


def test_a_new_version_that_leaves_the_page_alone_keeps_its_scan(world) -> None:
    from pypdf import PdfReader, PdfWriter

    world.run(ENTRIES)
    import io

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(world.files.files[NOTICE][0])))
    writer.insert_blank_page(width=595, height=842, index=0)
    out = io.BytesIO()
    writer.write(out)
    world.files.put(NOTICE, out.getvalue(), datetime(2026, 12, 2, tzinfo=UTC))

    report = world.run(ENTRIES)
    assert (report.read, report.scanned) == (1, 0)
    assert world.vision.sent == 1
    store = world.store()
    (record,) = store.pages(document_id(NOTICE))
    assert (record.page, record.state) == (3, SCANNED)
    scanned = [p for p in store.passages(document_id(NOTICE)) if p.origin == SCAN]
    assert [(p.page, p.text) for p in scanned] == [(3, POLICY)]
    assert store.documents()[document_id(NOTICE)].pages_scanned == 1


def test_a_refusal_of_images_leaves_the_pages_skipped_and_fails_the_run(world) -> None:
    world.vision = Vision(refuse=True)
    report = world.run(ENTRIES)
    assert "llm.vision_model" in report.refused
    assert report.read == 5
    (record,) = world.store().pages(document_id(NOTICE))
    assert (record.state, record.attempts) == (SKIPPED, 0)


def test_the_page_budget_is_spent_across_runs(world) -> None:
    report = world.run(ENTRIES, scan_pages=0)
    assert (report.scanned, report.pages_skipped) == (0, 1)
    report = world.run(ENTRIES, scan_pages=5)
    assert (report.scanned, report.scan_budget_left) == (1, 4)


def test_a_personal_identifier_is_replaced_before_it_is_stored_or_embedded(
    world,
) -> None:
    world.files.put(
        f"{ROOT}/contacts.md",
        b"# Contacts\n\nThe credit controller is reached at anna.berg@example.se.\n",
    )
    world.run(ENTRIES)
    (passage,) = world.store().passages(document_id(f"{ROOT}/contacts.md"))
    assert passage.text == "The credit controller is reached at [email_address]."
    assert passage.pii is True
    assert not any("anna.berg" in text for text in world.embedder.texts)


def test_a_role_address_is_kept_and_a_personal_one_replaced(world) -> None:
    world.files.put(
        f"{ROOT}/contacts.md",
        b"# Contacts\n\nOrders go to orders@example.se or planering@example.se;"
        b" the credit controller is anna.berg@example.se.\n",
    )
    entries = [{**entry, "role_addresses": ["planering"]} for entry in ENTRIES]
    world.run(entries)
    (passage,) = world.store().passages(document_id(f"{ROOT}/contacts.md"))
    assert passage.text == (
        "Orders go to orders@example.se or planering@example.se;"
        " the credit controller is [email_address]."
    )
    assert passage.pii is True

    world.files.put(
        f"{ROOT}/contacts.md",
        b"# Contacts\n\nOrders go to orders@example.se.\n",
        datetime(2026, 12, 2, tzinfo=UTC),
    )
    world.run(entries)
    (passage,) = world.store().passages(document_id(f"{ROOT}/contacts.md"))
    assert (passage.text, passage.pii) == ("Orders go to orders@example.se.", False)


CONTACTS = f"{ROOT}/contacts/wwi_contacts.md"


class Addressed(Vision):
    """The vision model reading a role address off the scanned page."""

    def read(self, image: bytes) -> Reading:
        self.sent += 1
        return Reading("Returns go to planering@example.se.", self.model, 0.5)


def _settings(language: str, roles: list[str]) -> list[dict]:
    """The contacts and the notices, in ``language`` with role addresses
    of ``roles``."""
    return [
        {**entry, "language": language, "role_addresses": roles}
        for entry in (
            {"path": f"{ROOT}/contacts", "kinds": ["guide"]},
            {"path": f"{ROOT}/notices", "kinds": ["guide"], "scan": True},
        )
    ]


def test_a_new_language_or_role_address_list_rewrites_the_passages(world) -> None:
    world.vision = Addressed()
    world.files.put(CONTACTS, b"# Contacts\n\nOrders go to planering@example.se.\n")
    world.run(_settings("en", ["planering"]))
    store = world.store()
    (contact,) = store.passages(document_id(CONTACTS))
    assert (contact.text, contact.language) == (
        "Orders go to planering@example.se.",
        "en",
    )

    report = world.run(_settings("sv", []))

    assert (report.read, report.unchanged, world.vision.sent) == (2, 0, 1)
    assert report.passages_embedded == 2
    (contact,) = store.passages(document_id(CONTACTS))
    assert (contact.text, contact.language, contact.pii) == (
        "Orders go to [email_address].",
        "sv",
        True,
    )
    scanned = [p for p in store.passages(document_id(NOTICE)) if p.origin == SCAN]
    assert [(p.text, p.pii) for p in scanned] == [
        ("Returns go to [email_address].", True)
    ]
    notice = store.passages(document_id(NOTICE))
    assert {p.language for p in notice} == {"sv"}
    assert {row.language for row in store.documents().values()} == {"sv"}
    assert not any("planering@" in text for text in world.embedder.texts)
    assert world.run(_settings("sv", [])).unchanged == 2


def test_a_file_whose_own_entry_cannot_be_listed_waits_for_it(world) -> None:
    world.files.put(CONTACTS, b"# Contacts\n\nOrders go to planering@example.se.\n")
    entries = [
        {
            "path": f"{ROOT}/contacts",
            "kinds": ["guide"],
            "language": "en",
            "role_addresses": ["planering"],
        },
        {"path": CONTACTS, "kinds": ["guide"], "language": "sv"},
    ]
    world.run(entries)
    store = world.store()
    (contact,) = store.passages(document_id(CONTACTS))
    assert (contact.text, contact.language) == ("Orders go to [email_address].", "sv")
    row = store.documents()[document_id(CONTACTS)]

    world.files.unlistable.add(CONTACTS)
    report = world.run(entries)

    assert (report.read, report.removed, report.passages_written) == (0, 0, 0)
    assert world.files.reads == [] and world.embedder.texts == []
    assert report.failures == [
        {"path": CONTACTS, "error": f"not listed: listing {CONTACTS} failed"}
    ]
    (contact,) = store.passages(document_id(CONTACTS))
    assert (contact.text, contact.language) == ("Orders go to [email_address].", "sv")
    assert store.documents()[document_id(CONTACTS)] == row

    world.files.unlistable.clear()
    assert world.run(entries).unchanged == 1


def test_a_new_language_or_role_address_list_is_extracted_again(world) -> None:
    from auto_ontology.dal import documents as graph
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.infra.mysql import store_configured
    from auto_ontology.jobs.documents import extract_and_write

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    world.files.put(CONTACTS, b"# Contacts\n\nOrders go to planering@example.se.\n")
    entries = _settings("en", ["planering"])[:1]
    world.run(entries)
    first = extract_and_write(world.last, oracle_model())
    assert first["documents"] == 1
    before = graph.extracted()[document_id(CONTACTS)]

    world.run(_settings("sv", [])[:1])
    model = oracle_model()
    second = extract_and_write(world.last, model)

    assert (second["documents"], second["extracted"]) == (1, 1)
    assert graph.extracted()[document_id(CONTACTS)][0] != before[0]
    asked = [user for _, _, user in model.asked if "Orders go to" in user]
    assert asked and all("(sv)" in user for user in asked)
    assert not any("planering@" in user for _, _, user in model.asked)


def test_a_failed_scan_is_counted_and_tried_again(world) -> None:
    class Failing(Vision):
        def read(self, image: bytes) -> Reading:
            self.sent += 1
            raise TimeoutError("the gateway timed out")

    world.vision = Failing()
    report = world.run(ENTRIES)
    assert (report.scan_failed, report.pages_failed) == (1, 1)
    report = world.run(ENTRIES)
    (record,) = world.store().pages(document_id(NOTICE))
    assert (record.state, record.attempts, world.vision.sent) == (FAILED, 2, 2)


@pytest.fixture
def sales(world) -> dict[str, str]:
    """The handbook's sales tables in the test's graph, each represented by
    the labelled system's Term; column ids by ``table.column``."""
    from auto_ontology.dal.tests.builders import Ontology
    from auto_ontology.documents.tests.support import expected, labelled
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    ontology = Ontology()
    schema = ontology.schema(ontology.database(f"sales-{ontology.prefix}"))
    tables: dict[str, str] = {}
    columns: dict[str, str] = {}
    for row in expected()["wwi_handbook.md"]["columns"]:
        if row["table"] not in tables:
            tables[row["table"]] = ontology.table(schema, row["table"])
        columns[f"{row['table']}.{row['column']}"] = ontology.column(
            tables[row["table"]], row["column"]
        )
    for term, table in zip(labelled()["system"]["terms"], tables.values(), strict=True):
        ontology.term(term["name"], represents=[table], description=term["description"])
    return columns


def test_the_second_half_writes_what_documents_state_and_resumes(world, sales) -> None:
    from auto_ontology.dal import documents as graph
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.jobs.documents import extract_and_write

    world.run(ENTRIES)
    first = extract_and_write(world.last, oracle_model(), budget=2)

    assert (first["documents"], first["extracted"], first["calls"]) == (5, 2, 2)
    assert first["waiting"] == [
        f"{ROOT}/wwi_glossary.pdf",
        f"{ROOT}/wwi_handbook.md",
        f"{ROOT}/wwi_order_guide.docx",
    ]
    world.run(ENTRIES)
    second = extract_and_write(world.last, oracle_model(), budget=10)

    assert (second["documents"], second["extracted"], second["waiting"]) == (3, 3, [])
    assert set(world.files.reads) == set(first["waiting"])
    assert (second["dictionary_tables"], second["dictionary_columns"]) == (4, 21)
    assert second["unmatched"] == 0 and second["dropped"] == {}
    assert json.loads(json.dumps(second))["items"]["descriptions"] == 25
    items = graph.list_items()
    processes = {i["name"] for i in items if i["kind"] == "Process"}
    assert processes == {"Taking a sales order", "Handling a return", "Closing a month"}
    relations = {
        (i["kind"], i["source"]["name"], i["target"]["name"])
        for i in items
        if i["kind"] in ("IS_A", "PART_OF", "RELATED_TO")
    }
    # Order line matches no Term by name and no meaning is asked here, so
    # the relations through it are refused with it; Dock slot is only
    # named, so the relation to it is refused and makes no Term.
    assert relations == {
        ("IS_A", "Chiller stock", "Product"),
        ("IS_A", "Frog run", "Sales Order"),
        ("PART_OF", "Customer", "Buying group"),
        ("RELATED_TO", "Customer", "Sales Order"),
        ("RELATED_TO", "Pick wave", "Chiller stock"),
        ("RELATED_TO", "Pick wave", "Sales Order"),
    }
    assert second["refused"]["generic word"] > 0
    assert second["refused"]["relation: a term no document defines"] == 1
    terms = {i["name"]: i["text"] for i in items if i["kind"] == "Term"}
    assert "Dock slot" not in terms and all(terms.values())
    columns = [
        i for i in items if i["kind"] == "addition" and i["target"]["kind"] == "Column"
    ]
    assert {i["target"]["id"] for i in columns} == set(sales.values())

    third = extract_and_write(world.last, oracle_model(), budget=10)
    assert (third["documents"], third["calls"]) == (0, 0)


def test_a_changed_document_is_extracted_again_and_a_removed_one_leaves(world) -> None:
    from auto_ontology.dal import documents as graph
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.infra.mysql import store_configured
    from auto_ontology.jobs.documents import extract_and_write

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    world.run(ENTRIES)
    extract_and_write(world.last, oracle_model())
    rule = next(
        i
        for i in graph.list_items(kinds=["BusinessRule"])
        if i["name"].startswith("Unit prices")
    )
    graph.certify("BusinessRule", rule["id"], by="anna")
    guide = f"{ROOT}/wwi_order_guide.docx"
    world.files.files.pop(guide)
    handbook = f"{ROOT}/wwi_handbook.md"
    data = world.files.files[handbook][0].replace(
        b"A month is closed on the third working day of the next month.",
        b"A month is closed on the fifth working day of the next month.",
    )
    world.files.put(handbook, data, datetime(2026, 12, 2, tzinfo=UTC))

    world.run(ENTRIES)
    report = extract_and_write(world.last, oracle_model())

    assert (report["documents"], report["documents_removed"]) == (1, 1)
    names = {i["name"] for i in graph.list_items(kinds=["BusinessRule", "Process"])}
    assert "Taking a sales order" not in names
    assert "A month is closed on the third working day of the next month." not in names
    (kept,) = [
        i for i in graph.list_items(kinds=["BusinessRule"]) if i["id"] == rule["id"]
    ]
    assert (kept["state"], kept["source_lost"]) == ("certified", True)


def test_a_document_extracted_by_an_older_version_is_extracted_again(
    world, sales
) -> None:
    """What an older version took from a dictionary section goes, unless a
    person decided it."""
    from auto_ontology.dal import documents as graph
    from auto_ontology.documents.extract import EXTRACTION_VERSION
    from auto_ontology.documents.items import Citation, Extraction, TermItem
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.documents.writes import build
    from auto_ontology.jobs.documents import extract_and_write

    world.run(ENTRIES)
    extract_and_write(world.last, oracle_model())
    path = f"{ROOT}/wwi_handbook.md"
    handbook = world.last.pending(world.store().documents()[document_id(path)])
    row = next(p for p in handbook.passages if p.heading.endswith("sales_products"))
    older = Extraction(
        terms=[
            TermItem(
                name, "A column of a table.", (), Citation(row.passage_id, row.text)
            )
            for name in ("Stock on hand column", "Unit price column")
        ]
    )
    graph.write_document(
        build(handbook.info, older, graph.snapshot()), EXTRACTION_VERSION - 1
    )
    before = {i["name"]: i for i in graph.list_items(kinds=["Term"])}
    assert "Stock on hand column" in before and "Backorder" not in before
    graph.certify("Term", before["Unit price column"]["id"], by="anna")

    world.run(ENTRIES)
    report = extract_and_write(world.last, oracle_model())

    assert (report["documents"], report["extracted"]) == (1, 1)
    terms = {i["name"]: i["state"] for i in graph.list_items(kinds=["Term"])}
    assert "Stock on hand column" not in terms
    assert terms["Unit price column"] == "certified"
    assert "Backorder" in terms


def test_a_glossary_version_13_extracted_whole_is_extracted_again(
    world, sales, monkeypatch
) -> None:
    """Version 13 could read a glossary entry the model left out, a name on
    a line of its own, with the next entry's definition after a lowercase or
    punctuated label; a glossary it completed, here
    without Order, is extracted again by the next run, with every other
    document, though none changed, and Order is read into the Sales Order
    Term."""
    from auto_ontology.dal import documents as graph
    from auto_ontology.documents import extraction
    from auto_ontology.documents.extract import EXTRACTION_VERSION
    from auto_ontology.documents.tests.support import FakeModel, oracle
    from auto_ontology.jobs import documents as job

    def without_order(system: str, user: str) -> dict:
        found = oracle(system, user)
        if "terms" in found:
            found["terms"] = [t for t in found["terms"] if t["name"] != "Order"]
        return found

    def model() -> FakeModel:
        kinds = ("GlossaryAnswer", "GuideAnswer", "BothAnswer")
        return FakeModel({kind: without_order for kind in kinds})

    def sales_order() -> set[str]:
        return {
            i["text"]
            for i in graph.list_items()
            if i["kind"] == "addition" and i["target"]["name"] == "Sales Order"
        }

    order = "The order desk's short name for a sales order."
    world.run(ENTRIES)
    with monkeypatch.context() as earlier:
        earlier.setattr(job, "EXTRACTION_VERSION", 13)
        earlier.setattr(extraction, "_left_out", lambda *_: [])
        first = job.extract_and_write(world.last, model())
    assert (first["incomplete"], first["held"], first["recovered"]) == ([], [], [])
    assert {version for _, version, _ in graph.extracted().values()} == {13}
    assert order not in sales_order()

    assert world.run(ENTRIES).unchanged == 5
    second = job.extract_and_write(world.last, model())

    assert (second["documents"], second["extracted"]) == (5, 5)
    assert second["calls"] == first["calls"]
    assert second["recovered"] == ["Order"]
    versions = {version for _, version, _ in graph.extracted().values()}
    assert versions == {EXTRACTION_VERSION}
    assert order in sales_order()


def test_a_page_scanned_after_the_first_read_is_extracted(world) -> None:
    from auto_ontology.dal import documents as graph
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.infra.mysql import store_configured
    from auto_ontology.jobs.documents import extract_and_write

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    entries = [{"path": ROOT, "kinds": ["guide"]}]
    returns = "Goods may be returned within 30 days of delivery."

    def rules() -> set[str]:
        return {i["name"] for i in graph.list_items(kinds=["BusinessRule"])}

    world.run(entries)
    extract_and_write(world.last, oracle_model())
    assert returns not in rules()

    report = world.run(entries, scan=[NOTICE])
    assert (report.read, report.scanned) == (0, 1)
    extraction = extract_and_write(world.last, oracle_model())

    assert (extraction["documents"], extraction["extracted"]) == (1, 1)
    assert returns in rules()
    again = extract_and_write(world.last, oracle_model())
    assert (again["documents"], again["calls"]) == (0, 0)


def test_a_scan_an_owner_asked_for_is_done_and_then_no_longer_asked(world) -> None:
    entries = [{"path": ROOT, "kinds": ["guide"]}]
    world.run(entries)
    asked = {document_id(NOTICE): {"scan": True}}

    over_budget = world.run(entries, requests=asked, scan_pages=0)
    assert (over_budget.scanned, over_budget.scans_done) == (0, [])

    report = world.run(entries, requests=asked)
    assert (report.scanned, report.pages_scanned) == (1, 1)
    assert report.scans_done == [document_id(NOTICE)]

    again = world.run(entries, requests=asked)
    assert (again.scanned, world.vision.sent) == (0, 1)
    assert again.scans_done == [document_id(NOTICE)]


def test_kinds_an_owner_gave_a_document_replace_its_entrys_and_extract_it_again(
    world,
) -> None:
    from auto_ontology.dal import documents as graph
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.infra.mysql import store_configured
    from auto_ontology.jobs.documents import extract_and_write

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    guide = f"{ROOT}/wwi_order_guide.docx"
    world.run(ENTRIES)
    extract_and_write(world.last, oracle_model())
    assert "Taking a sales order" in {
        i["name"] for i in graph.list_items(kinds=["Process"])
    }

    world.run(ENTRIES, requests={document_id(guide): {"kinds": ["glossary"]}})
    report = extract_and_write(world.last, oracle_model())

    assert world.store().documents()[document_id(guide)].kinds == "glossary"
    assert (report["documents"], report["extracted"]) == (1, 1)
    assert "Taking a sales order" not in {
        i["name"] for i in graph.list_items(kinds=["Process"])
    }
    unchanged = world.run(ENTRIES, requests={document_id(guide): {"kinds": None}})
    assert unchanged.read == 0
    assert world.store().documents()[document_id(guide)].kinds == "glossary,guide"


def test_an_other_document_is_indexed_and_never_extracted(world) -> None:
    from auto_ontology.dal import documents as graph
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.infra.mysql import store_configured
    from auto_ontology.jobs.documents import extract_and_write

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    other = [ENTRIES[0], {"path": f"{ROOT}/notices", "kinds": ["other"]}]
    report = world.run(other)
    store = world.store()
    notice = store.documents()[document_id(NOTICE)]
    assert (notice.kinds, notice.status) == ("other", "read")
    assert store.passages(document_id(NOTICE))
    assert report.passages_embedded == report.passages_written

    model = oracle_model()
    extraction = extract_and_write(world.last, model)
    assert extraction["documents"] == 4
    assert not any("wwi_returns_notice" in user for _, _, user in model.asked)
    assert document_id(NOTICE) not in graph.extracted()

    world.run(ENTRIES)
    extract_and_write(world.last, oracle_model())
    assert document_id(NOTICE) in graph.extracted()
    world.run(other)
    again = extract_and_write(world.last, oracle_model())
    assert again["documents_removed"] == 1
    assert document_id(NOTICE) not in graph.extracted()


@pytest.fixture
def desk(world) -> str:
    """The two-section desk glossary, alone in its entry's folder."""
    from auto_ontology.documents.tests.support import desk_glossary
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    path = f"{ROOT}/desk/wwi_desk_glossary.md"
    world.files.put(path, desk_glossary())
    return path


DESK = [{"path": f"{ROOT}/desk", "kinds": ["glossary"]}]


def _terms() -> set[str]:
    from auto_ontology.dal import documents as graph

    return {i["name"] for i in graph.list_items(kinds=["Term"])}


def test_a_section_the_model_failed_on_leaves_its_document_to_extract_again(
    world, desk
) -> None:
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.jobs.documents import extract_and_write

    world.run(DESK)
    first = extract_and_write(world.last, oracle_model(fails_on="Backorder"))

    assert (first["calls"], first["failed_calls"], first["extracted"]) == (2, 1, 0)
    assert first["incomplete"] == [desk]
    assert _terms() == set()

    world.run(DESK)
    second = extract_and_write(world.last, oracle_model())

    assert (second["documents"], second["extracted"], second["incomplete"]) == (
        1,
        1,
        [],
    )
    assert _terms() == {"Buying group", "Backorder"}


def test_a_document_keeps_its_last_extraction_until_a_run_extracts_it_whole(
    world, desk
) -> None:
    from auto_ontology.dal import documents as graph
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.jobs.documents import extract_and_write

    world.run(DESK)
    extract_and_write(world.last, oracle_model())
    asked = {document_id(desk): {"kinds": ["glossary", "guide"]}}

    world.run(DESK, requests=asked)
    failed = extract_and_write(world.last, oracle_model(fails_on="Backorder"))

    assert _terms() == {"Buying group", "Backorder"}
    assert graph.extracted()[document_id(desk)][2] == ("glossary",)
    assert failed["incomplete"] == [desk]

    world.run(DESK, requests=asked)
    whole = extract_and_write(world.last, oracle_model())

    assert (whole["extracted"], whole["incomplete"]) == (1, [])
    assert graph.extracted()[document_id(desk)][2] == ("glossary", "guide")


#: The desk's notes, after the desk glossary by path.
DESK_NOTES = f"{ROOT}/desk/wwi_desk_notes.md"


def _relations() -> set[tuple[str, str, str]]:
    from auto_ontology.dal import documents as graph

    return {
        (i["kind"], i["source"]["name"], i["target"]["name"])
        for i in graph.list_items(kinds=["PART_OF"])
    }


#: The desk's notes on buying groups, which only the desk glossary defines.
RELATES = b"# Desk notes\n\nA customer is part of a buying group.\n"
#: The desk's notes on its hours, which relate nothing.
HOURS = b"# Desk notes\n\nThe desk opens at eight.\n"
BUYING_GROUP = {("PART_OF", "Customer", "Buying group")}


def _stamped(path: str) -> bool:
    """Whether the graph records the document as extracted at the current
    version."""
    from auto_ontology.dal import documents as graph
    from auto_ontology.documents.extract import EXTRACTION_VERSION

    return graph.extracted()[document_id(path)][1] == EXTRACTION_VERSION


def test_a_relation_to_a_term_only_an_incomplete_document_defines_waits_for_it(
    world, sales, desk
) -> None:
    """The notes relate the system's Customer to the Buying group, which
    only the desk glossary defines, and the glossary fails on its second
    section: the relation outlives that run, the notes are held, and both
    are extracted on the next; the relation goes with the Term once the
    glossary no longer defines it."""
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.jobs.documents import extract_and_write

    world.files.put(DESK_NOTES, RELATES)

    world.run(DESK)
    first = extract_and_write(world.last, oracle_model(fails_on="Backorder"))

    assert (first["extracted"], first["incomplete"]) == (1, [desk])
    assert (first["awaited"], first["held"]) == (["Buying group"], [DESK_NOTES])
    assert _relations() == BUYING_GROUP
    assert not _stamped(DESK_NOTES)

    world.run(DESK)
    second = extract_and_write(world.last, oracle_model(), history=[first])

    assert (second["documents"], second["extracted"], second["held"]) == (2, 2, [])
    assert _relations() == BUYING_GROUP
    assert {"Buying group", "Backorder"} <= _terms()
    assert _stamped(DESK_NOTES) and _stamped(desk)

    without = world.files.files[desk][0].replace(
        b"A group of customers, such as Tailspin Toys or Wingtip Toys, that agrees "
        b"one price list for all its members.",
        b"See the price lists.",
    )
    world.files.put(desk, without, datetime(2026, 12, 2, tzinfo=UTC))
    world.run(DESK)
    extract_and_write(world.last, oracle_model(), history=[first, second])

    assert "Buying group" not in _terms()
    assert _relations() == set()


def test_a_relation_waits_for_its_definition_through_a_deferred_run(
    world, sales, desk
) -> None:
    """The glossary fails, then the budget defers it behind the desk's hours,
    then it is extracted whole: the held notes are extracted after it, and
    their relation is there."""
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.jobs.documents import extract_and_write

    world.files.put(DESK_NOTES, RELATES)
    world.run(DESK)
    failed = extract_and_write(world.last, oracle_model(fails_on="Backorder"))
    assert (failed["incomplete"], failed["held"]) == ([desk], [DESK_NOTES])

    world.files.put(f"{ROOT}/desk/wwi_desk_hours.md", HOURS)
    world.run(DESK)
    deferred = extract_and_write(world.last, oracle_model(), budget=1, history=[failed])
    assert (deferred["extracted"], deferred["waiting"]) == (1, [desk, DESK_NOTES])

    world.run(DESK)
    whole = extract_and_write(world.last, oracle_model(), history=[failed, deferred])

    assert (whole["extracted"], whole["incomplete"], whole["held"]) == (2, [], [])
    assert _relations() == BUYING_GROUP
    assert _stamped(DESK_NOTES) and _stamped(desk)


def test_a_held_document_is_extracted_once_more_and_then_stands(
    world, sales, desk
) -> None:
    """The glossary fails on every run: the notes are held on the first and
    extracted again on the second, which records them as extracted."""
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.jobs.documents import extract_and_write

    world.files.put(DESK_NOTES, RELATES)
    reports: list[dict] = []
    for _ in range(3):
        world.run(DESK)
        reports.append(
            extract_and_write(
                world.last, oracle_model(fails_on="Backorder"), history=reports
            )
        )

    assert [r["held"] for r in reports] == [[DESK_NOTES], [], []]
    assert [r["documents"] for r in reports] == [2, 2, 1]
    assert _stamped(DESK_NOTES)


def test_a_relation_to_a_waiting_documents_term_is_kept(world, sales, desk) -> None:
    """Both documents were extracted by version 8, so both are extracted
    again; the bulletin goes first and the budget leaves the glossary,
    whose definition of the Buying group the bulletin's relation keeps."""
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.jobs.documents import extract_and_write
    from auto_ontology.store import cypher

    bulletin = f"{ROOT}/desk/wwi_desk_bulletin.md"
    world.files.put(bulletin, RELATES)
    world.run(DESK)
    extract_and_write(world.last, oracle_model())
    assert _relations() == BUYING_GROUP
    cypher.write("MATCH (d:Document) SET d.extraction_version = 8")

    world.run(DESK)
    first = extract_and_write(world.last, oracle_model(), budget=1)

    assert (first["extracted"], first["waiting"], first["held"]) == (1, [desk], [])
    assert _relations() == BUYING_GROUP
    assert _stamped(bulletin)

    world.run(DESK)
    extract_and_write(world.last, oracle_model(), history=[first])

    assert _relations() == BUYING_GROUP
    assert _stamped(desk)


def test_a_document_left_incomplete_goes_after_the_others_on_the_next_run(
    world, desk
) -> None:
    """The desk glossary, which fails on every run, spends the budget of
    the first; the notes go first on the second, and the glossary waits."""
    from auto_ontology.dal import documents as graph
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.jobs.documents import extract_and_write

    world.files.put(DESK_NOTES, HOURS)

    world.run(DESK)
    first = extract_and_write(world.last, oracle_model(fails_on="Backorder"), budget=2)

    assert (first["incomplete"], first["waiting"]) == ([desk], [DESK_NOTES])

    world.run(DESK)
    second = extract_and_write(
        world.last, oracle_model(fails_on="Backorder"), budget=2, history=[first]
    )

    assert (second["extracted"], second["waiting"]) == (1, [desk])
    assert set(graph.extracted()) == {document_id(DESK_NOTES)}


def test_two_documents_that_keep_failing_do_not_starve_a_third(world, desk) -> None:
    """Two copies of the desk glossary each spend a run's budget and fail;
    the notes after them by path are extracted by the third run."""
    from auto_ontology.documents.tests.support import desk_glossary, oracle_model
    from auto_ontology.jobs.documents import extract_and_write

    copy = f"{ROOT}/desk/wwi_desk_glossary_2.md"
    world.files.put(copy, desk_glossary())
    world.files.put(DESK_NOTES, HOURS)
    reports: list[dict] = []
    for _ in range(3):
        world.run(DESK)
        reports.append(
            extract_and_write(
                world.last,
                oracle_model(fails_on="Backorder"),
                budget=2,
                history=reports,
            )
        )

    assert [r["incomplete"] for r in reports] == [[desk], [copy], []]
    assert reports[2]["extracted"] == 1
    assert _stamped(DESK_NOTES)


def test_a_document_an_earlier_version_wrote_in_part_is_extracted_again(
    world, desk
) -> None:
    """Version 8 wrote the sections of a document that had an answer and
    recorded it as extracted: the desk glossary's Buying group without its
    Backorder. It is extracted again, and keeps what it has until a run
    extracts it whole."""
    from auto_ontology.dal import documents as graph
    from auto_ontology.documents.items import Citation, Extraction, TermItem
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.documents.writes import build
    from auto_ontology.jobs.documents import extract_and_write

    world.run(DESK)
    glossary = world.last.pending(world.store().documents()[document_id(desk)])
    quote = (
        "A group of customers, such as Tailspin Toys or Wingtip Toys, that agrees "
        "one price list for all its members."
    )
    row = next(p for p in glossary.passages if "Tailspin Toys" in p.text)
    partial = Extraction(
        terms=[TermItem("Buying group", quote, (), Citation(row.passage_id, quote))]
    )
    graph.write_document(build(glossary.info, partial, graph.snapshot()), 8)

    world.run(DESK)
    failed = extract_and_write(world.last, oracle_model(fails_on="Backorder"))

    assert (failed["documents"], failed["incomplete"]) == (1, [desk])
    assert _terms() == {"Buying group"}

    world.run(DESK)
    whole = extract_and_write(world.last, oracle_model())

    assert (whole["extracted"], whole["incomplete"]) == (1, [])
    assert _terms() == {"Buying group", "Backorder"}


def test_every_changed_document_is_split_and_the_embedding_estimated_first(
    world, monkeypatch, caplog
) -> None:
    import logging

    from auto_ontology.jobs.documents import DocumentsRun

    embedded_before: list[int] = []
    estimate = DocumentsRun.estimate

    def recorded(self, passages: int) -> None:
        embedded_before.append(len(world.embedder.texts))
        estimate(self, passages)

    monkeypatch.setattr(DocumentsRun, "estimate", recorded)
    with caplog.at_level(logging.INFO, logger="auto_ontology.jobs.documents"):
        report = world.run(ENTRIES)

    assert embedded_before == [0]
    assert report.embed_estimate["passages"] == report.passages_embedded - 1
    assert (report.embed_estimate["mode"], report.embed_estimate["rate"]) == (
        "local",
        1.5,
    )
    assert report.embed_estimate["seconds"] == round(
        report.embed_estimate["passages"] / 1.5
    )
    assert "measured_seconds" in report.embed_estimate
    assert any(
        "passages to embed in embedding mode local" in r.message for r in caplog.records
    )

    again = world.run(ENTRIES)
    assert again.embed_estimate["passages"] == 0
    assert "measured_seconds" not in again.embed_estimate


def test_in_cpu_mode_the_estimate_counts_the_jobs_cores(world, monkeypatch) -> None:
    from auto_ontology.hopsworks import embedding_cpu
    from auto_ontology.documents.estimate import CPU_RATE_PER_CORE
    from auto_ontology.jobs.documents import DocumentsRun

    monkeypatch.setattr(embedding_cpu, "cores", lambda: 4)
    world.run(ENTRIES)
    job: DocumentsRun = world.last
    cpu = dataclasses.replace(job.config.embedding, mode="cpu")
    job.config = dataclasses.replace(job.config, embedding=cpu)

    job.estimate(600)

    assert job.report.embed_estimate == {
        "passages": 600,
        "mode": "cpu",
        "rate": CPU_RATE_PER_CORE * 4,
        "seconds": 200,
    }


@pytest.mark.parametrize(
    ("changed", "enabled", "start", "said"),
    [
        (False, True, True, "not needed"),
        (True, False, True, "switched off"),
        (True, True, True, "started"),
        (True, True, False, "already active"),
        (True, True, None, "not started: RuntimeError: the jobs API failed"),
    ],
)
def test_compile_starts_after_a_run_that_changed_what_it_reads(
    changed, enabled, start, said
) -> None:
    from auto_ontology.jobs.documents import start_compile

    started: list[str] = []

    def starting(step: str) -> bool:
        started.append(step)
        if start is None:
            raise RuntimeError("the jobs API failed")
        return start

    assert start_compile(changed, enabled=lambda: enabled, start=starting) == said
    assert started == (["compile"] if changed and enabled else [])


def test_the_extraction_says_whether_it_changed_what_compile_reads(world) -> None:
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.infra.mysql import store_configured
    from auto_ontology.jobs.documents import extract_and_write

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    world.run(ENTRIES)
    assert extract_and_write(world.last, oracle_model())["compile_inputs_changed"]
    world.run(ENTRIES)
    assert not extract_and_write(world.last, oracle_model())["compile_inputs_changed"]


class _Run:
    """The pipeline's publication points, recorded."""

    publishes = True
    generation = None

    def __init__(self) -> None:
        self.published: list[str] = []

    def publish(self, what: str) -> None:
        self.published.append(what)

    def publish_vectors(self, what: str) -> None:
        self.published.append(f"vectors: {what}")


def test_the_job_publishes_reports_and_starts_compile_only_on_a_change(
    world, monkeypatch, tmp_path
) -> None:
    import contextlib
    import copy
    from types import SimpleNamespace

    from auto_ontology.dal import document_requests
    from auto_ontology.documents import extract, scan, sources
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.hopsworks import client, config, system_record
    from auto_ontology.hopsworks.tests.test_config import DOCUMENT
    from auto_ontology.infra.mysql import store_configured
    from auto_ontology.jobs import documents as job
    from auto_ontology.jobs import runtime
    from auto_ontology.utils import embedding as embedding_module
    from auto_ontology.utils import llm_invoke

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    document = copy.deepcopy(DOCUMENT)
    document["documents"] = [{"path": ROOT, "kinds": ["glossary", "guide"]}]
    run = _Run()
    started: list[str] = []
    monkeypatch.setattr(config, "load", lambda: config.parse(document))
    monkeypatch.setattr(config, "system_directory", lambda: tmp_path)
    monkeypatch.setattr(client, "feature_store", lambda name=None: world.features)
    monkeypatch.setattr(client, "login", lambda: SimpleNamespace(name="p", id=119))
    monkeypatch.setattr(job, "DocumentStore", lambda *args, **kwargs: world.store())
    monkeypatch.setattr(embedding_module, "get_embed_params", lambda: None)
    monkeypatch.setattr(
        embedding_module,
        "embed_texts",
        lambda texts, params, kind: world.embedder(texts),
    )
    monkeypatch.setattr(sources, "DatasetFiles", lambda project: world.files)
    monkeypatch.setattr(
        sources,
        "IndexHashes",
        lambda features, name: SimpleNamespace(hashes=lambda paths: {}),
    )
    monkeypatch.setattr(
        system_record,
        "configured_record",
        lambda: SimpleNamespace(documents_groups=lambda names, version: None),
    )
    monkeypatch.setattr(
        runtime, "pipeline", lambda kind, wait: contextlib.nullcontext(run)
    )
    monkeypatch.setattr(extract, "LangchainModel", lambda factory: oracle_model())
    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda: None)
    monkeypatch.setattr(scan.VisionReader, "configured", lambda config: world.vision)
    monkeypatch.setattr(job, "_compilation_enabled", lambda: True)
    monkeypatch.setattr(job, "_start_job", lambda step: started.append(step) or True)
    document_requests.ask_scan(document_id(NOTICE), NOTICE, by="anna")

    assert job.main([]) == 0
    assert (run.published, started) == (["documents"], ["compile"])
    assert document_requests.requests()[document_id(NOTICE)]["scan"] is False
    (first,) = (tmp_path / "documents" / "runs").glob("*.json")
    written = json.loads(first.read_text())
    assert (written["compile"], written["scans_done"]) == (
        "started",
        [document_id(NOTICE)],
    )
    assert written["extraction"]["items"]["processes"] == 3
    embedded = len(world.embedder.texts)
    assert embedded > 0

    assert job.main([]) == 0
    assert (run.published, started) == (["documents"], ["compile"])
    # Nothing changed, so nothing is embedded, and in cpu mode the model,
    # which the documents step loads on its first text, is never loaded.
    assert len(world.embedder.texts) == embedded

    handbook = f"{ROOT}/wwi_handbook.md"
    data = world.files.files[handbook][0].replace(b"third working day", b"fifth")
    world.files.put(handbook, data, datetime(2026, 12, 2, tzinfo=UTC))
    monkeypatch.setattr(
        extract, "LangchainModel", lambda factory: oracle_model(fails_on="Backorder")
    )

    assert job.main([]) == 1
    reports = (tmp_path / "documents" / "runs").glob("*.json")
    assert [handbook] in [
        json.loads(path.read_text())["extraction"]["incomplete"] for path in reports
    ]
    assert job.recent_extractions(tmp_path)[-1]["incomplete"] == [handbook]
    assert job.recent_extractions(tmp_path / "elsewhere") == []


def test_a_malformed_run_report_orders_nothing_and_stops_nothing(tmp_path):
    from auto_ontology.jobs import documents as job

    runs = tmp_path / "documents" / "runs"
    runs.mkdir(parents=True)
    glossary, notes = f"{ROOT}/wwi_glossary.pdf", f"{ROOT}/wwi_notes.md"
    reports = {
        "20261201T010000Z-1.json": {"extraction": ["not", "a", "mapping"]},
        "20261201T020000Z-2.json": {"extraction": {"incomplete": [{"path": notes}]}},
        "20261201T030000Z-3.json": {"extraction": {"held": notes}},
        "20261201T040000Z-4.json": {"extraction": {"incomplete": [glossary, 7]}},
    }
    for name, report in reports.items():
        (runs / name).write_text(json.dumps(report), encoding="utf-8")
    (runs / "20261201T050000Z-5.json").write_text("{", encoding="utf-8")

    found = job.recent_extractions(tmp_path)

    assert found == [
        {"incomplete": [], "held": []},
        {"incomplete": [], "held": []},
        {"incomplete": [], "held": []},
        {"incomplete": [glossary], "held": []},
    ]
    assert job._history(found) == ({glossary: 3}, set())


@pytest.fixture
def unrecorded_language():
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store
    from auto_ontology.documents.language import CONFIGURATION_KEY
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")

    def forget() -> None:
        table = s.configurations
        store().query_write(table.delete().where(table.c.key == CONFIGURATION_KEY))

    forget()
    yield
    forget()


def test_the_systems_language_is_recorded_once_from_the_passages(
    world, unrecorded_language
) -> None:
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.jobs.documents import extract_and_write, system_language

    world.run(ENTRIES)
    first = extract_and_write(world.last, oracle_model())
    world.run(ENTRIES)
    second = extract_and_write(world.last, oracle_model())

    assert (first["language"]["system"], first["language"]["from"]) == (
        "en",
        "documents",
    )
    assert set(first["language"]["characters"]) == {"en"}
    assert second["language"] == {"system": "en", "from": "recorded"}
    assert system_language("sv", []) == {"system": "sv", "from": "ontology.yaml"}


def test_the_next_run_cleans_what_the_rules_no_longer_state(world, sales) -> None:
    """Terms an older extraction made of a code, an identifier, an
    abbreviation and a generic word go on the next run, unless a person
    certified, rejected or edited them."""
    from auto_ontology.dal import documents as graph
    from auto_ontology.dal.terms import update_term
    from auto_ontology.documents.extract import EXTRACTION_VERSION
    from auto_ontology.documents.items import Citation, Extraction, TermItem
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.documents.writes import build
    from auto_ontology.jobs.documents import extract_and_write

    world.run(ENTRIES)
    extract_and_write(world.last, oracle_model())
    path = f"{ROOT}/wwi_codes.xlsx"
    codes = world.last.pending(world.store().documents()[document_id(path)])
    row = codes.passages[0]
    names = ("D", "SALES_ORDERS", "SKU", "Colour", "S", "C", "Date")
    older = Extraction(
        terms=[
            TermItem(
                name,
                "As the older run read it.",
                (),
                Citation(row.passage_id, row.text),
            )
            for name in names
        ]
    )
    graph.write_document(
        build(codes.info, older, graph.snapshot()), EXTRACTION_VERSION - 1
    )
    before = {i["name"]: i for i in graph.list_items(kinds=["Term"])}
    assert set(names) <= set(before)
    graph.certify("Term", before["S"]["id"], by="anna")
    graph.reject("Term", before["C"]["id"], by="anna")
    update_term(
        before["Date"]["id"],
        description="A day, as we write it.",
        modified_by="anna",
        touch=True,
    )

    world.run(ENTRIES)
    report = extract_and_write(world.last, oracle_model())

    assert report["extracted"] == 1
    terms = {i["name"]: i for i in graph.list_items(kinds=["Term"])}
    assert not {"D", "SALES_ORDERS", "SKU", "Colour"} & set(terms)
    assert (terms["S"]["state"], terms["C"]["state"]) == ("certified", "rejected")
    assert terms["Date"]["source_lost"]


def test_a_term_an_older_run_made_of_a_relations_end_goes_with_the_relation(
    world, sales
) -> None:
    """An older extraction made a Term, without a definition, of each end
    of a relation that no rule refused, cited by its document: on the next
    run the relation is refused for its end and the Term goes."""
    from auto_ontology.dal import documents as graph
    from auto_ontology.documents.extract import EXTRACTION_VERSION
    from auto_ontology.documents.items import Citation, relation_id, term_id
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.documents.writes import DocumentWrite, Link, Node
    from auto_ontology.jobs.documents import extract_and_write
    from auto_ontology.store import cypher

    world.run(ENTRIES)
    extract_and_write(world.last, oracle_model())
    path = f"{ROOT}/wwi_glossary.pdf"
    glossary = world.last.pending(world.store().documents()[document_id(path)])
    quote = "A frog run is part of a dock slot."
    row = next(p for p in glossary.passages if quote in p.text)
    cited = Citation(row.passage_id, quote)
    run, slot = term_id("Frog run"), term_id("Dock slot")
    older = DocumentWrite(
        glossary.info,
        nodes=[
            Node("Term", run, {"name": "Frog run", "description": "A run."}, cited),
            Node("Term", slot, {"name": "Dock slot", "description": None}, cited),
        ],
        links=[
            Link(
                "PART_OF",
                relation_id("PART_OF", run, slot, glossary.info.id),
                ("Term", run),
                ("Term", slot),
                cited,
            )
        ],
    )
    graph.write_document(older, EXTRACTION_VERSION - 1)
    # As written before a citation said whether its document defines.
    cypher.write("MATCH (:Term {name: 'Dock slot'})-[c:CITES]->() REMOVE c.text")
    assert "Frog run PART_OF Dock slot" in {
        i["name"] for i in graph.list_items(kinds=["PART_OF"])
    }

    world.run(ENTRIES)
    report = extract_and_write(world.last, oracle_model())

    assert report["extracted"] == 1
    assert "Dock slot" not in {i["name"] for i in graph.list_items(kinds=["Term"])}
    assert "Frog run PART_OF Dock slot" not in {
        i["name"] for i in graph.list_items(kinds=["PART_OF"])
    }
    assert report["refused"]["relation: a term no document defines"] == 1


def test_a_term_an_older_run_matched_by_meaning_is_matched_afresh(world, sales) -> None:
    """An older extraction added Chiller stock's definition to the Product
    Term, to which it was near in meaning, and so made it a synonym of
    Product: the next run does not find Product by that synonym, and
    Chiller stock is a Term of its own again."""
    from auto_ontology.dal import documents as graph
    from auto_ontology.documents.extract import EXTRACTION_VERSION
    from auto_ontology.documents.items import Citation, Extraction, TermItem
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.documents.writes import build
    from auto_ontology.jobs.documents import extract_and_write

    world.run(ENTRIES)
    extract_and_write(world.last, oracle_model())
    snapshot = graph.snapshot()
    product = next(t for t in snapshot.terms if t.name == "Product")
    path = f"{ROOT}/wwi_glossary.pdf"
    glossary = world.last.pending(world.store().documents()[document_id(path)])
    row = glossary.passages[0]
    older = Extraction(
        terms=[
            TermItem(
                "Chiller stock",
                "As the older run read it.",
                (),
                Citation(row.passage_id, row.text),
                match=product.id,
                matched_by="meaning",
            )
        ]
    )
    graph.write_document(build(glossary.info, older, snapshot), EXTRACTION_VERSION - 1)
    assert "Chiller stock" in next(
        t.synonyms for t in graph.snapshot().terms if t.id == product.id
    )

    world.run(ENTRIES)
    extract_and_write(world.last, oracle_model())

    items = graph.list_items()
    assert "Chiller stock" in {i["name"] for i in items if i["kind"] == "Term"}
    added = [
        i["synonyms"]
        for i in items
        if i["kind"] == "addition" and i["target"]["id"] == product.id
    ]
    assert added and not any("Chiller stock" in synonyms for synonyms in added)


def test_a_generic_word_an_older_run_made_a_term_of_goes_when_judged_generic_again(
    world, sales
) -> None:
    """The Term an older extraction made of a word the model now judges
    generic is no Term of the graph for the next run: only the document
    being extracted again cites it, so the word is refused and the Term
    goes, as on a new system."""
    from auto_ontology.dal import documents as graph
    from auto_ontology.documents.extract import EXTRACTION_VERSION
    from auto_ontology.documents.items import Citation, Extraction, TermItem
    from auto_ontology.documents.tests.support import oracle_model
    from auto_ontology.documents.writes import build
    from auto_ontology.jobs.documents import extract_and_write

    world.run(ENTRIES)
    extract_and_write(world.last, oracle_model())
    path = f"{ROOT}/wwi_glossary.pdf"
    glossary = world.last.pending(world.store().documents()[document_id(path)])
    row = glossary.passages[0]
    generic = {"Revenue", "Customer category"}
    older = Extraction(
        terms=[
            TermItem(
                name,
                "As the older run read it.",
                (),
                Citation(row.passage_id, row.text),
            )
            for name in sorted(generic)
        ]
    )
    graph.write_document(
        build(glossary.info, older, graph.snapshot()), EXTRACTION_VERSION - 1
    )
    assert generic <= {i["name"] for i in graph.list_items(kinds=["Term"])}

    world.run(ENTRIES)
    report = extract_and_write(world.last, oracle_model())

    assert report["extracted"] == 1
    assert not generic & {i["name"] for i in graph.list_items(kinds=["Term"])}
    assert report["refused"].get("generic word", 0) >= len(generic)

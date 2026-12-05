# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""Which files belong to which entry, which changed, and how the dataset
API lists and downloads them."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from auto_ontology.documents import sources
from auto_ontology.documents.model import DocumentError
from auto_ontology.documents.sources import (
    DOWNLOAD_CHUNK,
    SPLIT_VERSION,
    FileInfo,
    covered,
    decide,
    entry_of,
    owned,
    relative,
    selects,
    sha256,
    split_version,
)
from auto_ontology.documents.store import DocumentRow
from auto_ontology.documents.tests.fakes import ApiError, Files, dataset_files
from auto_ontology.hopsworks.config import DocumentsEntry, pattern_problem

WHEN = datetime(2026, 12, 1, tzinfo=UTC)


def _info(path: str, size: int = 10) -> FileInfo:
    return FileInfo(path, size, WHEN)


def test_the_most_specific_entry_wins_and_patterns_select_files() -> None:
    handbooks = DocumentsEntry(
        "Resources/docs", ("guide",), include=("*.pdf", "*.md"), exclude=("drafts/*",)
    )
    codes = DocumentsEntry("Resources/docs/codes", ("glossary",))
    one = DocumentsEntry("Resources/docs/codes/old.xlsx", ("guide", "glossary"))
    files = [
        _info("Resources/docs/a.pdf"),
        _info("Resources/docs/drafts/b.pdf"),
        _info("Resources/docs/notes.docx"),
        _info("Resources/docs/sub/c.md"),
        _info("Resources/docs/codes/list.xlsx"),
        _info("Resources/docs/codes/old.xlsx"),
        _info("Resources/docs/codes/image.png"),
    ]
    found = covered(
        [
            (handbooks, files),
            (codes, files[4:]),
            (one, files[5:6]),
        ]
    )
    assert {path: entry.path for path, (_, entry) in found.items()} == {
        "Resources/docs/a.pdf": "Resources/docs",
        "Resources/docs/sub/c.md": "Resources/docs",
        "Resources/docs/codes/list.xlsx": "Resources/docs/codes",
        "Resources/docs/codes/old.xlsx": "Resources/docs/codes/old.xlsx",
    }
    assert owned("Resources/docs/x.pdf", [codes, handbooks])
    assert not owned("Resources/docsets/x.pdf", [handbooks])
    entries = [handbooks, codes, one]
    for path, (_, entry) in found.items():
        assert entry_of(path, entries) == entry
    assert entry_of("Resources/docs/drafts/b.pdf", entries) is None
    assert entry_of("Resources/docsets/x.pdf", entries) is None


def test_a_path_from_the_dataset_api_is_made_project_relative() -> None:
    assert relative("/Projects/sales/Resources/docs/a.pdf", "sales") == (
        "Resources/docs/a.pdf"
    )
    assert relative("hdfs://namenode:8020/Projects/sales/Resources/a.pdf", "sales") == (
        "Resources/a.pdf"
    )
    assert relative("Resources/a.pdf", "sales") == "Resources/a.pdf"


def _row(info: FileInfo, data: bytes, **kwargs) -> DocumentRow:
    values = {
        "document_id": "d" * 32,
        "path": info.path,
        "name": "a.pdf",
        "kinds": "guide",
        "format": "pdf",
        "language": "",
        "content_hash": sha256(data),
        "source_hash": "",
        "size_bytes": info.size,
        "modified_at": info.modified,
        "pages": 1,
        "pages_without_text": 0,
        "pages_scanned": 0,
        "pages_failed": 0,
        "passages": 1,
        "status": "read",
        "error": "",
        "split_version": SPLIT_VERSION,
        "read_at": WHEN,
    }
    return DocumentRow(**{**values, **kwargs})


def test_an_unchanged_listing_is_not_downloaded() -> None:
    files = Files()
    files.put("Resources/docs/a.pdf", b"one", WHEN)
    (info,) = files.list("Resources/docs")
    row = _row(info, b"one")
    assert decide(info, row, files).action == "unchanged"
    assert files.reads == []


def test_a_touched_file_with_the_same_bytes_is_unchanged_after_one_read() -> None:
    files = Files()
    files.put("Resources/docs/a.pdf", b"one", datetime(2026, 12, 2, tzinfo=UTC))
    (info,) = files.list("Resources/docs")
    row = _row(info, b"one", modified_at=WHEN)
    decision = decide(info, row, files)
    assert (decision.action, decision.content_hash) == ("unchanged", sha256(b"one"))
    assert files.reads == ["Resources/docs/a.pdf"]


def test_a_row_kept_to_the_second_is_unchanged_for_a_listing_in_milliseconds() -> None:
    """The online column keeps whole seconds, the dataset API lists
    milliseconds, and a stored value without a zone is UTC."""
    files = Files()
    files.put(
        "Resources/docs/a.pdf",
        b"one",
        datetime(2026, 12, 2, 14, 5, 30, 112000, tzinfo=UTC),
    )
    (info,) = files.list("Resources/docs")
    for kept in (
        datetime(2026, 12, 2, 14, 5, 30, tzinfo=UTC),
        datetime(2026, 12, 2, 14, 5, 30),
    ):
        assert decide(info, _row(info, b"one", modified_at=kept), files).action == (
            "unchanged"
        )
    assert files.reads == []
    earlier = _row(info, b"one", modified_at=datetime(2026, 12, 2, 14, 5, 29))
    assert decide(info, earlier, files).action == "unchanged"
    assert files.reads == ["Resources/docs/a.pdf"]


def test_new_changed_and_older_split_files_are_read() -> None:
    files = Files()
    files.put("Resources/docs/a.pdf", b"two", WHEN)
    (info,) = files.list("Resources/docs")
    assert decide(info, None, files).action == "read"
    assert decide(info, _row(info, b"one", size_bytes=99), files).action == "read"
    older = _row(info, b"two", split_version=SPLIT_VERSION - 1)
    assert decide(info, older, files).action == "read"


def test_a_sync_index_hash_decides_without_a_download() -> None:
    files = Files()
    files.put("Resources/sp/a.pdf", b"one", datetime(2026, 12, 3, tzinfo=UTC))
    (info,) = files.list("Resources/sp")
    row = _row(info, b"one", source_hash="qx1", modified_at=WHEN)
    assert decide(info, row, files, index_hash="qx1").action == "unchanged"
    assert files.reads == []
    assert decide(info, row, files, index_hash="qx2").action == "unchanged"
    assert files.reads == ["Resources/sp/a.pdf"]
    changed = replace(row, content_hash="other")
    assert decide(info, changed, files, index_hash="qx2").action == "read"


def test_a_row_made_with_another_language_or_role_addresses_is_read_again() -> None:
    plain = DocumentsEntry("Resources/docs", ("guide",))
    english = replace(plain, language="en", role_addresses=("planering", "lager"))
    assert split_version(plain) == SPLIT_VERSION
    assert split_version(english) == split_version(
        replace(english, role_addresses=("lager", "planering", "lager"))
    )
    others = {
        split_version(replace(english, language="sv")),
        split_version(replace(english, role_addresses=("lager",))),
        split_version(replace(english, language=None)),
    }
    assert len(others | {split_version(english), SPLIT_VERSION}) == 5
    assert all(0 < version < 2**31 for version in others)

    files = Files()
    files.put("Resources/docs/a.md", b"one", WHEN)
    (info,) = files.list("Resources/docs")
    row = _row(info, b"one", split_version=split_version(english))
    version = split_version(english)
    assert decide(info, row, files, version=version).action == "unchanged"
    sv = split_version(replace(english, language="sv"))
    assert decide(info, row, files, version=sv).action == "read"
    assert files.reads == ["Resources/docs/a.md"]


def test_a_file_listed_larger_than_the_largest_read_is_not_downloaded() -> None:
    files = Files()
    files.put("Resources/docs/a.md", b"x" * 101, WHEN)
    (info,) = files.list("Resources/docs")
    with pytest.raises(DocumentError, match="has 101 bytes, more than the 100 read"):
        decide(info, None, files, max_bytes=100)
    assert files.reads == []
    assert decide(info, None, files, max_bytes=101).action == "read"


def test_a_download_stops_once_it_passes_the_largest_file_read(monkeypatch) -> None:
    files = Files()
    path = "Resources/docs/a.md"
    files.put(path, b"x" * (5 * DOWNLOAD_CHUNK), WHEN)
    listed, api = dataset_files(monkeypatch, files)
    api.sizes[path] = 10
    (info,) = listed.list(path)
    assert info.size == 10

    with pytest.raises(DocumentError, match=f"more than the {DOWNLOAD_CHUNK} bytes"):
        decide(info, None, listed, max_bytes=DOWNLOAD_CHUNK)
    (download,) = api.downloads
    assert download.taken <= 2 * DOWNLOAD_CHUNK
    assert listed.read(path, 5 * DOWNLOAD_CHUNK) == files.files[path][0]


def test_a_path_the_dataset_api_finds_nothing_at_lists_no_file(monkeypatch) -> None:
    files = Files()
    for name in ("a.md", "sub/b.md", "sub/deeper/c.pdf"):
        files.put(f"Resources/docs/{name}", b"one", WHEN)
    listed, api = dataset_files(monkeypatch, files)
    assert [info.path for info in listed.list("Resources/docs")] == [
        "Resources/docs/a.md",
        "Resources/docs/sub/b.md",
        "Resources/docs/sub/deeper/c.pdf",
    ]
    (info,) = listed.list("Resources/docs/a.md")
    assert (info.size, info.modified) == (3, WHEN)

    assert listed.list("Resources/docs/gone.md") == []
    api.errors["Resources/docs/sub/deeper"] = ApiError("Resources/docs/sub/deeper")
    assert [info.path for info in listed.list("Resources/docs")] == [
        "Resources/docs/a.md",
        "Resources/docs/sub/b.md",
    ]
    for status, code in ((500, 110002), (403, 110000), (404, None)):
        api.errors["Resources/docs/a.md"] = ApiError("a.md", status, code)
        with pytest.raises(ApiError):
            listed.list("Resources/docs/a.md")


def test_an_entry_that_is_not_recursive_reaches_its_own_files_only(
    monkeypatch,
) -> None:
    files = Files()
    for name in ("a.md", "sub/b.md", "sub/deeper/c.pdf"):
        files.put(f"Resources/docs/{name}", b"one", WHEN)
    listed, _ = dataset_files(monkeypatch, files)
    flat = DocumentsEntry("Resources/docs", ("guide",), recursive=False)
    assert [i.path for i in listed.list("Resources/docs", recursive=False)] == [
        "Resources/docs/a.md"
    ]
    assert [i.path for i in files.list("Resources/docs", recursive=False)] == [
        "Resources/docs/a.md"
    ]

    every = listed.list("Resources/docs")
    assert set(covered([(flat, every)])) == {"Resources/docs/a.md"}
    assert entry_of("Resources/docs/sub/b.md", [flat]) is None
    assert entry_of("Resources/docs/a.md", [flat]) == flat
    assert not owned("Resources/docs/sub/b.md", [flat])
    assert owned("Resources/docs/a.md", [flat])


def test_a_listing_with_a_limit_says_it_was_cut(monkeypatch) -> None:
    files = Files()
    for n in range(5):
        files.put(f"Resources/docs/{n}.md", b"one", WHEN)
    files.put("Resources/docs/sub/x.md", b"one", WHEN)
    listed, _ = dataset_files(monkeypatch, files)
    assert len(listed.list("Resources/docs", limit=3)) == 4
    assert len(listed.list("Resources/docs", limit=10)) == 6
    (page, count) = listed.children("Resources/docs")
    assert count == 6
    assert [(i.path, i.directory) for i in page if i.directory] == [
        ("Resources/docs/sub", True)
    ]


def test_a_listing_with_a_limit_asks_for_no_page_past_it(monkeypatch) -> None:
    files = Files()
    for n in range(10):
        files.put(f"Resources/wwi_archive/{n}.md", b"one", WHEN)
        files.put(f"Resources/wwi_archive/sub/{n}.md", b"one", WHEN)
    listed, api = dataset_files(monkeypatch, files)
    monkeypatch.setattr(sources, "_PAGE", 2)

    cut = listed.list("Resources/wwi_archive", limit=2)
    assert len(cut) == 3
    assert api.pages == [("Resources/wwi_archive", 0), ("Resources/wwi_archive", 2)]

    api.pages.clear()
    assert len(listed.list("Resources/wwi_archive")) == 20
    assert len(api.pages) == 11


#: The glob test vectors hopsworks-ee's factory file count is checked
#: against (its ``factory/glob-vectors.json``), so both count alike.
GLOB_VECTORS = Path(__file__).parent / "fixtures" / "glob" / "glob-vectors.json"


@pytest.mark.parametrize(
    "vector",
    json.loads(GLOB_VECTORS.read_text(encoding="utf-8"))["vectors"],
    ids=lambda vector: f"{vector['pattern']}~{vector['name']}",
)
def test_an_entrys_patterns_match_as_the_factory_counts(vector: dict) -> None:
    root = "Resources/wwi_documents"
    path = f"{root}/{vector['name']}"
    included = DocumentsEntry(root, ("guide",), include=(vector["pattern"],))
    excluded = DocumentsEntry(root, ("guide",), exclude=(vector["pattern"],))
    assert selects(included, path) is vector["matches"]
    assert selects(excluded, path) is not vector["matches"]


@pytest.mark.parametrize(
    "vector",
    json.loads(GLOB_VECTORS.read_text(encoding="utf-8"))["problems"],
    ids=lambda vector: ascii(vector["pattern"]),
)
def test_a_pattern_is_refused_as_every_client_refuses_it(vector: dict) -> None:
    """hopsworks-ee, the factory form and the CLI refuse the same patterns,
    whitespace being what str.isspace counts."""
    problem = pattern_problem(vector["pattern"])
    if vector["problem"] is None:
        assert problem is None
    else:
        assert problem is not None and vector["problem"] in problem
